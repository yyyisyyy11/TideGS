"""Fixed-slot mutable storage. Recovery is exclusively from immutable checkpoints."""
import errno
import os
import time
import uuid
from contextlib import ExitStack, contextmanager
from dataclasses import replace
from pathlib import Path

import torch

from .state_quantization import (
    CODEC_FP32, StatePayload,
    state_payload_from_tensor, validate_state_payload,
)
from .state_fixed_quantization import PREFIX_SIZE, DESCRIPTOR, WIDTHS, SUPPORTED_QTILE_SIZES


def align4096(size):
    return (int(size) + 4095) // 4096 * 4096


def maximum_state_bytes(rows, codec="auto", qtile_size=512):
    """Maximum runtime payload; old checkpoint extents enlarge this at import."""
    rows = int(rows)
    if codec == "none":
        return 0
    raw = rows * 118 * 4
    if codec in {"off", CODEC_FP32}:
        return raw
    if codec not in {"auto", "int8", "fixed_int8_v1"}:
        raise ValueError(f"Unsupported runtime state codec {codec!r}")
    if qtile_size not in SUPPORTED_QTILE_SIZES:
        raise ValueError("fixed INT8 slots require qtile_size=512 or 2048")
    tiles = 2 * sum((rows * width + qtile_size - 1) // qtile_size for width in WIDTHS)
    fixed = PREFIX_SIZE + tiles * DESCRIPTOR.size + rows * 118
    return max(raw, fixed) if codec == "auto" else fixed


def pwrite_all(fd, data, offset):
    view = memoryview(data)
    while view:
        try:
            count = os.pwrite(fd, view, offset)
        except InterruptedError:
            continue
        if count <= 0:
            raise OSError(errno.EIO, "zero-length pwrite")
        offset += count
        view = view[count:]


def pread_all(fd: int, size: int, offset: int) -> bytes:
    """Read an entire extent without changing the descriptor's file offset."""
    if size < 0:
        raise ValueError("pread size must be non-negative")
    chunks = []
    remaining = size
    while remaining:
        try:
            chunk = os.pread(fd, remaining, offset)
        except InterruptedError:
            continue
        if not chunk:
            raise EOFError(f"Short extent read: {remaining} of {size} bytes missing at offset {offset}")
        chunks.append(chunk)
        remaining -= len(chunk)
        offset += len(chunk)
    return b"".join(chunks)


class InplaceStorageMixin:
    def _initialize_inplace(self):
        self._failure = None
        self._block_locks = {}
        self._slots = {}
        self.parameter_slot_bytes = align4096(self.bytes_per_block)
        self.state_slot_bytes = align4096(self._configured_state_slot_bytes)
        self.slot_bytes = self.parameter_slot_bytes + self.state_slot_bytes
        self._live_file_id = 1
        self._live_path = self.storage_dir / f"live_{uuid.uuid4().hex}.bin"
        self._live_fd = None
        self.stats.update(writeback_bytes=0, writeback_seconds=0.0,
                          checkpoint_copy_bytes=0, checkpoint_copy_seconds=0.0)

    def assert_healthy(self):
        failure = getattr(self, "_failure", None)
        if failure is not None:
            raise RuntimeError(
                "Storage is fail-stop after a write failure; restore the latest complete checkpoint"
            ) from failure

    @contextmanager
    def _block_operation(self, block_ids, *, write=False):
        if self.mode != "inplace":
            yield
            return
        with self.index_lock:
            locks = []
            for block_id in sorted({int(i) for i in block_ids}):
                if block_id not in self._block_locks:
                    self._block_locks[block_id] = self._new_block_lock()
                locks.append(self._block_locks[block_id])
        with ExitStack() as stack:
            for lock in locks:
                stack.enter_context(lock.write_lock() if write else lock.read_lock())
            self.assert_healthy()
            yield
            self.assert_healthy()

    def _new_block_lock(self):
        from .log_storage_manager import _ReaderPriorityRWLock
        return _ReaderPriorityRWLock()

    def _prepare_inplace(self, blocks, states, versions):
        prepared = {}
        for raw_id, tensor in blocks.items():
            block_id = int(raw_id)
            if block_id not in self.index:
                raise ValueError(f"Block {block_id} not in index")
            if not torch.is_tensor(tensor) or tensor.dim() != 2:
                raise ValueError(f"Invalid block {block_id} tensor")
            if tensor.shape[1] != self.point_dim or not 0 < tensor.shape[0] <= self.block_size:
                raise ValueError(f"Invalid block {block_id} shape {tuple(tensor.shape)}")
            data = tensor.detach().to(device="cpu", dtype=torch.float32).contiguous().numpy().tobytes()
            old = self.index[block_id]
            version = int(versions[block_id]) if versions is not None else old.version + 1
            prepared[block_id] = [data, None, version, int(tensor.shape[0])]
        for raw_id, entry in (states or {}).items():
            block_id = int(raw_id)
            if block_id not in prepared:
                raise ValueError(f"State for block {block_id} has no matching parameters")
            if not isinstance(entry, (tuple, list)) or len(entry) != 2:
                raise ValueError("State must be (payload, step)")
            value, step = entry
            if value is None:
                continue
            if isinstance(value, StatePayload):
                payload = value
            else:
                value = torch.as_tensor(value).detach().cpu().contiguous()
                payload = state_payload_from_tensor(value, codec=CODEC_FP32)
            validate_state_payload(payload)
            if payload.row_count != prepared[block_id][3]:
                raise ValueError(f"State rows do not match block {block_id}")
            if len(payload.as_bytes()) > self.state_slot_bytes:
                raise ValueError(f"State exceeds reserved capacity for block {block_id}")
            prepared[block_id][1] = (payload, int(step))
        return prepared

    def _write_inplace(self, blocks, states=None, versions=None):
        from .log_storage_manager import BlockLocation, StateExtent
        self.assert_healthy()
        start = time.perf_counter()
        # Every conversion, validation and version check precedes the first write.
        prepared = self._prepare_inplace(blocks, states, versions)
        if not prepared:
            return -1
        with self._block_operation(prepared, write=True):
            slots = {}
            next_offset = len(self._slots) * self.slot_bytes
            for block_id in sorted(prepared):
                if block_id in self._slots:
                    slots[block_id] = self._slots[block_id]
                else:
                    slots[block_id] = next_offset
                    next_offset += self.slot_bytes
            locations = {}
            bytes_written = 0
            try:
                if self._live_fd is None:
                    self._live_fd = os.open(self._live_path, os.O_RDWR | os.O_CREAT | os.O_EXCL, 0o600)
                if next_offset != len(self._slots) * self.slot_bytes:
                    os.ftruncate(self._live_fd, next_offset)
                for block_id in sorted(prepared, key=slots.__getitem__):
                    data, state, version, rows = prepared[block_id]
                    offset = slots[block_id]
                    pwrite_all(self._live_fd, data, offset)
                    bytes_written += len(data)
                    extent = None
                    if state is not None:
                        payload, step = state
                        state_data = payload.as_bytes()
                        state_offset = offset + self.parameter_slot_bytes
                        pwrite_all(self._live_fd, state_data, state_offset)
                        bytes_written += len(state_data)
                        extent = StateExtent(self._live_file_id, state_offset, len(state_data),
                                             payload.row_count, step, payload.raw_size, payload.codec)
                    locations[block_id] = BlockLocation(self._live_file_id, offset, len(data), version, extent)
                os.fsync(self._live_fd)
            except BaseException as exc:
                # Old bytes may already be overwritten. Neither reads nor a
                # checkpoint may use the unpublished in-memory index afterwards.
                self._failure = exc
                raise
            try:
                with self.index_lock:
                    self.file_paths[self._live_file_id] = self._live_path
                    self.index.update(locations)
                    self._slots.update(slots)
            except BaseException as exc:
                self._failure = exc
                raise
            self.stats["writes"] += len(prepared)
            self.stats["writeback_bytes"] += bytes_written
            self.stats["writeback_seconds"] += time.perf_counter() - start
        return self._live_file_id

    def _export_inplace(self, manifest_path, patches_dir):
        """Pack latest live extents, then serialize using the existing format."""
        self.assert_healthy()
        start = time.perf_counter()
        patches_dir = Path(patches_dir)
        patches_dir.mkdir(parents=True, exist_ok=True)
        packed = patches_dir / f"patch_snapshot_{uuid.uuid4().hex}.bin"
        original_index = self.index
        original_paths = self.file_paths
        packed_index = dict(original_index)
        copied = 0
        sources = {}
        def read_extent(file_id, offset, size):
            if file_id not in sources:
                sources[file_id] = os.open(original_paths[file_id], os.O_RDONLY)
            data = os.pread(sources[file_id], size, offset)
            if len(data) != size:
                raise OSError(errno.EIO, "Short checkpoint extent read")
            return data
        try:
            # _write_lock freezes publication and all live-file writes.
            with open(packed, "xb") as out:
                for block_id, location in sorted(original_index.items()):
                    if location.file_id == 0 and location.state is None:
                        continue
                    offset = out.tell()
                    data = read_extent(location.file_id, location.offset, location.size)
                    out.write(data)
                    copied += len(data)
                    state = location.state
                    if state is not None:
                        data = read_extent(state.file_id, state.offset, state.size)
                        state = replace(state, file_id=1, offset=out.tell())
                        out.write(data)
                        copied += len(data)
                    packed_index[block_id] = replace(location, file_id=1, offset=offset, state=state)
                out.flush()
                os.fsync(out.fileno())
            directory_fd = os.open(patches_dir, os.O_RDONLY)
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
            # Exclusive storage gate prevents readers seeing the temporary view.
            self.index = packed_index
            self.file_paths = {0: original_paths[0], 1: packed}
            manifest = self._export_index_manifest_uncoordinated(
                manifest_path, patches_dir, patch_file_mode="copy", publish_manifest=False)
            if not copied:
                packed.unlink()
            manifest["storage_mode"] = "inplace"
            manifest["copied_patch_files"] = int(bool(copied))
            manifest["copied_patch_bytes"] = copied
            for info in manifest["files"].values():
                if info["role"] == "patch":
                    info["copied"] = True
                    info["linked"] = False
            self._write_snapshot_manifest(manifest_path, manifest)
            self.stats["checkpoint_copy_bytes"] += copied
            self.stats["checkpoint_copy_seconds"] += time.perf_counter() - start
            return manifest
        except BaseException:
            packed.unlink(missing_ok=True)
            raise
        finally:
            for fd in sources.values():
                os.close(fd)
            self.index = original_index
            self.file_paths = original_paths

    @staticmethod
    def _write_snapshot_manifest(path, manifest):
        import json
        path = Path(path)
        temporary = path.with_name(f".{path.name}.tmp")
        with open(temporary, "w", encoding="utf-8") as handle:
            json.dump(manifest, handle, indent=2, sort_keys=True)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)

    def _import_inplace(self):
        """Import old/new immutable extents unchanged, bounded to 32 blocks."""
        loaded_index, loaded_paths = self.index, dict(self.file_paths)
        self.index = dict(loaded_index)
        self._live_file_id = max(loaded_paths, default=0) + 1
        try:
            changed = sorted(i for i, loc in loaded_index.items() if loc.file_id != 0 or loc.state is not None)
            for begin in range(0, len(changed), 32):
                ids = changed[begin:begin + 32]
                runtime_index = self.index
                # The caller holds exclusive maintenance, so this bounded view
                # cannot escape to readers. Avoid copying the whole scene index
                # once per import batch.
                self.index = {i: loaded_index[i] for i in ids}
                try:
                    blocks = self._read_blocks_uncoordinated(ids)
                    states = self._read_block_states_uncoordinated(ids)
                finally:
                    self.index = runtime_index
                self._write_inplace(blocks, {i: (v["payload"], v["step"]) for i, v in states.items()},
                                    {i: loaded_index[i].version for i in ids})
            self.file_paths = {0: loaded_paths[0]}
            if self._slots:
                self.file_paths[self._live_file_id] = self._live_path
        except BaseException as exc:
            self._failure = exc
            raise
