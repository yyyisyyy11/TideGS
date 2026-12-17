"""Block storage with fixed-slot inplace writes and an append/compaction baseline.

The shared base is immutable. Inplace runtime bytes are private and mutable;
checkpoints copy packed immutable extents and provide the crash-recovery boundary.
"""

from __future__ import annotations

import json
import os
import shutil
import threading
import time
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import numpy as np
import torch

from .inplace_storage import InplaceStorageMixin, maximum_state_bytes, align4096, pread_all

from .state_quantization import (
    CODEC_FP16,
    CODEC_FP32,
    CODEC_INT8,
    CODEC_FIXED,
    CODEBOOK_ID,
    StatePayload,
    state_payload_from_tensor,
    validate_state_payload,
)
from .state_calibrated_quantization import CODEC_CALIBRATED
from .state_fixed_codebook import FIXED_CODEBOOK_ID


@dataclass(frozen=True)
class StateExtent:
    """Location of an optimizer-state payload stored next to a Gaussian block."""

    file_id: int
    offset: int
    size: int
    row_count: int
    step: int
    raw_size: int = 0
    encoding: str = CODEC_FP32


@dataclass
class BlockLocation:
    """Metadata for locating a block in storage."""

    file_id: int  # 0 = base_file, 1+ = patch files
    offset: int   # Byte offset in the file
    size: int     # Size in bytes (Gaussian rows only)
    version: int  # Version number for tracking updates
    state: Optional["StateExtent"] = None  # Paired optimizer-state extent, if persisted


# exp_avg(59) + exp_avg_sq(59) floats per row, fixed component order.
STATE_PARAM_DIM = 118


class _ReaderPriorityRWLock:
    """Reader-priority lock used to keep foreground storage reads responsive."""

    def __init__(self):
        self._condition = threading.Condition()
        self._active_readers = 0
        self._writer_active = False
        self._waiting_writers = 0

    @contextmanager
    def read_lock(self):
        with self._condition:
            while self._writer_active:
                self._condition.wait()
            self._active_readers += 1
        try:
            yield
        finally:
            with self._condition:
                self._active_readers -= 1
                if self._active_readers == 0:
                    self._condition.notify_all()

    @contextmanager
    def write_lock(self):
        with self._condition:
            self._waiting_writers += 1
            try:
                while self._writer_active or self._active_readers:
                    self._condition.wait()
                self._writer_active = True
            finally:
                self._waiting_writers -= 1
        try:
            yield
        finally:
            with self._condition:
                self._writer_active = False
                self._condition.notify_all()

    @property
    def active_readers(self) -> int:
        with self._condition:
            return int(self._active_readers)

    @property
    def waiting_writers(self) -> int:
        with self._condition:
            return int(self._waiting_writers)


class LogStorageManager(InplaceStorageMixin):
    """Block index shared by inplace slots and append-only patch backends."""

    def __init__(
        self,
        storage_dir: str,
        block_size: int,
        num_blocks: int,
        point_dim: int = 59,  # 3(xyz) + 3(scale) + 4(rot) + 3(opacity) + 48(SH)
        dtype: torch.dtype = torch.float32,
        verbose: bool = True,
        max_patch_files: int = 32,
        max_patch_gb: float = 64.0,
        compaction_batch_files: int = 4,
        idle_compaction_seconds: float = 0.0,
        mode: str = "inplace",
        state_codec: str = "auto",
        state_qtile_size: int = 512,
        state_slot_bytes: Optional[int] = None,
    ):
        """
        Initialize Log-Structured Storage Manager.

        Args:
            storage_dir: Directory for base and patch files
            block_size: Number of Gaussian points per block
            num_blocks: Total number of blocks
            point_dim: Dimension per Gaussian point (default 59)
            dtype: Data type for storage
            verbose: Print routine storage lifecycle messages
            max_patch_files: Compact when the active patch count reaches this value
            max_patch_gb: Compact when reclaimable stale patch data reaches this size
            compaction_batch_files: Oldest patch files merged by one maintenance pass
            idle_compaction_seconds: Foreground-read idle time; zero disables background maintenance
            mode: inplace fixed slots (default), or immutable append patches
            state_codec: off, int8, none, or auto (FP32 + fixed512 capacity)
            state_qtile_size: Runtime fixed INT8 tile size
            state_slot_bytes: Explicit state capacity; checkpoint import may enlarge it
        """
        self.storage_dir = Path(storage_dir)
        self.storage_dir.mkdir(parents=True, exist_ok=True)

        self.mode = str(mode).lower()
        if self.mode not in {"inplace", "append"}:
            raise ValueError(f"Unsupported storage mode: {mode!r}")
        self.block_size = block_size
        self.num_blocks = num_blocks
        self.point_dim = point_dim
        self.dtype = dtype
        self.verbose = bool(verbose)
        self.bytes_per_point = point_dim * torch.finfo(dtype).bits // 8
        self.bytes_per_block = block_size * self.bytes_per_point
        self.max_patch_files = max(2, int(max_patch_files))
        self.max_stale_patch_bytes = max(0, int(float(max_patch_gb) * (1024 ** 3)))
        self.compaction_batch_files = max(2, int(compaction_batch_files))
        self.idle_compaction_seconds = max(0.0, float(idle_compaction_seconds))

        # Metadata index: block_id -> BlockLocation
        # Quickly locate the current file position of any block.
        self.index: Dict[int, BlockLocation] = {}
        # Thread lock: prevent races when multiple threads modify the index.
        self.index_lock = threading.Lock()

        # File handles (lazy opened)
        # Cache open file objects to avoid repeatedly opening and closing them.
        self.file_handles: Dict[int, object] = {}  # file_id -> open file handle
        # Map file IDs to physical paths on disk.
        self.file_paths: Dict[int, Path] = {0: self.storage_dir / "base_file.bin"}

        # Patch file counter
        self.next_patch_id = 1
        # Counter lock: ensure patch IDs do not collide across concurrent writers.
        self.patch_counter_lock = threading.Lock()
        self._write_lock = threading.RLock()
        self._storage_rwlock = _ReaderPriorityRWLock()
        self._closed = False

        # Statistics
        self.stats = {
            'reads': 0,
            'writes': 0,
            'patches_created': 0,
            'compactions': 0,
            'compaction_input_bytes': 0,
            'compaction_output_bytes': 0,
            'compaction_reclaimed_bytes': 0,
            'idle_compaction_requests': 0,
            'idle_compaction_runs': 0,
            'idle_compaction_failures': 0,
        }

        self._configured_state_slot_bytes = (
            maximum_state_bytes(self.block_size, state_codec, int(state_qtile_size))
            if state_slot_bytes is None else int(state_slot_bytes)
        )
        if self._configured_state_slot_bytes < 0:
            raise ValueError("state_slot_bytes must be non-negative")
        self._initialize_inplace()

        # Initialize the file index mapping.
        self._initialize_index()
        self._remove_abandoned_temp_files()
        self._last_foreground_read_at = time.monotonic()
        self._idle_maintenance_event = threading.Event()
        self._idle_maintenance_stop = threading.Event()
        self._idle_maintenance_thread = None
        if self.mode == "append" and self.idle_compaction_seconds > 0:
            self._idle_maintenance_thread = threading.Thread(
                target=self._idle_maintenance_loop,
                name="tidegs-idle-compaction",
                daemon=True,
            )
            self._idle_maintenance_thread.start()

    @contextmanager
    def _storage_operation(self):
        with self._storage_rwlock.read_lock():
            if self._closed:
                raise RuntimeError("LogStorageManager is closed")
            yield

    def assert_healthy(self):
        if self._closed:
            raise RuntimeError("LogStorageManager is closed")
        super().assert_healthy()

    @contextmanager
    def _exclusive_maintenance(self):
        with self._storage_rwlock.write_lock():
            yield

    def _remove_abandoned_temp_files(self) -> None:
        for path in self.storage_dir.glob(".tide_compact_*.tmp"):
            try:
                path.unlink()
            except FileNotFoundError:
                pass

    def _note_foreground_read(self) -> None:
        self._last_foreground_read_at = time.monotonic()

    def _request_idle_compaction(self) -> None:
        if self._idle_maintenance_thread is None:
            return
        self.stats["idle_compaction_requests"] += 1
        self._idle_maintenance_event.set()

    def _idle_maintenance_loop(self) -> None:
        while not self._idle_maintenance_stop.is_set():
            self._idle_maintenance_event.wait()
            self._idle_maintenance_event.clear()
            if self._idle_maintenance_stop.is_set():
                break

            while (
                not self._idle_maintenance_stop.is_set()
                and self._compaction_needed()
            ):
                idle_for = time.monotonic() - self._last_foreground_read_at
                wait_seconds = self.idle_compaction_seconds - idle_for
                if wait_seconds > 0 or self._storage_rwlock.active_readers:
                    self._idle_maintenance_stop.wait(
                        max(0.01, min(self.idle_compaction_seconds, max(0.0, wait_seconds)))
                    )
                    continue
                try:
                    if not self.maybe_compact(min_patches=2):
                        break
                    self.stats["idle_compaction_runs"] += 1
                except Exception as exc:
                    self.stats["idle_compaction_failures"] += 1
                    print(f"[LogStorage] Idle compaction failed: {exc}")
                    break

    def _stop_idle_maintenance(self) -> None:
        thread = self._idle_maintenance_thread
        if thread is None:
            return
        self._idle_maintenance_stop.set()
        self._idle_maintenance_event.set()
        if thread is not threading.current_thread():
            thread.join()
        self._idle_maintenance_thread = None

    def _initialize_index(self):
        """Initialize metadata index pointing all blocks to base file."""
        base_file = self.file_paths[0]

        if base_file.exists():
            # Load existing base file
            for block_id in range(self.num_blocks):
                self.index[block_id] = BlockLocation(
                    file_id=0,
                    offset=block_id * self.bytes_per_block,
                    size=self.bytes_per_block,
                    version=0
                )
            if self.verbose:
                print(f"[LogStorage] Loaded base file with {self.num_blocks} blocks")
        else:
            # Create empty base file
            if self.verbose:
                print(f"[LogStorage] Creating new base file at {base_file}")
            with open(base_file, 'wb') as f:
                # Pre-allocate space
                # Move the file pointer to the last byte of the file.
                f.seek(self.num_blocks * self.bytes_per_block - 1)
                # Write one empty byte so the OS allocates the logical file size without filling the gap with zeros.
                f.write(b'\0')

            # Initialize the index so every block points to this new empty file.
            for block_id in range(self.num_blocks):
                self.index[block_id] = BlockLocation(
                    file_id=0,
                    offset=block_id * self.bytes_per_block,
                    size=self.bytes_per_block,
                    version=0
                )

    def read_blocks(self, block_ids: List[int]) -> Dict[int, torch.Tensor]:
        self._note_foreground_read()
        with self._storage_operation(), self._block_operation(block_ids):
            result = self._read_blocks_uncoordinated(block_ids)
        self._note_foreground_read()
        return result

    def read_blocks_with_versions(
        self,
        block_ids: List[int],
    ) -> Tuple[Dict[int, torch.Tensor], Dict[int, int]]:
        self._note_foreground_read()
        with self._storage_operation(), self._block_operation(block_ids):
            result = self._read_blocks_uncoordinated(
                block_ids,
                return_versions=True,
            )
        self._note_foreground_read()
        return result

    def get_block_versions(self, block_ids: List[int]) -> Dict[int, int]:
        self.assert_healthy()
        with self.index_lock:
            return {
                int(block_id): int(self.index[int(block_id)].version)
                for block_id in block_ids
                if int(block_id) in self.index
            }

    def _read_blocks_uncoordinated(
        self,
        block_ids: List[int],
        *,
        return_versions: bool = False,
    ):
        """
        Read multiple blocks from storage.
        Read multiple blocks from storage in a batch.
        Groups reads by file to minimize seeking and maximize sequential access.
        Core optimization: group by file and sort by offset to minimize seeking and maximize sequential access.
        Args:
            block_ids: List of block IDs to read

        Returns:
            Dictionary mapping block_id -> tensor data
        """
        if not block_ids:
            return ({}, {}) if return_versions else {}

        result = {}
        versions = {}

        # Group blocks by file for efficient batched reads
        # Build groups: the key is a file ID and the value is a list of (block_id, BlockLocation).
        file_groups: Dict[int, List[Tuple[int, BlockLocation]]] = {}

        # Lock the index so a background writer cannot modify it during the read.
        with self.index_lock:
            for block_id in block_ids:
                if block_id not in self.index:
                    raise ValueError(f"Block {block_id} not in index")

                location = self.index[block_id]
                versions[int(block_id)] = int(location.version)
                if location.file_id not in file_groups:
                    file_groups[location.file_id] = []
                file_groups[location.file_id].append((block_id, location))

        # Read from each file
        for file_id, blocks in file_groups.items():
            file_path = self.file_paths[file_id]

            # Core optimization: sort by offset for sequential reading.
            # This keeps f.seek() moving forward instead of jumping back and forth, improving SSD throughput.
            blocks.sort(key=lambda x: x[1].offset)

            with open(file_path, 'rb') as f:
                for block_id, location in blocks:
                    if location.size <= 0:
                        print(
                            f"[LogStorage] WARNING: block {block_id} points to an empty patch record; "
                            "falling back to base file"
                        )
                        result[block_id] = self._read_base_block(block_id)
                        continue

                    # Move the pointer to the beginning of the block.
                    f.seek(location.offset)
                    # Read the requested number of binary bytes.
                    data_bytes = f.read(location.size)
                    if location.file_id != 0 and len(data_bytes) != location.size:
                        raise OSError(f"Short parameter read for block {block_id}")

                    # Convert to tensor (copy to make it writable)
                    np_array = np.frombuffer(data_bytes, dtype=np.float32).copy() 
                    curr_num_points = np_array.size // self.point_dim
                    if curr_num_points <= 0:
                        print(
                            f"[LogStorage] WARNING: block {block_id} read as empty from {file_path}; "
                            "falling back to base file"
                        )
                        tensor = self._read_base_block(block_id)
                    else:
                        tensor = torch.from_numpy(np_array).reshape(curr_num_points, self.point_dim)
                    result[block_id] = tensor

            self.stats['reads'] += len(blocks)

        return (result, versions) if return_versions else result

    def read_block_states(self, block_ids: List[int]) -> Dict[int, Dict[str, object]]:
        """Read paired optimizer-state extents for the given blocks.

        Blocks without a persisted state extent are omitted, which callers must
        treat as a cold start.
        """
        self._note_foreground_read()
        with self._storage_operation(), self._block_operation(block_ids):
            return self._read_block_states_uncoordinated(block_ids)

    def _read_block_states_uncoordinated(
        self,
        block_ids: List[int],
    ) -> Dict[int, Dict[str, object]]:
        if not block_ids:
            return {}
        result: Dict[int, Dict[str, object]] = {}
        with self.index_lock:
            selected = {
                int(block_id): self.index[int(block_id)]
                for block_id in block_ids
                if int(block_id) in self.index
            }
        groups: Dict[int, List[Tuple[int, StateExtent]]] = {}
        for block_id, location in selected.items():
            if location.state is None:
                continue
            groups.setdefault(int(location.state.file_id), []).append(
                (block_id, location.state)
            )
        for file_id, entries in groups.items():
            file_path = self.file_paths[file_id]
            entries.sort(key=lambda item: item[1].offset)
            live_fd = getattr(self, "_live_fd", None)
            use_live_fd = (self.mode == "inplace"
                           and file_id == getattr(self, "_live_file_id", None)
                           and live_fd is not None)
            with (nullcontext() if use_live_fd else open(file_path, "rb")) as handle:
                for block_id, extent in entries:
                    if use_live_fd:
                        data = pread_all(live_fd, extent.size, extent.offset)
                    else:
                        handle.seek(extent.offset)
                        data = handle.read(extent.size)
                    if len(data) != int(extent.size):
                        raise RuntimeError(
                            f"Short state read for block {block_id}: "
                            f"{len(data)} of {extent.size} bytes from {file_path}"
                        )
                    raw_size = int(extent.raw_size or extent.row_count * STATE_PARAM_DIM * 4)
                    encoding = str(extent.encoding or CODEC_FP32)
                    payload = StatePayload(
                        codec=encoding,
                        row_count=int(extent.row_count),
                        raw_size=raw_size,
                        payload=data,
                        codebook_id=(FIXED_CODEBOOK_ID if encoding == CODEC_FIXED else
                                     CODEBOOK_ID if encoding == CODEC_INT8 else ""),
                    )
                    validate_state_payload(payload)
                    legacy_tensor = None
                    if encoding == CODEC_FP32:
                        array = np.frombuffer(data, dtype=np.float32).copy()
                        legacy_tensor = torch.from_numpy(array).reshape(
                            int(extent.row_count), STATE_PARAM_DIM
                        )
                    result[block_id] = {
                        "payload": payload,
                        "row_count": int(extent.row_count),
                        "step": int(extent.step),
                        "version": int(selected[block_id].version),
                    }
                    # Keep the old tensor key for FP32 extents so old callers
                    # can migrate without forcing compressed payloads through
                    # an eager SSD->RAM decode.
                    if legacy_tensor is not None:
                        result[block_id]["tensor"] = legacy_tensor
        return result

    def _read_base_block(self, block_id: int) -> torch.Tensor:
        """Read a block directly from the immutable base segment."""
        base_path = self.file_paths[0]
        offset = int(block_id) * self.bytes_per_block
        with open(base_path, 'rb') as f:
            f.seek(offset)
            data_bytes = f.read(self.bytes_per_block)
        np_array = np.frombuffer(data_bytes, dtype=np.float32).copy()
        curr_num_points = np_array.size // self.point_dim
        if curr_num_points <= 0:
            raise RuntimeError(f"Base segment returned empty data for block {block_id}")
        return torch.from_numpy(np_array).reshape(curr_num_points, self.point_dim)

    def write_blocks(
        self,
        block_dict: Dict[int, torch.Tensor],
        block_versions: Optional[Dict[int, int]] = None,
        block_states: Optional[Dict[int, Tuple[object, int]]] = None,
    ) -> int:
        self.assert_healthy()
        if not block_dict:
            return -1
        with self._write_lock:
            self.assert_healthy()
            selected = dict(block_dict)
            selected_states = dict(block_states) if block_states else None
            selected_versions = None
            if block_versions is not None:
                missing_versions = sorted(
                    int(block_id)
                    for block_id in block_dict
                    if int(block_id) not in block_versions
                )
                if missing_versions:
                    raise ValueError(
                        "Explicit patch write is missing block versions for "
                        f"{missing_versions[:8]}"
                    )
                with self.index_lock:
                    selected = {
                        int(block_id): tensor
                        for block_id, tensor in block_dict.items()
                        if int(block_versions.get(int(block_id), -1))
                        > int(self.index[int(block_id)].version)
                    }
                selected_versions = {
                    block_id: int(block_versions[block_id])
                    for block_id in selected
                }
                if selected_states is not None:
                    selected_states = {
                        block_id: payload
                        for block_id, payload in selected_states.items()
                        if int(block_id) in selected
                    }
            if not selected:
                return -1
            with self._storage_operation():
                if self.mode == "inplace":
                    patch_id = self._write_inplace(selected, selected_states, selected_versions)
                else:
                    started = time.perf_counter()
                    patch_id = self._write_patch_uncoordinated(
                        selected, block_versions=selected_versions, block_states=selected_states,
                    )
                    self.stats["writeback_seconds"] += time.perf_counter() - started
                    self.stats["writeback_bytes"] += self.file_paths[patch_id].stat().st_size if patch_id >= 0 else 0
            self._request_idle_compaction()
            return patch_id

    def write_patch(self, block_dict, block_versions=None, block_states=None) -> int:
        """Compatibility alias for the mode-neutral write entry point."""
        return self.write_blocks(block_dict, block_versions, block_states)

    def _write_patch_uncoordinated(
        self,
        block_dict: Dict[int, torch.Tensor],
        block_versions: Optional[Dict[int, int]] = None,
        block_states: Optional[Dict[int, Tuple[object, int]]] = None,
    ) -> int:
        """
        Write updated blocks to a new patch file (append-only).

        Args:
            block_dict: Dictionary mapping block_id -> updated tensor data
            block_states: Optional mapping block_id -> (flat state tensor, step).
                State payloads are appended after all Gaussian rows in the same
                patch file and committed by the same index update.

        Returns:
            patch_id: ID of the created patch file
        """
        if not block_dict:
            return -1

        valid_blocks = {}
        for block_id, tensor in block_dict.items():
            if tensor is None or tensor.numel() == 0:
                print(f"[LogStorage] WARNING: skip empty dirty block {block_id}")
                continue
            if tensor.dim() != 2 or tensor.shape[1] != self.point_dim:
                raise ValueError(
                    f"Invalid dirty block {block_id} shape {tuple(tensor.shape)}; "
                    f"expected (*, {self.point_dim})"
                )
            if tensor.shape[0] > self.block_size:
                raise ValueError(
                    f"Invalid dirty block {block_id} rows {tensor.shape[0]}; "
                    f"expected at most {self.block_size}"
                )
            valid_blocks[int(block_id)] = tensor

        if not valid_blocks:
            print("[LogStorage] Skipped patch creation: no non-empty dirty blocks")
            return -1

        valid_states: Dict[int, Tuple[StatePayload, int]] = {}
        for raw_block_id, payload in (block_states or {}).items():
            block_id = int(raw_block_id)
            if block_id not in valid_blocks:
                raise ValueError(
                    f"State payload for block {block_id} has no matching Gaussian rows"
                )
            if not isinstance(payload, (tuple, list)) or len(payload) != 2:
                raise ValueError(
                    f"State payload for block {block_id} must be (payload, step)"
                )
            state_value, step = payload
            if state_value is None:
                continue
            if isinstance(state_value, StatePayload):
                encoded = state_value
                validate_state_payload(encoded)
            else:
                tensor = state_value
                if not torch.is_tensor(tensor):
                    tensor = torch.as_tensor(tensor, dtype=torch.float32)
                if tensor.is_cuda:
                    tensor = tensor.cpu()
                tensor = tensor.contiguous()
                if tensor.dim() != 2 or tensor.shape[1] != STATE_PARAM_DIM:
                    raise ValueError(
                        f"Invalid state payload for block {block_id} shape "
                        f"{tuple(tensor.shape)}; expected (*, {STATE_PARAM_DIM})"
                    )
                encoded = state_payload_from_tensor(tensor, codec=CODEC_FP32)
            if int(encoded.row_count) != int(valid_blocks[block_id].shape[0]):
                raise ValueError(
                    f"State rows for block {block_id} do not match Gaussian rows: "
                    f"{int(encoded.row_count)} vs {int(valid_blocks[block_id].shape[0])}"
                )
            valid_states[block_id] = (encoded, int(step))

        # Allocate new patch file ID
        with self.patch_counter_lock:
            patch_id = self.next_patch_id
            self.next_patch_id += 1

        # Create patch file
        timestamp = int(time.time() * 1000000)
        patch_file = self.storage_dir / f"patch_{patch_id:06d}_{timestamp}.bin"
        # Write Gaussian rows first, then state payloads, into one file.
        current_offset = 0
        placements: Dict[int, Dict[str, object]] = {}

        try:
            with open(patch_file, 'wb') as f:
                for block_id in sorted(valid_blocks.keys()):  # Sort for determinism
                    tensor = valid_blocks[block_id]

                    if tensor.is_cuda:
                        tensor = tensor.cpu()

                    data_bytes = tensor.numpy().astype(np.float32, copy=False).tobytes()
                    f.write(data_bytes)

                    with self.index_lock:
                        old_version = self.index[block_id].version if block_id in self.index else 0
                    new_version = (
                        int(block_versions[block_id])
                        if block_versions is not None
                        else int(old_version) + 1
                    )
                    placements[block_id] = {
                        "offset": current_offset,
                        "size": len(data_bytes),
                        "version": new_version,
                    }
                    current_offset += len(data_bytes)

                for block_id in sorted(valid_states.keys()):
                    encoded, step = valid_states[block_id]
                    data_bytes = encoded.as_bytes()
                    f.write(data_bytes)
                    placements[block_id]["state"] = StateExtent(
                        file_id=patch_id,
                        offset=current_offset,
                        size=len(data_bytes),
                        row_count=int(encoded.row_count),
                        step=int(step),
                        raw_size=int(encoded.raw_size),
                        encoding=str(encoded.codec),
                    )
                    current_offset += len(data_bytes)
                f.flush()
                os.fsync(f.fileno())
        except Exception:
            patch_file.unlink(missing_ok=True)
            raise

        updated_locations = {
            block_id: BlockLocation(
                file_id=patch_id,
                offset=int(record["offset"]),
                size=int(record["size"]),
                version=int(record["version"]),
                state=record.get("state"),
            )
            for block_id, record in placements.items()
        }

        # Update index atomically
        # Update the in-memory index only after the complete file is durable, so readers never see a partial file.
        with self.index_lock:
            self.file_paths[patch_id] = patch_file
            for block_id, location in updated_locations.items():
                self.index[block_id] = location

        self.stats['writes'] += len(valid_blocks)
        self.stats['patches_created'] += 1

        print(f"[LogStorage] Created patch {patch_id} with {len(valid_blocks)} blocks ({current_offset / 1024 / 1024:.2f} MB)")

        return patch_id

    def export_index_manifest(
        self,
        manifest_path: str | Path,
        patches_dir: str | Path,
        copy_patch_files: Optional[bool] = None,
        patch_file_mode: str = "hardlink",
    ) -> Dict:
        with self._write_lock:
            self.assert_healthy()
            if self.mode == "inplace":
                with self._exclusive_maintenance():
                    return self._export_inplace(manifest_path, patches_dir)
            with self._storage_operation():
                return self._export_index_manifest_uncoordinated(
                    manifest_path=manifest_path,
                    patches_dir=patches_dir,
                    copy_patch_files=copy_patch_files,
                    patch_file_mode=patch_file_mode,
                )

    def _export_index_manifest_uncoordinated(
        self,
        manifest_path: str | Path,
        patches_dir: str | Path,
        copy_patch_files: Optional[bool] = None,
        patch_file_mode: str = "hardlink",
        publish_manifest: bool = True,
    ) -> Dict:
        """Persist the current log-structured index for incremental checkpoints.

        The immutable base file is referenced by absolute path. Patch files are
        hard-linked into the checkpoint by default, avoiding duplicate physical
        bytes while keeping the checkpoint valid after cache-side garbage collection.
        """
        if copy_patch_files is not None:
            if not copy_patch_files:
                raise ValueError("Reference-only checkpoints are unsafe with patch garbage collection")
            patch_file_mode = "copy"
        patch_file_mode = str(patch_file_mode).lower()
        if patch_file_mode not in {"hardlink", "copy"}:
            raise ValueError(
                f"Invalid patch_file_mode={patch_file_mode!r}; expected hardlink or copy"
            )
        manifest_path = Path(manifest_path)
        patches_dir = Path(patches_dir)
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        patches_dir.mkdir(parents=True, exist_ok=True)

        with self.index_lock:
            index_snapshot = dict(self.index)
            file_paths_snapshot = dict(self.file_paths)
        with self.patch_counter_lock:
            next_patch_id = int(self.next_patch_id)

        referenced_file_ids = {0}
        referenced_file_ids.update(int(location.file_id) for location in index_snapshot.values())
        files = {}
        patch_files = 0
        patch_bytes = 0
        copied_patch_files = 0
        copied_patch_bytes = 0
        linked_patch_files = 0
        linked_patch_bytes = 0
        for file_id, source_path in sorted(file_paths_snapshot.items()):
            file_id = int(file_id)
            if file_id not in referenced_file_ids:
                continue
            source_path = Path(source_path)
            if not source_path.exists():
                raise FileNotFoundError(f"Log storage file missing for file_id={file_id}: {source_path}")

            linked = False
            copied = False
            if file_id == 0:
                checkpoint_path = source_path.resolve()
            else:
                checkpoint_path = patches_dir / source_path.name
                if source_path.resolve() != checkpoint_path.resolve():
                    if checkpoint_path.exists():
                        same_file = os.path.samefile(source_path, checkpoint_path)
                        if same_file and patch_file_mode == "hardlink":
                            linked = True
                        else:
                            checkpoint_path.unlink()
                    if not checkpoint_path.exists():
                        if patch_file_mode == "hardlink":
                            try:
                                os.link(source_path, checkpoint_path)
                                linked = True
                            except OSError:
                                shutil.copy2(source_path, checkpoint_path)
                                copied = True
                        else:
                            shutil.copy2(source_path, checkpoint_path)
                            copied = True
                checkpoint_path = checkpoint_path.resolve()

            size = int(checkpoint_path.stat().st_size)
            if file_id != 0:
                patch_files += 1
                patch_bytes += size
                if copied:
                    copied_patch_files += 1
                    copied_patch_bytes += size
                if linked:
                    linked_patch_files += 1
                    linked_patch_bytes += size

            files[str(file_id)] = {
                "path": str(checkpoint_path),
                "role": "base" if file_id == 0 else "patch",
                "copied": bool(copied),
                "linked": bool(linked),
                "size": size,
            }

        def _index_entry(location: BlockLocation) -> Dict:
            entry = {
                "file_id": int(location.file_id),
                "offset": int(location.offset),
                "size": int(location.size),
                "version": int(location.version),
            }
            if location.state is not None:
                entry["state"] = {
                    "file_id": int(location.state.file_id),
                    "offset": int(location.state.offset),
                    "size": int(location.state.size),
                    "row_count": int(location.state.row_count),
                    "step": int(location.state.step),
                }
                if str(location.state.encoding) != CODEC_FP32 or int(location.state.raw_size):
                    entry["state"]["raw_size"] = int(
                        location.state.raw_size
                        or location.state.row_count * STATE_PARAM_DIM * 4
                    )
                    entry["state"]["encoding"] = str(location.state.encoding)
            return entry

        index_payload = {
            str(block_id): _index_entry(location)
            for block_id, location in sorted(index_snapshot.items())
        }
        live_state_bytes = sum(
            int(location.state.size)
            for location in index_snapshot.values()
            if location.state is not None
        )
        has_encoded_state = any(
            location.state is not None
            and str(location.state.encoding) != CODEC_FP32
            for location in index_snapshot.values()
        )
        state_codecs = sorted(
            {
                str(location.state.encoding)
                for location in index_snapshot.values()
                if location.state is not None
            }
        )
        state_raw_bytes = sum(
            int(location.state.raw_size or location.state.row_count * STATE_PARAM_DIM * 4)
            for location in index_snapshot.values()
            if location.state is not None
        )
        manifest = {
            "version": 3 if has_encoded_state else 2,
            "storage_type": "log_structured_blocks",
            "storage_mode": self.mode,
            "state_extent": "paired_v2" if has_encoded_state else "paired_v1",
            "block_size": int(self.block_size),
            "num_blocks": int(self.num_blocks),
            "point_dim": int(self.point_dim),
            "dtype": "float32",
            "bytes_per_block": int(self.bytes_per_block),
            "next_patch_id": int(next_patch_id),
            "files": files,
            "index": index_payload,
            "state_bytes": int(live_state_bytes),
            "state_raw_bytes": int(state_raw_bytes),
            "state_codec": state_codecs[0] if len(state_codecs) == 1 else ("mixed" if state_codecs else ""),
            "patch_file_mode": patch_file_mode,
            "patch_files": int(patch_files),
            "patch_bytes": int(patch_bytes),
            "copied_patch_files": int(copied_patch_files),
            "copied_patch_bytes": int(copied_patch_bytes),
            "linked_patch_files": int(linked_patch_files),
            "linked_patch_bytes": int(linked_patch_bytes),
        }
        if not publish_manifest:
            return manifest
        manifest_temp = manifest_path.with_name(f".{manifest_path.name}.tmp")
        with open(manifest_temp, "w", encoding="utf-8") as handle:
            json.dump(manifest, handle, indent=2, sort_keys=True)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(manifest_temp, manifest_path)
        return manifest

    def load_index_manifest(self, manifest_path: str | Path) -> Dict:
        with self._write_lock, self._exclusive_maintenance():
            self.assert_healthy()
            return self._load_index_manifest_uncoordinated(manifest_path)

    def _load_index_manifest_uncoordinated(self, manifest_path: str | Path) -> Dict:
        """Load a previously persisted log-structured index."""
        manifest_path = Path(manifest_path)
        with open(manifest_path, "r", encoding="utf-8") as handle:
            manifest = json.load(handle)

        if int(manifest.get("block_size", -1)) != int(self.block_size):
            raise ValueError(
                f"Index block_size mismatch: manifest={manifest.get('block_size')} runtime={self.block_size}"
            )
        if int(manifest.get("num_blocks", -1)) != int(self.num_blocks):
            raise ValueError(
                f"Index num_blocks mismatch: manifest={manifest.get('num_blocks')} runtime={self.num_blocks}"
            )
        if int(manifest.get("point_dim", -1)) != int(self.point_dim):
            raise ValueError(
                f"Index point_dim mismatch: manifest={manifest.get('point_dim')} runtime={self.point_dim}"
            )

        index_version = int(manifest.get("version", 1))
        if index_version not in {1, 2, 3}:
            raise ValueError(
                f"Unsupported storage index version: {index_version}; expected 1, 2 or 3"
            )
        expected_extent = "paired_v2" if index_version >= 3 else "paired_v1"
        if index_version >= 2 and manifest.get("state_extent") != expected_extent:
            raise ValueError(
                "Storage index declares state extents with unsupported layout "
                f"{manifest.get('state_extent')!r}"
            )

        loaded_file_paths: Dict[int, Path] = {}
        loaded_file_sizes: Dict[int, int] = {}
        for file_id_raw, file_info in manifest.get("files", {}).items():
            file_id = int(file_id_raw)
            path = Path(file_info["path"])
            if not path.exists():
                raise FileNotFoundError(f"Index file_id={file_id} path does not exist: {path}")
            loaded_file_paths[file_id] = path
            loaded_file_sizes[file_id] = int(path.stat().st_size)

        loaded_index: Dict[int, BlockLocation] = {}
        for block_id_raw, location in manifest.get("index", {}).items():
            block_id = int(block_id_raw)
            file_id = int(location["file_id"])
            if file_id not in loaded_file_paths:
                raise KeyError(f"Block {block_id} references missing file_id={file_id}")
            state_payload = location.get("state")
            state_extent = None
            if state_payload is not None:
                if index_version < 2:
                    raise ValueError(
                        f"Block {block_id} has a state extent in a version-1 index"
                    )
                state_file_id = int(state_payload["file_id"])
                if state_file_id not in loaded_file_paths:
                    raise KeyError(
                        f"Block {block_id} state references missing file_id={state_file_id}"
                    )
                row_count = int(state_payload["row_count"])
                state_size = int(state_payload["size"])
                state_offset = int(state_payload["offset"])
                if row_count <= 0 or state_size <= 0:
                    raise ValueError(f"Block {block_id} has an empty state extent")
                encoding = str(state_payload.get("encoding", CODEC_FP32))
                if encoding not in {CODEC_FP32, CODEC_FP16, CODEC_INT8, CODEC_CALIBRATED, CODEC_FIXED}:
                    raise ValueError(
                        f"Block {block_id} has unsupported state encoding {encoding!r}"
                    )
                raw_size = int(
                    state_payload.get(
                        "raw_size", row_count * STATE_PARAM_DIM * 4
                    )
                )
                if raw_size != row_count * STATE_PARAM_DIM * 4:
                    raise ValueError(
                        f"Block {block_id} state raw_size {raw_size} does not match "
                        f"row_count {row_count} x {STATE_PARAM_DIM} float32"
                    )
                if index_version < 3 and encoding != CODEC_FP32:
                    raise ValueError(
                        f"Block {block_id} version-2 state extent cannot use {encoding!r}"
                    )
                if index_version < 3 and state_size != raw_size:
                    raise ValueError(
                        f"Block {block_id} FP32 state extent size {state_size} does not match "
                        f"raw_size {raw_size}"
                    )
                if state_offset < 0 or state_offset + state_size > loaded_file_sizes[state_file_id]:
                    raise ValueError(
                        f"Block {block_id} state extent exceeds file_id={state_file_id}"
                    )
                state_extent = StateExtent(
                    file_id=state_file_id,
                    offset=state_offset,
                    size=state_size,
                    row_count=row_count,
                    step=int(state_payload.get("step", 0)),
                    raw_size=raw_size,
                    encoding=encoding,
                )
            parameter_offset = int(location["offset"])
            parameter_size = int(location["size"])
            if not 0 <= block_id < self.num_blocks:
                raise ValueError(f"Invalid manifest block id {block_id}")
            if parameter_offset < 0 or not 0 < parameter_size <= self.bytes_per_block:
                raise ValueError(f"Invalid parameter extent for block {block_id}")
            if parameter_offset + parameter_size > loaded_file_sizes[file_id]:
                # Historical bases may have an unpadded final block.
                if not (file_id == 0 and block_id == self.num_blocks - 1
                        and parameter_offset < loaded_file_sizes[file_id]):
                    raise ValueError(f"Parameter extent exceeds file for block {block_id}")
            loaded_index[block_id] = BlockLocation(
                file_id=file_id,
                offset=int(location["offset"]),
                size=int(location["size"]),
                version=int(location["version"]),
                state=state_extent,
            )

        if len(loaded_index) != int(self.num_blocks):
            raise ValueError(
                f"Index block count mismatch: manifest={len(loaded_index)} runtime={self.num_blocks}"
            )

        self._close_file_handles()
        with self.index_lock:
            self.file_paths = loaded_file_paths
            self.index = loaded_index
        with self.patch_counter_lock:
            max_file_id = max(loaded_file_paths.keys()) if loaded_file_paths else 0
            self.next_patch_id = max(int(manifest.get("next_patch_id", 1)), max_file_id + 1)
        if self.mode == "inplace":
            previous_live_path = self._live_path
            if self._live_fd is not None:
                os.close(self._live_fd)
            self._initialize_inplace()
            # Reserve enough for every old encoded extent before the first
            # private slot is allocated. Bytes and encoding remain unchanged.
            imported_capacity = max((loc.state.size for loc in loaded_index.values()
                                     if loc.state is not None), default=0)
            self.state_slot_bytes = align4096(max(self.state_slot_bytes, imported_capacity))
            self.slot_bytes = self.parameter_slot_bytes + self.state_slot_bytes
            self._import_inplace()
            previous_live_path.unlink(missing_ok=True)
        print(
            f"[LogStorage] Loaded index manifest {manifest_path} "
            f"files={len(self.file_paths)} next_patch_id={self.next_patch_id}"
        )
        return manifest

    def _patch_state(self):
        with self.index_lock:
            index_snapshot = dict(self.index)
            file_paths_snapshot = dict(self.file_paths)
        patch_paths = {
            int(file_id): Path(path)
            for file_id, path in file_paths_snapshot.items()
            if int(file_id) != 0
        }
        patch_bytes = sum(
            path.stat().st_size for path in patch_paths.values() if path.exists()
        )
        live_block_ids = sorted(
            block_id
            for block_id, location in index_snapshot.items()
            if int(location.file_id) != 0
        )
        live_bytes = sum(
            int(index_snapshot[block_id].size)
            + (int(index_snapshot[block_id].state.size) if index_snapshot[block_id].state else 0)
            for block_id in live_block_ids
        )
        return index_snapshot, file_paths_snapshot, patch_paths, patch_bytes, live_block_ids, live_bytes

    def _compaction_needed(self) -> bool:
        if self.mode == "inplace":
            return False
        _, _, patch_paths, patch_bytes, _, live_bytes = self._patch_state()
        stale_bytes = max(0, patch_bytes - live_bytes)
        return len(patch_paths) >= self.max_patch_files or (
            self.max_stale_patch_bytes > 0
            and stale_bytes >= self.max_stale_patch_bytes
        )

    def _is_managed_patch(self, path: Path) -> bool:
        try:
            return (
                path.parent.resolve() == self.storage_dir.resolve()
                and path.name.startswith("patch_")
                and path.suffix == ".bin"
            )
        except OSError:
            return False

    def estimate_next_compaction_output_bytes(
        self,
        *,
        min_patches: int = 2,
        max_patches: Optional[int] = None,
    ) -> int:
        """Estimate temporary output space for the next bounded compaction."""
        if self.mode == "inplace":
            return 0
        min_patches = max(1, int(min_patches))
        max_patches = max(
            min_patches,
            int(self.compaction_batch_files if max_patches is None else max_patches),
        )
        index_snapshot, _, patch_paths, _, _, _ = self._patch_state()
        selected_file_ids = set(sorted(patch_paths)[:max_patches])
        if len(selected_file_ids) < min_patches:
            return 0
        return sum(
            int(location.size)
            for location in index_snapshot.values()
            if int(location.file_id) in selected_file_ids
        )

    def compact_patches(
        self,
        min_patches: int = 2,
        force: bool = False,
        max_patches: Optional[int] = None,
    ) -> bool:
        """Merge one bounded batch of the oldest patches.

        The long copy phase shares the reader side of the storage RWLock, so
        foreground reads remain available. Only the atomic index switch and
        old-file retirement take the writer side.
        """
        if self.mode == "inplace":
            self.assert_healthy()
            return False
        min_patches = max(1, int(min_patches))
        max_patches = max(
            min_patches,
            int(self.compaction_batch_files if max_patches is None else max_patches),
        )

        with self._write_lock:
            start_time = time.time()
            temp_path = None
            final_path = None
            switched = False

            try:
                with self._storage_operation():
                    (
                        index_snapshot,
                        _,
                        patch_paths,
                        _,
                        _,
                        _,
                    ) = self._patch_state()
                    if len(patch_paths) < min_patches:
                        return False
                    if not force and not self._compaction_needed():
                        return False

                    selected_file_ids = sorted(patch_paths)[:max_patches]
                    if len(selected_file_ids) < min_patches:
                        return False
                    selected_paths = {
                        file_id: patch_paths[file_id]
                        for file_id in selected_file_ids
                    }
                    selected_input_bytes = sum(
                        path.stat().st_size
                        for path in selected_paths.values()
                        if path.exists()
                    )
                    live_block_ids = sorted(
                        block_id
                        for block_id, location in index_snapshot.items()
                        if int(location.file_id) in selected_paths
                    )

                    with self.patch_counter_lock:
                        compacted_file_id = self.next_patch_id
                        self.next_patch_id += 1

                    timestamp = int(time.time() * 1_000_000)
                    temp_path = self.storage_dir / (
                        f".tide_compact_{compacted_file_id:06d}_{timestamp}.tmp"
                    )
                    final_path = self.storage_dir / (
                        f"patch_{compacted_file_id:06d}_{timestamp}_compact.bin"
                    )
                    new_locations: Dict[int, BlockLocation] = {}
                    output_bytes = 0

                    if live_block_ids:
                        with open(temp_path, "wb") as output:
                            for chunk_start in range(0, len(live_block_ids), 256):
                                block_ids = live_block_ids[chunk_start:chunk_start + 256]
                                blocks = self._read_blocks_uncoordinated(block_ids)
                                chunk_states = self._read_block_states_uncoordinated(block_ids)
                                for block_id in block_ids:
                                    tensor = blocks[block_id]
                                    data = tensor.numpy().astype(
                                        np.float32,
                                        copy=False,
                                    ).tobytes()
                                    output.write(data)
                                    previous = index_snapshot[block_id]
                                    block_offset = output_bytes
                                    output_bytes += len(data)
                                    state_extent = None
                                    if previous.state is not None:
                                        payload = chunk_states.get(block_id)
                                        if payload is None:
                                            raise RuntimeError(
                                                f"Missing state extent while compacting block {block_id}"
                                            )
                                        state_payload = payload["payload"]
                                        if not isinstance(state_payload, StatePayload):
                                            raise RuntimeError(
                                                f"Invalid state payload while compacting block {block_id}"
                                            )
                                        state_bytes = state_payload.as_bytes()
                                        output.write(state_bytes)
                                        state_extent = StateExtent(
                                            file_id=compacted_file_id,
                                            offset=output_bytes,
                                            size=len(state_bytes),
                                            row_count=int(previous.state.row_count),
                                            step=int(previous.state.step),
                                            raw_size=int(state_payload.raw_size),
                                            encoding=str(state_payload.codec),
                                        )
                                        output_bytes += len(state_bytes)
                                    new_locations[block_id] = BlockLocation(
                                        file_id=compacted_file_id,
                                        offset=block_offset,
                                        size=len(data),
                                        version=int(previous.version),
                                        state=state_extent,
                                    )
                            output.flush()
                            os.fsync(output.fileno())
                        os.replace(temp_path, final_path)

                managed_input_bytes = 0
                with self._exclusive_maintenance():
                    with self.index_lock:
                        for block_id in live_block_ids:
                            if self.index.get(block_id) != index_snapshot[block_id]:
                                raise RuntimeError(
                                    "Storage index changed during incremental compaction"
                                )

                        new_index = dict(self.index)
                        new_index.update(new_locations)
                        new_file_paths = dict(self.file_paths)
                        for file_id in selected_file_ids:
                            new_file_paths.pop(file_id, None)
                        if live_block_ids:
                            new_file_paths[compacted_file_id] = final_path
                        self.index = new_index
                        self.file_paths = new_file_paths
                        self._close_file_handles()
                        switched = True

                    for path in selected_paths.values():
                        if not self._is_managed_patch(path):
                            continue
                        try:
                            managed_input_bytes += path.stat().st_size
                            path.unlink()
                        except FileNotFoundError:
                            pass
                        except OSError as exc:
                            print(
                                f"[LogStorage] Warning: failed to retire compacted "
                                f"patch {path}: {exc}"
                            )

                self.stats["compactions"] += 1
                self.stats["compaction_input_bytes"] += int(selected_input_bytes)
                self.stats["compaction_output_bytes"] += int(output_bytes)
                self.stats["compaction_reclaimed_bytes"] += max(
                    0,
                    int(managed_input_bytes) - int(output_bytes),
                )
                remaining_patches = len(patch_paths) - len(selected_paths)
                if live_block_ids:
                    remaining_patches += 1
                print(
                    f"[LogStorage] Incrementally compacted {len(selected_paths)} oldest "
                    f"patches into {len(live_block_ids)} live blocks "
                    f"({output_bytes / (1024 ** 3):.2f} GiB), "
                    f"remaining_patches={remaining_patches}, "
                    f"time={time.time() - start_time:.2f}s"
                )
                return True
            finally:
                if temp_path is not None:
                    temp_path.unlink(missing_ok=True)
                if not switched and final_path is not None:
                    final_path.unlink(missing_ok=True)

    def maybe_compact(self, min_patches: int = 2, force: bool = False) -> bool:
        """Run one incremental maintenance pass when explicitly scheduled."""
        return self.compact_patches(min_patches=min_patches, force=force)

    def compact_for_checkpoint(self, min_patches: int = 2) -> int:
        """Drain patches through bounded compaction passes at a safe point."""
        return self.compact_to_patch_count(
            target_patch_files=1,
            min_patches=min_patches,
        )["rounds"]

    def compact_to_patch_count(
        self,
        *,
        target_patch_files: int,
        min_patches: int = 2,
    ) -> Dict[str, int]:
        """Compact bounded batches until the active patch count reaches a low watermark."""
        self.assert_healthy()
        target_patch_files = max(1, int(target_patch_files))
        before = self.get_stats()
        rounds = 0
        while int(self.get_stats()["num_patches"]) > target_patch_files:
            previous_count = int(self.get_stats()["num_patches"])
            if not self.compact_patches(min_patches=min_patches, force=True):
                break
            rounds += 1
            current_count = int(self.get_stats()["num_patches"])
            if current_count >= previous_count:
                raise RuntimeError(
                    "Incremental compaction made no patch-count progress: "
                    f"before={previous_count} after={current_count}"
                )
        after = self.get_stats()
        return {
            "rounds": int(rounds),
            "before_patches": int(before["num_patches"]),
            "after_patches": int(after["num_patches"]),
            "input_bytes": int(
                self.stats["compaction_input_bytes"]
                - before["compaction_input_bytes"]
            ),
            "output_bytes": int(
                self.stats["compaction_output_bytes"]
                - before["compaction_output_bytes"]
            ),
            "reclaimed_bytes": int(
                self.stats["compaction_reclaimed_bytes"]
                - before["compaction_reclaimed_bytes"]
            ),
        }

    def compact(self, min_patches: int = 10) -> bool:
        """Compatibility wrapper for explicit maintenance callers."""
        return self.compact_patches(min_patches=min_patches, force=True)

    def get_stats(self) -> Dict:
        """Get storage statistics."""
        _, file_paths, patch_paths, patch_bytes, live_block_ids, live_bytes = self._patch_state()
        mutable_paths = [p for fid, p in file_paths.items() if fid != 0] if self.mode == "inplace" else []
        if self.mode == "inplace":
            patch_paths, patch_bytes, live_block_ids, live_bytes = {}, 0, [], 0
        total_files = len(file_paths)
        total_size = sum(p.stat().st_size for p in file_paths.values() if p.exists())

        return {
            **self.stats,
            "storage_mode": self.mode,
            "slot_count": len(self._slots),
            "slot_bytes": self.slot_bytes if self.mode == "inplace" else 0,
            "parameter_slot_bytes": self.parameter_slot_bytes if self.mode == "inplace" else 0,
            "state_slot_bytes": self.state_slot_bytes if self.mode == "inplace" else 0,
            "logical_bytes": total_size,
            "mutable_logical_bytes": sum(p.stat().st_size for p in mutable_paths if p.exists()),
            "mutable_physical_bytes": sum(getattr(p.stat(), "st_blocks", 0) * 512 for p in mutable_paths if p.exists()),
            "physical_bytes": sum(getattr(p.stat(), "st_blocks", 0) * 512 for p in file_paths.values() if p.exists()),
            "live_payload_bytes": sum(loc.size + (loc.state.size if loc.state else 0) for loc in self.index.values()),
            "failed": self._failure is not None,
            'total_files': total_files,
            'total_size_mb': total_size / 1024 / 1024,
            'num_patches': len(patch_paths),
            'patch_size_mb': patch_bytes / 1024 / 1024,
            'live_patch_blocks': len(live_block_ids),
            'live_patch_size_mb': live_bytes / 1024 / 1024,
            'stale_patch_size_mb': max(0, patch_bytes - live_bytes) / 1024 / 1024,
        }

    def _close_file_handles(self) -> None:
        for fh in self.file_handles.values():
            if hasattr(fh, 'close'):
                fh.close()
        self.file_handles.clear()

    def close(self):
        """Stop maintenance and close all file handles."""
        self._stop_idle_maintenance()
        with self._write_lock, self._exclusive_maintenance():
            self._closed = True
            try:
                self._close_file_handles()
            finally:
                if self._live_fd is not None:
                    try:
                        os.close(self._live_fd)
                    finally:
                        self._live_fd = None
        try:
            stats = self.get_stats()
        except Exception as exc:
            stats = {"error": str(exc)}
        if "error" in stats:
            print(f"[LogStorage] Closed with stats error: {stats['error']}")
        else:
            print(
                "[LogStorage] Closed summary: "
                f"reads={stats.get('reads', 0)} "
                f"writes={stats.get('writes', 0)} "
                f"patches={stats.get('patches_created', 0)} "
                f"files={stats.get('total_files', 0)} "
                f"size_mb={stats.get('total_size_mb', 0.0):.1f}"
            )
