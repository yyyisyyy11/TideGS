"""Validate once, upload compressed v1 bytes, and decode directly into slots.

The two 16 MiB pinned stages and two 16 MiB demand GPU arenas are bounded.
Prefetch owns separate GPU tensors whose *live tensor storage* is capped at
512 MiB by default, including cancelled transfers that have not completed.
This cap is distinct from memory reserved by PyTorch's caching allocator.
Uploading never accesses resident state. The caller owns slot/version leases
and supplies the events that make those slots safe to overwrite.
"""
from __future__ import annotations

import dataclasses
import threading
import time
from dataclasses import dataclass

import numpy as np
import torch
from utils import scaling_diag as diag

from .state_quantization import (
    CODEBOOK_ID, CODEC_FP16, CODEC_FP32, CODEC_INT8, HEADER, MAGIC,
    PAYLOAD_VERSION, SIGNED_CODEBOOK_TAG, POSITIVE_CODEBOOK_TAG,
    STATE_WIDTH, StatePayload, _WIDTHS, get_codebook,
)
from .state_errors import DecoderBusy
from .state_prefetch import upload_control_bytes
from .state_quantization_triton_batch import (
    ResidentStateDescriptor, build_resident_state_descriptor,
)
from .state_triton import triton, tl
from .state_fixed_codebook import get_device_codebook

MIB = 1024 * 1024
DEFAULT_PREFETCH_BYTES = 512 * MIB
PREFETCH_BUCKET_BYTES = 256 * 1024
MAX_BATCH = 16
MAX_TILES = 944
CONTROL_BYTES = upload_control_bytes(1)
DESCRIPTOR_DTYPE = np.dtype([
    ("kind", "u1"), ("mode", "u1"), ("group", "<u2"),
    ("logical", "<u4"), ("count", "<u4"), ("nnz", "<u4"),
    ("offset", "<u4"), ("size", "<u4"), ("scale", "<f4"),
    ("reserved", "<u4"),
])
_POPCOUNT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


class UnsupportedPayload(ValueError):
    """A valid payload needs the existing compatibility decoder."""


@dataclass(frozen=True, eq=False)
class PreparedPayload:
    payload: StatePayload
    row_count: int
    tile_count: int
    data_start: int
    descriptors: np.ndarray
    supported: bool
    unsupported_reason: str = ""
    parse_ms: float = 0.0
    descriptor_start: int = HEADER.size
    lut_offset: int = 0
    codebook_kind: int = 0  # legacy=0, payload-embedded=1, fixed=2
    qtile_size: int = 512


@dataclass(frozen=True)
class _CachedPreparedPlan:
    """Validated metadata only; never retain the owning StatePayload."""
    row_count: int
    tile_count: int
    data_start: int
    descriptors: np.ndarray
    supported: bool
    unsupported_reason: str
    descriptor_start: int
    lut_offset: int
    codebook_kind: int
    qtile_size: int


def _payload_cache_signature(payload: StatePayload):
    return (id(payload.payload), payload.codec, payload.row_count, payload.raw_size,
            payload.qtile_size, payload.codebook_id, payload.fp16_fallback_tiles,
            payload.fp32_fallback_tiles)


def _cached_prepared_plan(payload):
    if type(payload) is StatePayload and type(payload.payload) is bytes:
        entry = getattr(payload, "_cached_prepared_entry", None)
        if (isinstance(entry, tuple) and len(entry) == 2
                and entry[0] == _payload_cache_signature(payload)
                and type(entry[1]) is _CachedPreparedPlan):
            return entry[1]
    return None


def _validate_sparse_bitmaps_scalar(data, header_size, count, offset, nnz, sparse):
    """Compatibility/reference validation for arbitrary tile layouts."""
    for i in np.flatnonzero(sparse):
        n = int(count[i])
        bitmap = np.frombuffer(data, dtype=np.uint8, count=(n + 7) // 8,
                               offset=header_size + int(offset[i]))
        total = int(_POPCOUNT[bitmap[:-1]].sum(dtype=np.uint64))
        last = int(bitmap[-1]) & ((1 << (n % 8)) - 1 if n % 8 else 255)
        total += int(_POPCOUNT[last])
        if total != int(nnz[i]):
            raise ValueError("sparse state bitmap/nonzero count mismatch")


def _validate_sparse_bitmaps_bounded(data, header_size, count, offset, nnz, sparse):
    """Validate already checked bounded descriptors with at most 944 x 64 bytes.

    Call only after descriptor sizes, bounds and coverage have been checked.
    Padded lanes use index zero *before* gathering, including a short final tile
    at the very end of the payload; masking a gathered result is insufficient.
    """
    selected = np.flatnonzero(sparse)
    if not selected.size:
        return
    counts = count[selected]
    lengths = (counts + 7) // 8
    lanes = np.arange(64, dtype=np.uint64)[None, :]
    valid = lanes < lengths[:, None]
    indices = np.where(valid, header_size + offset[selected, None] + lanes, 0)
    bitmap = np.frombuffer(data, dtype=np.uint8)[indices.astype(np.intp)]
    remainder = counts % 8
    tail_mask = np.where(remainder != 0, (1 << remainder) - 1, 255).astype(np.uint8)
    masks = np.where(lanes == lengths[:, None] - 1, tail_mask[:, None], 255)
    bitmap = np.where(valid, bitmap & masks.astype(np.uint8), 0)
    totals = _POPCOUNT[bitmap].sum(axis=1, dtype=np.uint64)
    if np.any(totals != nnz[selected]):
        raise ValueError("sparse state bitmap/nonzero count mismatch")


def prepare_payload(payload: StatePayload) -> PreparedPayload:
    """Reuse validation only for an exact, immutable StatePayload instance."""
    cached = _cached_prepared_plan(payload)
    if cached is not None:
        return PreparedPayload(payload=payload, **vars(cached))
    prepared = _prepare_payload_uncached(payload)
    if type(payload) is StatePayload and type(payload.payload) is bytes:
        cached = _CachedPreparedPlan(**{
            field.name: getattr(prepared, field.name)
            for field in dataclasses.fields(_CachedPreparedPlan)
        })
        object.__setattr__(payload, "_cached_prepared_entry",
                           (_payload_cache_signature(payload), cached))
    return prepared


def _prepare_payload_uncached(payload: StatePayload) -> PreparedPayload:
    """Fully validate a v1 payload without creating CUDA tensors.

    All arithmetic over wire uint32 fields is promoted before addition. Valid
    unsupported layouts return a plan; corrupt inputs always raise ValueError.
    """
    started = time.perf_counter()
    if not isinstance(payload, StatePayload):
        raise TypeError("expected StatePayload")
    if payload.row_count <= 0 or payload.raw_size != payload.row_count * STATE_WIDTH * 4:
        raise ValueError("invalid state payload row_count/raw_size")
    if not isinstance(payload.payload, bytes):
        payload = dataclasses.replace(payload, payload=bytes(payload.payload))
    data = payload.payload
    empty = np.empty(0, dtype=DESCRIPTOR_DTYPE)
    empty.flags.writeable = False
    if payload.codec == "fixed_int8_v1":
        from .state_fixed_quantization import PREFIX_SIZE, parse_fixed
        desc, data_start, _profile = parse_fixed(payload)
        qtile = int(HEADER.unpack_from(data)[5])
        bounded = (payload.row_count <= 4096 and len(desc) <= MAX_TILES
                   and qtile in (512, 2048))
        reason = "" if bounded else "shape/tile layout outside bounded GPU fast path"
        return PreparedPayload(payload, payload.row_count, len(desc), data_start, desc,
                               not reason, reason, (time.perf_counter() - started) * 1000,
                               PREFIX_SIZE, 0, 2, qtile)
    if payload.codec == "calibrated_int8_v1":
        from .state_calibrated_quantization import (
            PREFIX_SIZE, LUT_DIGEST_SIZE, parse_calibrated,
        )
        descriptors, data_start, _profile = parse_calibrated(payload)
        desc = np.frombuffer(data, dtype=DESCRIPTOR_DTYPE,
                             count=len(descriptors), offset=PREFIX_SIZE)
        qtile = int(HEADER.unpack_from(data)[5])
        bounded = (payload.row_count <= 4096 and qtile == 512
                   and len(desc) <= MAX_TILES and not np.any(desc['count'] > 512))
        reason = "" if bounded else "shape/tile layout outside bounded GPU fast path"
        for i in np.flatnonzero(desc['mode'] == 3):
            values = np.frombuffer(data, dtype='<f2', count=int(desc['count'][i]),
                                   offset=data_start + int(desc['offset'][i]))
            if np.isnan(values).any():
                reason = "FP16 NaN requires compatibility decoder"
                break
        return PreparedPayload(payload, payload.row_count, len(desc), data_start, desc,
                               not reason, reason, (time.perf_counter() - started) * 1000,
                               PREFIX_SIZE, HEADER.size + LUT_DIGEST_SIZE)
    if payload.codec in (CODEC_FP16, CODEC_FP32):
        size = payload.row_count * STATE_WIDTH * (2 if payload.codec == CODEC_FP16 else 4)
        if len(data) != size:
            raise ValueError("invalid raw state payload length")
        return PreparedPayload(payload, payload.row_count, 0, 0, empty, False,
                               "raw codec", (time.perf_counter() - started) * 1000)
    if payload.codec != CODEC_INT8:
        raise ValueError("unsupported state payload codec")
    if len(data) < HEADER.size:
        raise ValueError("state payload is shorter than its header")
    (magic, version, _flags, rows, width, qtile, tiles, raw_size, header_size,
     data_size, m_book, v_book, _r0, _r1) = HEADER.unpack_from(data)
    if magic != MAGIC or version != PAYLOAD_VERSION:
        raise ValueError("unsupported state payload magic/version")
    if m_book != SIGNED_CODEBOOK_TAG or v_book != POSITIVE_CODEBOOK_TAG:
        raise ValueError("state payload uses an unsupported codebook")
    if payload.codebook_id and payload.codebook_id != CODEBOOK_ID:
        raise ValueError("state payload codebook metadata mismatch")
    if qtile <= 0 or tiles <= 0:
        raise ValueError("state payload has invalid tile metadata")
    if payload.qtile_size and payload.qtile_size != qtile:
        raise ValueError("state payload tile-size metadata mismatch")
    if width != STATE_WIDTH or rows != payload.row_count or raw_size != payload.raw_size:
        raise ValueError("state payload shape/raw-size metadata mismatch")
    if header_size != HEADER.size + tiles * 32:
        raise ValueError("state payload header size mismatch")
    if header_size + data_size != len(data):
        raise ValueError("state payload data size mismatch")
    desc = np.frombuffer(data, dtype=DESCRIPTOR_DTYPE, count=tiles, offset=HEADER.size)
    kind, mode, group = desc["kind"], desc["mode"], desc["group"]
    count = desc["count"].astype(np.uint64)
    logical = desc["logical"].astype(np.uint64)
    nnz = desc["nnz"].astype(np.uint64)
    offset = desc["offset"].astype(np.uint64)
    size = desc["size"].astype(np.uint64)
    if np.any(kind > 1) or np.any(mode > 4) or np.any(group >= 6) or np.any(count == 0):
        raise ValueError("state payload has an invalid tile descriptor")
    widths = np.asarray(_WIDTHS, dtype=np.uint64)[group]
    if np.any(logical + count > np.uint64(rows) * widths):
        raise ValueError("state payload tile exceeds its component group")
    if np.any(offset + size > data_size):
        raise ValueError("state payload tile exceeds its data section")
    if np.any(~np.isfinite(desc["scale"])) or np.any(nnz > count):
        raise ValueError("invalid state tile scale/nonzero count")
    zero, dense, sparse, half, full = (mode == i for i in range(5))
    if np.any(zero & ((size != 0) | (nnz != 0))):
        raise ValueError("zero state tile must not contain data")
    if np.any((dense | sparse) & (desc["scale"] <= 0)):
        raise ValueError("INT8 state tile scale must be positive")
    expected = np.where(zero, 0, np.where(dense, count, np.where(
        sparse, (count + 7) // 8 + nnz, np.where(half, count * 2, count * 4))))
    if np.any(size != expected):
        raise ValueError("state payload tile length mismatch")
    for k in (0, 1):
        for g, w in enumerate(_WIDTHS):
            selected = np.flatnonzero((kind == k) & (group == g))
            order = selected[np.argsort(logical[selected], kind="stable")]
            starts, ends = logical[order], (logical + count)[order]
            if (not len(order) or starts[0] != 0 or ends[-1] != rows * w
                    or np.any(starts[1:] != ends[:-1])):
                raise ValueError("state payload has a gap/overlap or incomplete component coverage")
    bounded = (1 <= rows <= 4096 and qtile == 512 and tiles <= MAX_TILES
               and not np.any(count > 512))
    validator = (_validate_sparse_bitmaps_bounded if bounded
                 else _validate_sparse_bitmaps_scalar)
    validator(data, header_size, count, offset, nnz, sparse)
    reason = "" if bounded else "shape/tile layout outside bounded GPU fast path"
    for i in np.flatnonzero(half):
        values = np.frombuffer(data, dtype="<f2", count=int(count[i]),
                               offset=header_size + int(offset[i]))
        if np.isnan(values).any():
            reason = "FP16 NaN requires compatibility decoder"
            break
    return PreparedPayload(payload, rows, tiles, header_size, desc, not reason,
                           reason, (time.perf_counter() - started) * 1000)


if triton is not None:
    @triton.jit
    def _store_component(P0, P1, P2, P3, P4, P5, P6, P7, P8, P9, P10, P11,
                         kind, group, slot, block_size, logical, lane, bits, valid):
        if kind == 0:
            if group == 0:
                dest = P0
            elif group == 1:
                dest = P1
            elif group == 2:
                dest = P2
            elif group == 3:
                dest = P3
            elif group == 4:
                dest = P4
            else:
                dest = P5
        else:
            if group == 0:
                dest = P6
            elif group == 1:
                dest = P7
            elif group == 2:
                dest = P8
            elif group == 3:
                dest = P9
            elif group == 4:
                dest = P10
            else:
                dest = P11
        width = 3
        if group == 1:
            width = 1
        elif group == 3:
            width = 4
        elif group == 5:
            width = 45
        address = slot.to(tl.int64) * block_size * width + logical + lane
        tl.store(dest.to(tl.pointer_type(tl.uint32)) + address, bits, valid)

    @triton.jit
    def _decode_kernel(ARENA, MAP, M_BOOK, V_BOOK, FIXED_BOOK,
                       P0, P1, P2, P3, P4, P5, P6, P7, P8, P9, P10, P11,
                       BLOCK_SIZE, SELECTED, QTILE_: tl.constexpr):
        tile = tl.program_id(0)
        choices = tl.arange(0, 16)
        prefixes = tl.load(MAP + choices * 4 + 2, choices < SELECTED, other=0)
        lengths = tl.load(MAP + choices * 4 + 3, choices < SELECTED, other=0)
        match = (choices < SELECTED) & (tile >= prefixes) & (tile < prefixes + lengths)
        entry = tl.sum(tl.where(match, choices, 0), 0)
        source = tl.load(MAP + entry * 4)
        slot = tl.load(MAP + entry * 4 + 1)
        local_tile = tile - tl.load(MAP + entry * 4 + 2)
        control = ARENA.to(tl.pointer_type(tl.uint32)) + source * 8
        payload_base = tl.load(control)
        data_base = tl.load(control + 1)
        descriptor_base = tl.load(control + 5)
        lut_base = tl.load(control + 6)
        calibrated = tl.load(control + 7)
        descriptor = (ARENA + descriptor_base + local_tile * 32).to(tl.pointer_type(tl.uint32))
        flags = tl.load(descriptor)
        kind = flags & 255
        mode = (flags >> 8) & 255
        group = flags >> 16
        logical = tl.load(descriptor + 1)
        # Wire descriptors are uint32, but validated fast-path counts are at
        # most QTILE_. Keep sparse division/scan offsets signed for Triton 3.0.
        count = tl.load(descriptor + 2).to(tl.int32)
        offset = tl.load(descriptor + 4)
        scale = tl.load(descriptor + 6).to(tl.float32, bitcast=True)
        lane = tl.arange(0, QTILE_)
        valid = lane < count
        bits = tl.full((QTILE_,), 0, tl.uint32)
        data = ARENA + data_base + offset
        if (mode == 1) | (mode == 2):
            active = valid
            code_offset = lane
            if mode == 2:
                bitmap = tl.load(data + lane // 8, valid, other=0).to(tl.uint32)
                active = valid & (((bitmap >> (lane % 8)) & 1) != 0)
                prefix = tl.cumsum(active.to(tl.int32), 0)
                code_offset = (count + 7) // 8 + prefix - 1
            codes = tl.load(data + code_offset, active, other=0).to(tl.int32)
            if calibrated == 2:
                values = tl.load(FIXED_BOOK + (kind * 6 + group) * 256 + codes) * scale
            elif calibrated == 1:
                table = (ARENA + lut_base).to(tl.pointer_type(tl.float32))
                values = tl.load(table + (kind * 6 + group) * 256 + codes) * scale
            elif kind == 0:
                values = tl.load(M_BOOK + codes) * scale
            else:
                values = tl.load(V_BOOK + codes) * scale
            bits = tl.where(active, values, 0.).to(tl.uint32, bitcast=True)
        elif mode == 3:
            low = tl.load(data + lane * 2, valid, other=0).to(tl.uint16)
            high = tl.load(data + lane * 2 + 1, valid, other=0).to(tl.uint16)
            half_bits = (low | (high << 8)).to(tl.uint16)
            bits = half_bits.to(tl.float16, bitcast=True).to(tl.float32).to(tl.uint32, bitcast=True)
        elif mode == 4:
            for byte in tl.static_range(4):
                part = tl.load(data + lane * 4 + byte, valid, other=0).to(tl.uint32)
                bits = bits | (part << (8 * byte))
        _store_component(P0, P1, P2, P3, P4, P5, P6, P7, P8, P9, P10, P11,
                         kind, group, slot, BLOCK_SIZE, logical, lane, bits, valid)

    @triton.jit
    def _clear_kernel(MAP, P0, P1, P2, P3, P4, P5, P6, P7, P8, P9, P10, P11,
                      BLOCK_SIZE, SELECTED):
        task = tl.program_id(0)
        lo = tl.full((), 0, tl.int32)
        hi = SELECTED
        while lo < hi:
            mid = (lo + hi) // 2
            prefix = tl.load(MAP + mid * 4 + 2)
            length = tl.load(MAP + mid * 4 + 3)
            go_right = task >= prefix + length
            lo = tl.where(go_right, mid + 1, lo)
            hi = tl.where(go_right, hi, mid)
        entry = lo
        slot = tl.load(MAP + entry * 4)
        rows = tl.load(MAP + entry * 4 + 1)
        task -= tl.load(MAP + entry * 4 + 2)
        remaining = BLOCK_SIZE - rows
        half_tiles = tl.full((), 0, tl.int32)
        for g in tl.static_range(6):
            width = 3
            if g == 1:
                width = 1
            elif g == 3:
                width = 4
            elif g == 5:
                width = 45
            half_tiles += (remaining * width + 511) // 512
        kind = (task >= half_tiles).to(tl.int32)
        task -= kind * half_tiles
        cursor = tl.full((), 0, tl.int32)
        group = tl.full((), 0, tl.int32)
        group_start = tl.full((), 0, tl.int32)
        group_width = tl.full((), 3, tl.int32)
        for g in tl.static_range(6):
            width = 3
            if g == 1:
                width = 1
            elif g == 3:
                width = 4
            elif g == 5:
                width = 45
            length = (remaining * width + 511) // 512
            here = (task >= cursor) & (task < cursor + length)
            group = tl.where(here, g, group)
            group_start = tl.where(here, cursor, group_start)
            group_width = tl.where(here, width, group_width)
            cursor += length
        logical = rows * group_width + (task - group_start) * 512
        lane = tl.arange(0, 512)
        valid = logical + lane < BLOCK_SIZE * group_width
        bits = tl.full((512,), 0, tl.uint32)
        _store_component(P0, P1, P2, P3, P4, P5, P6, P7, P8, P9, P10, P11,
                         kind, group, slot, BLOCK_SIZE, logical, lane, bits, valid)


_books_lock = threading.Lock()
_books_cache = {}


def _codebooks(device):
    with _books_lock, torch.cuda.device(device):
        result = _books_cache.get(device)
        if result is None:
            books = (get_codebook(0, device), get_codebook(1, device))
            ready = torch.cuda.Event()
            ready.record(torch.cuda.current_stream(device))
            result = books, ready
            _books_cache[device] = result
        return result


class _ArenaSlot:
    def __init__(self, size, device=None):
        self.buffer = torch.empty(size, dtype=torch.uint8, device=device or "cpu",
                                  pin_memory=device is None)
        self.owner = None


class _MapSlot:
    def __init__(self, device):
        self.host = torch.empty((MAX_BATCH, 4), dtype=torch.int32, pin_memory=True)
        self.gpu = torch.empty((MAX_BATCH, 4), dtype=torch.int32, device=device)
        self.owner = None

    def release(self):
        self.owner = None


class _ClearStage:
    """Large clear maps borrow existing bounded upload arenas."""
    def __init__(self, host, demand):
        self.host_slot, self.demand_slot = host, demand
        self.host = host.buffer.view(torch.int32).reshape(-1, 4)
        self.gpu = demand.buffer.view(torch.int32).reshape(-1, 4)
        self.owner = self
        host.owner = demand.owner = self

    def release(self):
        self.owner = self.host_slot.owner = self.demand_slot.owner = None


class UploadedBatch:
    """A shared compressed GPU lease, possibly restored in disjoint subsets."""
    def __init__(self, decoder, prepareds, gpu, used, host_slot, demand_slot, prefetch):
        self.decoder, self.prepareds = decoder, tuple(prepareds)
        self.rows = tuple(p.row_count for p in prepareds)
        self.gpu, self.gpu_bytes = gpu, int(used)
        self.host_slot, self.demand_slot = host_slot, demand_slot
        self.prefetch = bool(prefetch)
        self.upload_event = self.upload_start = None
        self.upload_ready_to_reap = self.upload_done = False
        self._submission_complete = threading.Event()
        self._event_waiters = 0
        self.stats = {"pack_ms": 0., "h2d_ms": 0., "h2d_bytes": int(used)}
        self.remaining = set(range(len(prepareds)))
        self.reserved = set()
        self.active = set()
        self.dropped = self.released = self._upload_accounted = False

    def poll(self):
        with self.decoder._lock, torch.cuda.device(self.decoder.device):
            self.decoder._check()
            self.decoder._reap_locked()
            return self.released or self.upload_done

    def wait_ready(self):
        # Never hold a decoder lock during a CPU event wait.
        self._submission_complete.wait()
        event = None
        try:
            with self.decoder._lock:
                self.decoder._check()
                if not self.released and not self.upload_done:
                    event = self.upload_event
                    self._event_waiters += 1
            if event is not None:
                event.synchronize()
        except BaseException as error:
            self.decoder._fail(error)
            raise
        finally:
            with self.decoder._lock:
                if event is not None:
                    self._event_waiters -= 1
        self.poll()
        return self

    def drop(self):
        with self.decoder._lock, torch.cuda.device(self.decoder.device):
            self.dropped = True
            self.decoder._reap_locked()


class PendingRestore:
    """Retain input/destination leases until this restore's event completes."""
    def __init__(self, decoder, slot, uploaded, indices, buffers, kind):
        self.decoder, self.slot = decoder, slot
        self.uploaded, self.indices = uploaded, tuple(indices)
        self.buffers, self.kind = tuple(buffers), kind
        self.start_event = self.done_event = None
        self.h2d_start_event = self.h2d_done_event = None
        self.submit_ready = None
        self._event_waiters = 0
        self.stats = {"decode_ms": 0., "clear_ms": 0., "h2d_ms": 0., "h2d_bytes": 0}
        self.completed = self.finished = False

    def poll(self):
        with self.decoder._lock, torch.cuda.device(self.decoder.device):
            self.decoder._check()
            self.decoder._reap_locked()
            return self.completed

    def finish(self):
        event = None
        try:
            with self.decoder._lock:
                self.decoder._check()
                if self.finished:
                    return None
                if not self.completed:
                    event = self.done_event
                    self._event_waiters += 1
            if event is not None:
                event.synchronize()
        except BaseException as error:
            self.decoder._fail(error)
            raise
        finally:
            with self.decoder._lock:
                if event is not None:
                    self._event_waiters -= 1
        with self.decoder._lock, torch.cuda.device(self.decoder.device):
            self.decoder._reap_locked()
            self.finished = True
        return None

    wait = finish


class BatchStateDecoder:
    """Thread-safe bounded upload/restore engine; stage never writes slots."""
    def __init__(self, device, max_batch_size=8, max_inflight=2,
                 workspace_bytes=16 * MIB, prefetch_bytes=DEFAULT_PREFETCH_BYTES,
                 map_slots: int = 64):
        self.device = torch.device(device)
        if self.device.type != "cuda" or triton is None:
            raise ValueError("batch decoder requires CUDA and Triton")
        if self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        if not 1 <= int(max_batch_size) <= MAX_BATCH or not 1 <= int(max_inflight) <= 2:
            raise ValueError("batch size must be 1..16 and inflight slots 1..2")
        self.max_batch_size, self.max_inflight = int(max_batch_size), int(max_inflight)
        self.workspace_bytes, self.prefetch_bytes = int(workspace_bytes), int(prefetch_bytes)
        if (not CONTROL_BYTES <= self.workspace_bytes <= 16 * MIB
                or self.workspace_bytes % 16 or not 0 <= self.prefetch_bytes <= 2048 * MIB):
            raise ValueError("invalid decoder memory budget")
        self._lock = threading.RLock()
        self._failure = None
        self._uploads, self._pending = set(), set()
        self._quarantined_uploads = []
        self._timing_event_pool: list = []
        self._plain_event_pool: list = []
        self._prefetch_bucket_pool: dict[int, list[torch.Tensor]] = {}
        self._prefetch_pool_bytes = 0
        self._prefetch_live = self._prefetch_peak = 0
        self._stats = dict(parse_ms=0., pack_ms=0., h2d_ms=0., decode_ms=0., clear_ms=0.,
                           h2d_bytes=0, staged_batches=0, restore_batches=0, clear_batches=0,
                           unsupported=0)
        with torch.cuda.device(self.device):
            self.copy_stream = torch.cuda.Stream(device=self.device)
            self.decode_stream = torch.cuda.Stream(device=self.device)
            self._hosts = [_ArenaSlot(self.workspace_bytes) for _ in range(self.max_inflight)]
            self._demands = [_ArenaSlot(self.workspace_bytes, self.device) for _ in range(self.max_inflight)]
            self._maps = [_MapSlot(self.device) for _ in range(max(self.max_inflight, int(map_slots)))]
            self._books, books_ready = _codebooks(self.device)
            self._fixed_books, fixed_ready = get_device_codebook(self.device)
            allocated = torch.cuda.Event()
            allocated.record(torch.cuda.current_stream(self.device))
            self.copy_stream.wait_event(allocated)
            self.decode_stream.wait_event(allocated)
            self.decode_stream.wait_event(books_ready)
            self.decode_stream.wait_event(fixed_ready)

    def _check(self):
        if self._failure is not None:
            raise RuntimeError("batch decoder is broken after an asynchronous failure") from self._failure

    def _fail(self, error):
        with self._lock:
            self._failure = error

    def prepare(self, payload):
        result = prepare_payload(payload)
        with self._lock:
            self._stats["parse_ms"] += result.parse_ms
            self._stats["unsupported"] += int(not result.supported)
        return result

    def _event_locked(self, *, timing=False):
        pool = self._timing_event_pool if timing else self._plain_event_pool
        return pool.pop() if pool else torch.cuda.Event(enable_timing=timing)

    def _return_events_locked(self, timing_events=(), plain_events=()):
        # Query every event before returning any from this completed request.
        timing = [event for event in timing_events if event is not None and event.query()]
        plain = [event for event in plain_events if event is not None and event.query()]
        self._timing_event_pool.extend(timing[:max(0, 256 - len(self._timing_event_pool))])
        self._plain_event_pool.extend(plain[:max(0, 256 - len(self._plain_event_pool))])

    def _rollback_upload_locked(self, uploaded, error):
        self._failure = error
        if uploaded.host_slot is not None and uploaded.host_slot.owner is uploaded:
            uploaded.host_slot.owner = None
        if uploaded.demand_slot is not None and uploaded.demand_slot.owner is uploaded:
            uploaded.demand_slot.owner = None
        if uploaded.prefetch:
            self._prefetch_live -= uploaded.gpu_bytes
        self._uploads.remove(uploaded)
        uploaded.released = True
        # An enqueue/record failure may leave DMA in flight. Keep its buffers
        # and events alive, without making any of them available to the pools.
        self._quarantined_uploads.append(uploaded)
        uploaded._submission_complete.set()

    def _reap_locked(self):
        self._check()
        try:
            for pending in tuple(self._pending):
                if (pending._event_waiters or pending.done_event is None
                        or not pending.done_event.query()):
                    continue
                pending.completed = True
                duration = pending.start_event.elapsed_time(pending.done_event)
                key = "decode_ms" if pending.kind == "decode" else "clear_ms"
                pending.stats[key] = duration
                self._stats[key] += duration
                pending.stats["h2d_ms"] = pending.h2d_start_event.elapsed_time(pending.h2d_done_event)
                self._stats["h2d_ms"] += pending.stats["h2d_ms"]
                pending.slot.release()
                pending.buffers = ()
                if pending.uploaded is not None:
                    uploaded = pending.uploaded
                    uploaded.reserved.difference_update(pending.indices)
                    uploaded.remaining.difference_update(pending.indices)
                    uploaded.active.discard(pending)
                self._return_events_locked(
                    (pending.start_event, pending.done_event,
                     pending.h2d_start_event, pending.h2d_done_event),
                    (pending.submit_ready,))
                pending.start_event = pending.done_event = None
                pending.h2d_start_event = pending.h2d_done_event = pending.submit_ready = None
                self._pending.remove(pending)
            for uploaded in tuple(self._uploads):
                if not uploaded.upload_ready_to_reap or uploaded._event_waiters:
                    continue
                if not uploaded.upload_done:
                    if not uploaded.upload_event.query():
                        continue
                    uploaded.upload_done = True
                    if not uploaded._upload_accounted:
                        uploaded.stats["h2d_ms"] = uploaded.upload_start.elapsed_time(uploaded.upload_event)
                        self._stats["h2d_ms"] += uploaded.stats["h2d_ms"]
                        uploaded._upload_accounted = True
                if uploaded.host_slot is not None:
                    uploaded.host_slot.owner = None
                    uploaded.host_slot = None
                if (uploaded.dropped or not uploaded.remaining) and not uploaded.active:
                    if uploaded.demand_slot is not None:
                        uploaded.demand_slot.owner = None
                    if uploaded.prefetch:
                        self._prefetch_live -= uploaded.gpu_bytes
                        cap = min(64 * MIB, self.prefetch_bytes // 2)
                        if self._prefetch_pool_bytes + uploaded.gpu_bytes <= cap:
                            self._prefetch_bucket_pool.setdefault(uploaded.gpu_bytes, []).append(uploaded.gpu)
                            self._prefetch_pool_bytes += uploaded.gpu_bytes
                    self._return_events_locked((uploaded.upload_start, uploaded.upload_event))
                    uploaded.upload_start = uploaded.upload_event = None
                    uploaded.released = True
                    uploaded.gpu = None
                    self._uploads.remove(uploaded)
        except BaseException as error:
            self._failure = error
            raise

    def can_stage_prefetch(self, min_bytes: int = CONTROL_BYTES + 16) -> bool:
        """Query capacity after polling completed events, without waiting on CUDA."""
        with self._lock:
            self._reap_locked()
            return (any(slot.owner is None for slot in self._hosts)
                    and self._prefetch_live + min_bytes <= self.prefetch_bytes)

    def stage(self, prepareds, *, prefetch=False, ready_events=None):
        prepareds = tuple(prepareds)
        if not 1 <= len(prepareds) <= self.max_batch_size:
            raise ValueError("invalid batch size")
        for prepared in prepareds:
            if not isinstance(prepared, PreparedPayload):
                raise TypeError("stage requires PreparedPayload objects")
            if not prepared.supported:
                raise UnsupportedPayload(prepared.unsupported_reason)
        control_bytes = upload_control_bytes(len(prepareds))
        positions, used = [], control_bytes
        for prepared in prepareds:
            used = (used + 15) // 16 * 16
            positions.append(used)
            used += len(prepared.payload.payload)
        if used > self.workspace_bytes:
            raise UnsupportedPayload("batch exceeds bounded upload arena")
        with self._lock, torch.cuda.device(self.device):
            self._check()
            self._reap_locked()
            host = next((s for s in self._hosts if s.owner is None), None)
            if host is None:
                raise DecoderBusy("all pinned upload stages are in flight")
            demand = None
            gpu_bytes = used
            if prefetch:
                if self._prefetch_live + used > self.prefetch_bytes:
                    raise DecoderBusy("compressed GPU prefetch live-byte budget is full")
                if self.prefetch_bytes >= PREFETCH_BUCKET_BYTES:
                    gpu_bytes = min(self.prefetch_bytes,
                                    (used + PREFETCH_BUCKET_BYTES - 1) // PREFETCH_BUCKET_BYTES
                                    * PREFETCH_BUCKET_BYTES)
                    if self._prefetch_live + gpu_bytes > self.prefetch_bytes:
                        gpu_bytes = used
                gpu = None
            else:
                demand = next((s for s in self._demands if s.owner is None), None)
                if demand is None:
                    raise DecoderBusy("all demand GPU arenas are leased")
                gpu = demand.buffer
            upload = UploadedBatch(self, prepareds, gpu, used, host, demand, prefetch)
            upload.gpu_bytes = gpu_bytes
            host.owner = upload
            if demand is not None:
                demand.owner = upload
            if prefetch:
                self._prefetch_live += gpu_bytes
                self._prefetch_peak = max(self._prefetch_peak, self._prefetch_live)
            self._uploads.add(upload)
        try:
            # This host slot remains exclusively owned until upload completion.
            if diag.active is not None:
                diag.active.sample_pages("state_stage", host.buffer)
            packing = diag.start()
            started = time.perf_counter()
            arena = host.buffer.numpy()
            arena[:control_bytes] = 0
            table = arena[:control_bytes].view("<u4").reshape(-1, 8)
            tile_prefix = 0
            for i, (prepared, position) in enumerate(zip(prepareds, positions)):
                table[i, :5] = position, position + prepared.data_start, prepared.tile_count, tile_prefix, prepared.row_count
                table[i, 5] = position + prepared.descriptor_start
                table[i, 7] = prepared.codebook_kind
                if prepared.lut_offset:
                    table[i, 6:8] = position + prepared.lut_offset, 1
                raw = np.frombuffer(prepared.payload.payload, dtype=np.uint8)
                arena[position:position + raw.size] = raw
                tile_prefix += prepared.tile_count
            upload.stats["pack_ms"] = (time.perf_counter() - started) * 1000
            diag.end("restore.pack", packing, size=used, items=len(prepareds))
            with diag.lock(self._lock, "restore.upload_lock"), torch.cuda.device(self.device):
                self._check()
                with torch.cuda.stream(self.copy_stream):
                    if prefetch:
                        pool = self._prefetch_bucket_pool.get(gpu_bytes)
                        if pool:
                            gpu = pool.pop()
                            self._prefetch_pool_bytes -= gpu_bytes
                            if not pool:
                                del self._prefetch_bucket_pool[gpu_bytes]
                        else:
                            # Allocate on the stream that first uses this tensor.
                            allocation = diag.start()
                            gpu = torch.empty(gpu_bytes, dtype=torch.uint8, device=self.device)
                            diag.end("restore.alloc_gpu", allocation, size=gpu_bytes, span=True)
                        upload.gpu = gpu
                    for event in ready_events or ():
                        if event is not None:
                            self.copy_stream.wait_event(event)
                    upload.upload_start = self._event_locked(timing=True)
                    upload.upload_event = self._event_locked(timing=True)
                    event_start = diag.start()
                    upload.upload_start.record(self.copy_stream)
                    copying = diag.start()
                    gpu[:used].copy_(host.buffer[:used], non_blocking=True)
                    registering = diag.start()
                    gpu.record_stream(self.copy_stream)
                    recording = diag.start()
                    upload.upload_event.record(self.copy_stream)
                    upload.upload_ready_to_reap = True
                    if event_start:
                        stop = diag.start()
                        d = diag.active
                        d.add("restore.event_start", event_start, copying)
                        d.add("restore.prefetch_upload" if prefetch else "restore.demand_upload",
                              copying, registering, items=len(prepareds), size=used, span=True)
                        d.add("restore.copy_record_stream", registering, recording)
                        d.add("restore.event_end", recording, stop)
                self._stats["pack_ms"] += upload.stats["pack_ms"]
                self._stats["h2d_bytes"] += used
                self._stats["staged_batches"] += 1
                upload._submission_complete.set()
                return upload
        except BaseException as error:
            with self._lock:
                self._rollback_upload_locked(upload, error)
            raise

    def bind_components(self, component_buffers, block_size, *, owner_id=0,
                        storage_version=0) -> ResidentStateDescriptor:
        descriptor = build_resident_state_descriptor(
            component_buffers, block_size, verify_non_overlap=True,
            owner_id=owner_id, storage_version=storage_version)
        if descriptor.device != self.device:
            raise ValueError("resident descriptor belongs to another device")
        return descriptor

    @staticmethod
    def _validate_target_slots(slots, capacity_slots):
        slots = tuple(map(int, slots))
        if len(set(slots)) != len(slots) or any(s < 0 or s >= capacity_slots for s in slots):
            raise ValueError("invalid or duplicate target slot")
        return slots

    def _component_layout(self, component_buffers, block_size):
        buffers = tuple(component_buffers)
        block_size = int(block_size)
        if len(buffers) != 12 or not 0 < block_size < 2**31:
            raise ValueError("twelve component buffers and a positive block_size are required")
        rows = int(buffers[0].shape[0]) if buffers[0].ndim == 2 else 0
        for i, buffer in enumerate(buffers):
            if (buffer.device != self.device or buffer.dtype != torch.float32
                    or buffer.ndim != 2 or tuple(buffer.shape) != (rows, _WIDTHS[i % 6])
                    or not buffer.is_contiguous() or rows % block_size):
                raise ValueError("invalid resident FP32 component buffer")
        spans = sorted((buffer.data_ptr(), buffer.data_ptr() + buffer.numel() * buffer.element_size())
                       for buffer in buffers)
        if any(left[1] > right[0] for left, right in zip(spans, spans[1:])):
            raise ValueError("component buffers must not overlap")
        return buffers, block_size, rows // block_size

    def _components(self, component_buffers, slots, block_size):
        if isinstance(component_buffers, ResidentStateDescriptor):
            descriptor = component_buffers
            block_size = int(block_size)
            if (descriptor.device != self.device
                    or descriptor.non_overlapping_verified is not True
                    or descriptor.block_size != block_size):
                raise ValueError("invalid resident descriptor device, verification, or block_size")
            buffers, capacity_slots = descriptor.buffers, descriptor.capacity_slots
        else:
            buffers, block_size, capacity_slots = self._component_layout(component_buffers, block_size)
        slots = self._validate_target_slots(slots, capacity_slots)
        return buffers, slots, block_size

    def _map_slot(self):
        slot = next((s for s in self._maps if s.owner is None), None)
        if slot is None:
            raise DecoderBusy("all restore metadata stages are in flight")
        return slot

    def _launch(self, slot, uploaded, indices, buffers, records, total, block_size, kind, ready_events):
        batch = diag.start()
        pending = PendingRestore(self, slot, uploaded, indices, buffers, kind)
        slot.owner = pending
        self._pending.add(pending)
        if uploaded is not None:
            uploaded.reserved.update(indices)
            uploaded.active.add(pending)
        try:
            host = slot.host.numpy()
            if len(records):
                host[:len(records)] = records
            waits = {id(event): event for event in ready_events or () if event is not None}
            if not waits:
                pending.submit_ready = self._event_locked()
                pending.submit_ready.record(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(self.decode_stream):
                if pending.submit_ready is not None:
                    self.decode_stream.wait_event(pending.submit_ready)
                for event in waits.values():
                    self.decode_stream.wait_event(event)
                if uploaded is not None:
                    self.decode_stream.wait_event(uploaded.upload_event)
                    uploaded.gpu.record_stream(self.decode_stream)
                pending.h2d_start_event = self._event_locked(timing=True)
                pending.h2d_done_event = self._event_locked(timing=True)
                setup = diag.start()
                pending.h2d_start_event.record(self.decode_stream)
                copying = diag.start()
                slot.gpu[:len(records)].copy_(slot.host[:len(records)], non_blocking=True)
                copied = diag.start()
                pending.h2d_done_event.record(self.decode_stream)
                metadata_done = diag.start()
                pending.stats["h2d_bytes"] = len(records) * 16
                self._stats["h2d_bytes"] += pending.stats["h2d_bytes"]
                slot.gpu.record_stream(self.decode_stream)
                for buffer in buffers:
                    buffer.record_stream(self.decode_stream)
                pending.start_event = self._event_locked(timing=True)
                pending.done_event = self._event_locked(timing=True)
                pending.start_event.record(self.decode_stream)
                dispatch = diag.start()
                if total:
                    if kind == "decode":
                        for book in self._books:
                            book.record_stream(self.decode_stream)
                        self._fixed_books.record_stream(self.decode_stream)
                        # A mixed historical/current batch uses the widest
                        # validated tile; each descriptor masks its own count.
                        qtile = max(uploaded.prepareds[i].qtile_size for i in indices)
                        launch = diag.start()
                        _decode_kernel[(total,)](uploaded.gpu, slot.gpu, *self._books,
                                                self._fixed_books, *buffers, block_size, len(records),
                                                qtile,
                                                num_warps=4, enable_fp_fusion=False)
                    else:
                        launch = diag.start()
                        _clear_kernel[(total,)](slot.gpu, *buffers, block_size, len(records), num_warps=4)
                launched = diag.start()
                pending.done_event.record(self.decode_stream)
            if batch:
                stop = diag.start()
                d = diag.active
                d.add("restore." + kind + "_batch", batch, stop, items=len(records), span=True)
                d.add("restore.stream_setup", batch, setup)
                d.add("restore.event_start", setup, copying)
                d.add("restore." + kind + "_metadata", copying, copied, size=len(records) * 16, span=True)
                d.add("restore.event_end", copied, metadata_done)
                d.add("restore.mapping_streams", metadata_done, dispatch)
                if total:
                    d.add("restore.launch_setup", dispatch, launch)
                    d.add("restore." + kind + "_launch", launch, launched)
                d.add("restore.event_end", launched, stop)
            self._stats["restore_batches" if kind == "decode" else "clear_batches"] += 1
            return pending
        except BaseException as error:
            self._failure = error
            raise

    def restore(self, uploaded, slots, component_buffers, block_size, *, indices=None, ready_events=None):
        if not isinstance(uploaded, UploadedBatch) or uploaded.decoder is not self:
            raise ValueError("uploaded batch belongs to another decoder")
        buffers, slots, block_size = self._components(component_buffers, slots, block_size)
        with self._lock, torch.cuda.device(self.device):
            self._check()
            self._reap_locked()
            selected = tuple(range(len(uploaded.prepareds))) if indices is None else tuple(map(int, indices))
            if (uploaded.released or uploaded.dropped or not 1 <= len(selected) <= self.max_batch_size
                    or len(selected) != len(slots) or len(set(selected)) != len(selected)
                    or any(i not in uploaded.remaining or i in uploaded.reserved for i in selected)):
                raise ValueError("invalid, consumed, or concurrently reserved upload indices")
            records, total = [], 0
            for i, target in zip(selected, slots):
                prepared = uploaded.prepareds[i]
                if prepared.row_count > block_size:
                    raise ValueError("payload rows exceed target block_size")
                records.append((i, target, total, prepared.tile_count))
                total += prepared.tile_count
            return self._launch(self._map_slot(), uploaded, selected, buffers, records,
                                total, block_size, "decode", ready_events)

    def clear(self, slots, row_counts, component_buffers, block_size, *, ready_events=None):
        buffers, slots, block_size = self._components(component_buffers, slots, block_size)
        rows = tuple(map(int, row_counts))
        if (not 1 <= len(slots) <= self.workspace_bytes // 16 or len(rows) != len(slots)
                or any(r < 0 or r > block_size for r in rows)):
            raise ValueError("invalid clear slot/row range")
        records, total = [], 0
        for target, count in zip(slots, rows):
            tiles = 2 * sum((int(block_size - count) * w + 511) // 512 for w in _WIDTHS)
            if tiles >= 2**31 or total + tiles >= 2**31:
                raise ValueError("clear range exceeds launch metadata capacity")
            records.append((target, count, total, tiles))
            total += tiles
        with self._lock, torch.cuda.device(self.device):
            self._check()
            self._reap_locked()
            host = next((s for s in self._hosts if s.owner is None), None)
            demand = next((s for s in self._demands if s.owner is None), None)
            if host is None or demand is None:
                raise DecoderBusy("clear metadata requires a free bounded upload arena")
            return self._launch(_ClearStage(host, demand), None, (), buffers, records,
                                total, block_size, "clear", ready_events)

    def collect(self):
        with self._lock, torch.cuda.device(self.device):
            self._check()
            self._reap_locked()

    def stats_snapshot(self):
        with self._lock, torch.cuda.device(self.device):
            self._check()
            self._reap_locked()
            result = dict(self._stats)
            result.update(prepare_ms=result["parse_ms"], prefetch_live_bytes=self._prefetch_live,
                          prefetch_peak_bytes=self._prefetch_peak,
                          host_pool_live=sum(s.owner is not None for s in self._hosts),
                          demand_pool_live=sum(s.owner is not None for s in self._demands),
                          pending_restores=len(self._pending))
            return result

    def drain(self):
        """Wait for this engine's work; preserve unconsumed ready prefetches."""
        while True:
            with self._lock:
                self._check()
                pending = tuple(self._pending)
                uploads = tuple(self._uploads)
            for upload in uploads:
                upload.wait_ready()
            for work in pending:
                work.finish()
            with self._lock, torch.cuda.device(self.device):
                self._reap_locked()
                if not self._pending and all(u.upload_done for u in self._uploads):
                    self._prefetch_bucket_pool.clear()
                    self._prefetch_pool_bytes = 0
                    return


__all__ = ["PreparedPayload", "UploadedBatch", "PendingRestore", "BatchStateDecoder",
           "DecoderBusy", "UnsupportedPayload", "prepare_payload"]
