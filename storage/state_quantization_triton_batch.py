"""Bounded GPU packing of fixed-codebook v3 Adam-state payloads.

Only the persistence boundary uses this representation. Resident Adam state
stays FP32. A batch takes one quantization and two scan/pack dispatches; no
host decision selects sparse codes or fallback tensors.
"""
from __future__ import annotations

import threading
from dataclasses import dataclass
from contextlib import nullcontext

import torch
from utils import scaling_diag as diag

from .state_quantization import StatePayload, _WIDTHS
from .state_fixed_codebook import get_fixed_profile, get_device_codebook, get_device_thresholds
from .state_fixed_quantization import CODEC_FIXED
from .state_triton import triton, tl
from .state_staging_pool import MAX_SNAPSHOT_BLOCKS, TrustedStagingBatch

MAX_ROWS = 4096
QTILE = 512
SUPPORTED_QTILES = (512, 2048)
MAX_TILES = 944
TILE_BYTES = QTILE
FIXED_PREFIX_SIZE = 80
MAX_PAYLOAD = FIXED_PREFIX_SIZE + 32 * MAX_TILES + MAX_ROWS * 118


def supports_batch(device, row_count, qtile_size=QTILE):
    return (torch.device(device).type == "cuda" and triton is not None
            and 0 < int(row_count) <= MAX_ROWS and int(qtile_size) in SUPPORTED_QTILES)


if triton is not None:
    @triton.jit
    def _snapshot_batch_kernel(P0, P1, P2, P3, P4, P5, P6, P7, P8, P9, P10, P11,
                               O0, O1, O2, O3, O4, O5, O6, O7,
                               O8, O9, O10, O11, O12, O13, O14, O15, CONTROL,
                               BLOCK_SIZE: tl.constexpr, BLOCK: tl.constexpr):
        b = tl.program_id(1)
        p_start = tl.program_id(0) * BLOCK
        p = p_start + tl.arange(0, BLOCK)
        slot = tl.load(CONTROL + b * 2).to(tl.int64)
        rows = tl.load(CONTROL + b * 2 + 1)
        out = O0
        if b == 1: out = O1
        elif b == 2: out = O2
        elif b == 3: out = O3
        elif b == 4: out = O4
        elif b == 5: out = O5
        elif b == 6: out = O6
        elif b == 7: out = O7
        elif b == 8: out = O8
        elif b == 9: out = O9
        elif b == 10: out = O10
        elif b == 11: out = O11
        elif b == 12: out = O12
        elif b == 13: out = O13
        elif b == 14: out = O14
        elif b == 15: out = O15
        base = 0
        for g in tl.static_range(12):
            width = 3
            if g % 6 == 1: width = 1
            elif g % 6 == 3: width = 4
            elif g % 6 == 5: width = 45
            source = P0
            if g == 1: source = P1
            elif g == 2: source = P2
            elif g == 3: source = P3
            elif g == 4: source = P4
            elif g == 5: source = P5
            elif g == 6: source = P6
            elif g == 7: source = P7
            elif g == 8: source = P8
            elif g == 9: source = P9
            elif g == 10: source = P10
            elif g == 11: source = P11
            group_end = base + rows * width
            if (p_start < group_end) & (p_start + BLOCK > base):
                local = p - base
                valid = (local >= 0) & (local < rows * width)
                # Copy bits, including signed zero and NaN payloads, without FP ops.
                bits = tl.load(source.to(tl.pointer_type(tl.uint32))
                               + slot * BLOCK_SIZE * width + local, valid, other=0)
                tl.store(out.to(tl.pointer_type(tl.uint32)) + p, bits, valid)
            base = group_end

    @triton.jit
    def _snapshot_kernel(P0, P1, P2, P3, P4, P5, P6, P7, P8, P9, P10, P11,
                         OUT, ROWS,
                         S0, C0, S1, C1, S2, C2, S3, C3, S4, C4, S5, C5,
                         S6, C6, S7, C7, S8, C8, S9, C9, S10, C10, S11, C11,
                         BLOCK: tl.constexpr):
        tile = tl.program_id(0)
        lane = tl.arange(0, BLOCK)
        base = 0
        tile_base = 0
        for g in tl.static_range(12):
            width = 3
            if g % 6 == 1:
                width = 1
            elif g % 6 == 3:
                width = 4
            elif g % 6 == 5:
                width = 45
            if g == 0:
                source = P0
                sr = S0
                sc = C0
            elif g == 1:
                source = P1
                sr = S1
                sc = C1
            elif g == 2:
                source = P2
                sr = S2
                sc = C2
            elif g == 3:
                source = P3
                sr = S3
                sc = C3
            elif g == 4:
                source = P4
                sr = S4
                sc = C4
            elif g == 5:
                source = P5
                sr = S5
                sc = C5
            elif g == 6:
                source = P6
                sr = S6
                sc = C6
            elif g == 7:
                source = P7
                sr = S7
                sc = C7
            elif g == 8:
                source = P8
                sr = S8
                sc = C8
            elif g == 9:
                source = P9
                sr = S9
                sc = C9
            elif g == 10:
                source = P10
                sr = S10
                sc = C10
            else:
                source = P11
                sr = S11
                sc = C11
            tiles = (ROWS * width + BLOCK - 1) // BLOCK
            if (tile >= tile_base) & (tile < tile_base + tiles):
                p = (tile - tile_base) * BLOCK + lane
                x = tl.load(source + (p // width) * sr + (p % width) * sc,
                            mask=p < ROWS * width, other=0)
                tl.store(OUT + base + p, x, mask=p < ROWS * width)
            base += ROWS * width
            tile_base += tiles

    @triton.jit
    def _fixed_div_rn(x, scale):
        # Triton 3.0 lowers tl.math.div_rn to div.rn.ftz.f32 on H800. The
        # original Torch rule preserves subnormal numerators and divisors.
        # Spell out the non-FTZ instruction; legacy v1 arithmetic is untouched.
        return tl.inline_asm_elementwise(
            "div.rn.f32 $0, $1, $2;", constraints="=f,f,f", args=[x, scale],
            dtype=tl.float32, is_pure=True, pack=1,
        )

    @triton.jit
    def _fixed_codes(x, scale, THRESH, QTILE_: tl.constexpr):
        # Exact FP32 transition thresholds preserve non-FTZ normalization and
        # the original absolute-distance rule's tie to the lower code.
        y = _fixed_div_rn(x, scale)
        t127 = tl.load(THRESH + 127)
        idx = tl.where(y > t127, 128, 0)
        t63 = tl.load(THRESH + 63)
        t191 = tl.load(THRESH + 191)
        idx = tl.where(y > tl.where(idx != 0, t191, t63), idx + 64, idx)
        for step in tl.static_range(5, -1, -1):
            bit = 1 << step
            probe = tl.load(THRESH + idx + (bit - 1))
            idx = tl.where(y > probe, idx + bit, idx)
        return idx

    @triton.jit
    def _quantize_fixed_batch_kernel(P0, P1, P2, P3, P4, P5, P6, P7,
                                          THRESH, SCRATCH, META, ROWS,
                                          BATCH: tl.constexpr,
                                          MAX_TILES_: tl.constexpr,
                                          QTILE_: tl.constexpr):
        tile, b, kind = tl.program_id(0), tl.program_id(1), tl.program_id(2)
        rows = tl.load(ROWS + b)
        group = tl.full((), 0, tl.int32)
        width = tl.full((), 0, tl.int32)
        tile_base = tl.full((), 0, tl.int32)
        value_base = tl.full((), 0, tl.int32)
        tile_cursor, value_cursor = tl.full((), 0, tl.int32), tl.full((), 0, tl.int32)
        for g in tl.static_range(6):
            w = 3
            if g == 1: w = 1
            elif g == 3: w = 4
            elif g == 5: w = 45
            nt = (rows * w + QTILE_ - 1) // QTILE_
            here = (tile >= tile_cursor) & (tile < tile_cursor + nt)
            group, width = tl.where(here, g, group), tl.where(here, w, width)
            tile_base, value_base = tl.where(here, tile_cursor, tile_base), tl.where(here, value_cursor, value_base)
            tile_cursor += nt
            value_cursor += rows * w
        if tile < tile_cursor:
            lane = tl.arange(0, QTILE_)
            logical = (tile - tile_base) * QTILE_
            count = tl.minimum(QTILE_, rows * width - logical)
            valid = lane < count
            source = P0
            if b == 1: source = P1
            elif b == 2: source = P2
            elif b == 3: source = P3
            elif b == 4: source = P4
            elif b == 5: source = P5
            elif b == 6: source = P6
            elif b == 7: source = P7
            x = tl.load(source + kind * rows * 59 + value_base + logical + lane,
                        valid, other=0.)
            bits = x.to(tl.uint32, bitcast=True)
            magnitude = bits & 0x7fffffff
            finite_elem = (magnitude & 0x7f800000) != 0x7f800000
            eligible = tl.sum((valid & ~finite_elem).to(tl.int32), 0) == 0
            if kind == 1:
                negative = valid & ((bits & 0x80000000) != 0) & (magnitude != 0)
                eligible = eligible & (tl.sum(negative.to(tl.int32), 0) == 0)
            # Integer magnitude order is the exact FP32 absmax order, including
            # subnormals. There is no subnormal exclusion or paired decision.
            max_bits = tl.max(tl.where(valid & finite_elem, magnitude, 0), 0)
            scale = max_bits.to(tl.float32, bitcast=True)
            safe_scale = tl.where(max_bits != 0, scale, 1.)
            code = _fixed_codes(tl.where(eligible, x, 0.), safe_scale,
                                     THRESH + (kind * 6 + group) * 256, QTILE_)
            nz = (magnitude != 0) & valid
            nnz = tl.sum(nz.to(tl.int32), 0)
            bitmap_bytes = (count + 7) // 8
            sparse = bitmap_bytes + nnz < count
            mode = tl.where(sparse, 2, 1)
            mode = tl.where(nnz == 0, 0, mode)
            # Invalid source data is an asynchronous error, never a precision
            # fallback. The existing tiny sidecar carries this negative mode.
            mode = tl.where(eligible, mode, -1)
            length = tl.where(mode <= 0, 0, tl.where(mode == 2, bitmap_bytes + nnz, count))
            tile_id = tile + kind * tile_cursor
            meta = META + (b * MAX_TILES_ + tile_id) * 8
            tl.store(meta, mode)
            tl.store(meta + 1, count)
            tl.store(meta + 2, nnz)
            stored_scale = tl.where(mode <= 0, 0., scale)
            tl.store(meta + 3, stored_scale.to(tl.int32, bitcast=True))
            tl.store(meta + 4, length)
            tl.store(meta + 6, logical)
            tl.store(meta + 7, group * 65536 + kind)
            out = SCRATCH + (b * MAX_TILES_ + tile_id) * QTILE_
            if mode == 1:
                tl.store(out + lane, code.to(tl.uint8), valid)
            elif mode == 2:
                packed = tl.sum(tl.reshape(nz.to(tl.int32), (QTILE_ // 8, 8)) << tl.arange(0, 8)[None, :], 1)
                bitmap_lane = tl.arange(0, QTILE_ // 8)
                tl.store(out + bitmap_lane, packed.to(tl.uint8), bitmap_lane < bitmap_bytes)
                prefix = tl.cumsum(nz.to(tl.int32), 0)
                tl.store(out + bitmap_bytes + prefix - 1, code.to(tl.uint8), nz)

    @triton.jit
    def _scan_tiles_kernel(META, SIDE, ROWS,
                           MAX_TILES_: tl.constexpr, SCAN: tl.constexpr,
                           PREFIX_BYTES: tl.constexpr, QTILE_: tl.constexpr):
        b = tl.program_id(0)
        rows = tl.load(ROWS + b)
        tiles = tl.full((), 0, tl.int32)
        for g in tl.static_range(6):
            width = 3
            if g == 1:
                width = 1
            elif g == 3:
                width = 4
            elif g == 5:
                width = 45
            tiles += 2 * ((rows * width + QTILE_ - 1) // QTILE_)
        lane = tl.arange(0, SCAN)
        meta = META + (b * MAX_TILES_ + lane) * 8
        lengths = tl.load(meta + 4, lane < tiles, other=0)
        offsets = tl.cumsum(lengths, 0) - lengths
        tl.store(meta + 5, offsets, lane < tiles)
        modes = tl.load(meta, lane < tiles, other=-1)
        total = tl.sum(lengths, 0)
        tl.store(SIDE + b * 8 + 1, PREFIX_BYTES + tiles * 32 + total)
        tl.store(SIDE + b * 8 + 2, tl.sum((modes == 0).to(tl.int32), 0))
        tl.store(SIDE + b * 8 + 3, tl.sum((modes == 2).to(tl.int32), 0))
        tl.store(SIDE + b * 8 + 4, 0)
        tl.store(SIDE + b * 8 + 5, 0)
        invalid = tl.sum(((lane < tiles) & (modes < 0)).to(tl.int32), 0) != 0
        tl.store(SIDE + b * 8 + 6, tl.where(invalid, -tiles, tiles))
        tl.store(SIDE + b * 8 + 7, rows)

    @triton.jit
    def _pack_kernel(SCRATCH, META, SIDE, OUT, DIGEST,
                     MAX_TILES_: tl.constexpr,
                     PREFIX_BYTES: tl.constexpr, BATCH: tl.constexpr,
                     MAX_BATCH: tl.constexpr, QTILE_: tl.constexpr):
        tile = tl.program_id(0)
        b = tl.program_id(1)
        # Read only lengths produced by the preceding tile-scan dispatch.
        # Every CTA computes its own block start; none reads a value another
        # pack CTA writes, so there is no cross-CTA barrier or spin protocol.
        blocks = tl.arange(0, 8)
        lengths = tl.load(SIDE + blocks * 8 + 1, blocks < BATCH, other=0)
        start = tl.sum(tl.where(blocks < b, lengths, 0), 0)
        payload_size = tl.load(SIDE + b * 8 + 1)
        tiles = tl.load(SIDE + b * 8 + 6)
        rows = tl.load(SIDE + b * 8 + 7)
        header_size = PREFIX_BYTES + tiles * 32
        if tile == 0:
            tl.store(SIDE + b * 8, start)
            if b == 0:
                tl.store(SIDE + MAX_BATCH * 8, tl.sum(lengths, 0))
            digest_lane = tl.arange(0, 32)
            tl.store(OUT + start + 48 + digest_lane, tl.load(DIGEST + digest_lane))
            lane = tl.arange(0, 64)
            word = lane // 4
            # <8sHHIHHIIIIHHII, emitted bytewise for unaligned batch starts.
            value = tl.full((64,), 0, tl.uint32)
            value = tl.where(word == 0, 0x45444954, value)
            value = tl.where(word == 1, 0x33545351, value)
            value = tl.where(word == 2, 3, value)
            value = tl.where(word == 3, rows, value)
            value = tl.where(word == 4, 118 | (QTILE_ << 16), value)
            value = tl.where(word == 5, tiles, value)
            value = tl.where(word == 6, rows * 118 * 4, value)
            value = tl.where(word == 7, header_size, value)
            value = tl.where(word == 8, payload_size - header_size, value)
            value = tl.where(word == 9, (5 | (6 << 16)), value)
            tl.store(OUT + start + lane, (value >> ((lane % 4) * 8)).to(tl.uint8), lane < 48)
        if tile < tiles:
            meta = META + (b * MAX_TILES_ + tile) * 8
            mode = tl.load(meta)
            count = tl.load(meta + 1)
            nnz = tl.load(meta + 2)
            scale = tl.load(meta + 3)
            length = tl.load(meta + 4)
            offset = tl.load(meta + 5)
            logical = tl.load(meta + 6)
            kind_group = tl.load(meta + 7)
            lane = tl.arange(0, 32)
            word = lane // 4
            value = tl.full((32,), 0, tl.uint32)
            value = tl.where(word == 0, kind_group | (mode << 8), value)
            value = tl.where(word == 1, logical, value)
            value = tl.where(word == 2, count, value)
            value = tl.where(word == 3, nnz, value)
            value = tl.where(word == 4, offset, value)
            value = tl.where(word == 5, length, value)
            value = tl.where(word == 6, scale, value)
            tl.store(OUT + start + PREFIX_BYTES + tile * 32 + lane,
                     (value >> ((lane % 4) * 8)).to(tl.uint8))
            byte = tl.arange(0, QTILE_)
            data = tl.load(SCRATCH + (b * MAX_TILES_ + tile) * QTILE_ + byte,
                           byte < length, other=0)
            tl.store(OUT + start + header_size + offset + byte, data, byte < length)


@dataclass(frozen=True)
class ResidentStateDescriptor:
    buffers: tuple
    block_size: int
    total_rows: int
    capacity_slots: int
    device: torch.device
    storage_ptrs: frozenset
    non_overlapping_verified: bool = False
    owner_id: int = 0
    storage_version: int = 0


def build_resident_state_descriptor(component_buffers, block_size: int, *,
                                    verify_non_overlap: bool = False, owner_id: int = 0,
                                    storage_version: int = 0) -> ResidentStateDescriptor:
    """Validate resident layout once when binding storage, outside the hot path."""
    buffers, block_size = tuple(component_buffers), int(block_size)
    if len(buffers) != 12 or not 0 < block_size < 2**31:
        raise ValueError("resident state requires twelve buffers and a valid block size")
    first = buffers[0]
    if first.ndim != 2 or first.device.type != "cuda":
        raise ValueError("resident state requires 2D CUDA buffers")
    device, total_rows = first.device, first.shape[0]
    for buffer, width in zip(buffers, _WIDTHS * 2):
        if (buffer.device != device or buffer.dtype != torch.float32 or buffer.ndim != 2
                or not buffer.is_contiguous() or tuple(buffer.shape) != (total_rows, width)):
            raise ValueError("resident state requires full contiguous FP32 component buffers")
    if total_rows % block_size:
        raise ValueError("resident rows must be divisible by block size")
    if verify_non_overlap:
        ranges = sorted((b.data_ptr(), b.data_ptr() + b.numel() * b.element_size())
                        for b in buffers if b.numel())
        if any(b[0] < a[1] for a, b in zip(ranges, ranges[1:])):
            raise ValueError("resident component buffers overlap")
    return ResidentStateDescriptor(buffers, block_size, total_rows, total_rows // block_size,
        device, frozenset(b.untyped_storage().data_ptr() for b in buffers),
        bool(verify_non_overlap), int(owner_id), int(storage_version))


@dataclass
class SnapshotControl:
    host: torch.Tensor
    gpu: torch.Tensor


@dataclass
class SnapshotBatchResult:
    outputs: tuple
    ready: object
    control: SnapshotControl


def make_snapshot_control(device):
    device = torch.device(device)
    with torch.cuda.device(device) if device.type == "cuda" else nullcontext():
        host = torch.empty((MAX_SNAPSHOT_BLOCKS, 2), dtype=torch.int32, pin_memory=device.type == "cuda")
        gpu = torch.empty((MAX_SNAPSHOT_BLOCKS, 2), dtype=torch.int32, device=device)
    return SnapshotControl(host, gpu)


def snapshot_group_major_batch(component_buffers, slots, row_counts, block_size, *, outputs=None, control=None):
    """One current-stream dispatch from full resident buffers to independent outputs.

    Retain the returned result/control until the ready event completes. A
    supplied control must not be reused while an earlier snapshot still reads
    it. No CUDA resources are created during module import.
    """
    buffers, slots, rows = tuple(component_buffers), tuple(map(int, slots)), tuple(map(int, row_counts))
    block_size = int(block_size)
    if len(buffers) != 12 or not 1 <= len(slots) <= MAX_SNAPSHOT_BLOCKS or len(rows) != len(slots):
        raise ValueError("snapshot batch requires twelve buffers and 1..16 slots/row counts")
    if buffers[0].ndim != 2:
        raise ValueError("snapshot batch requires full 2D component buffers")
    device = buffers[0].device
    if block_size <= 0 or any(not supports_batch(device, r) or r > block_size for r in rows):
        raise ValueError("unsupported snapshot batch rows/device")
    total_rows = buffers[0].shape[0]
    for g, buffer in enumerate(buffers):
        if (buffer.device != device or buffer.dtype != torch.float32 or buffer.ndim != 2
                or not buffer.is_contiguous() or tuple(buffer.shape) != (total_rows, _WIDTHS[g % 6])):
            raise ValueError("snapshot batch requires full contiguous FP32 component buffers")
    if total_rows % block_size or any(s < 0 or s >= total_rows // block_size or s >= 2**31 for s in slots):
        raise ValueError("snapshot slot outside resident buffers")
    with torch.cuda.device(device):
        outputs = tuple(torch.empty(r * 118, dtype=torch.float32, device=device) for r in rows) if outputs is None else tuple(outputs)
        if len(outputs) != len(rows):
            raise ValueError("one output is required per snapshot")
        for out, r in zip(outputs, rows):
            if (out.device != device or out.dtype != torch.float32 or out.ndim != 1
                    or not out.is_contiguous() or out.numel() != r * 118):
                raise ValueError("invalid snapshot output")
        # Overlapping outputs would break independence on immediate slot reuse.
        ranges = sorted((o.data_ptr(), o.data_ptr() + o.numel() * 4) for o in outputs)
        if any(b[0] < a[1] for a, b in zip(ranges, ranges[1:])):
            raise ValueError("snapshot outputs overlap")
        for out in outputs:
            if any(out.untyped_storage().data_ptr() == src.untyped_storage().data_ptr() for src in buffers):
                raise ValueError("snapshot output aliases resident state")
        control = make_snapshot_control(device) if control is None else control
        if (control.host.shape != (MAX_SNAPSHOT_BLOCKS, 2) or control.host.dtype != torch.int32
                or control.host.device.type != "cpu" or not control.host.is_pinned()
                or control.gpu.shape != (MAX_SNAPSHOT_BLOCKS, 2) or control.gpu.dtype != torch.int32
                or control.gpu.device != device or not control.gpu.is_contiguous()):
            raise ValueError("invalid snapshot control workspace")
        return _launch_snapshot_batch_kernel(buffers, slots, rows, block_size, outputs, control)


def _snapshot_leased_batch(descriptor: ResidentStateDescriptor, batch: TrustedStagingBatch, slots):
    """Internal pool credential path; callers retain leases until encoding completes."""
    if not isinstance(descriptor, ResidentStateDescriptor) or not isinstance(batch, TrustedStagingBatch):
        raise ValueError("snapshot requires resident and staging credentials")
    slots = tuple(map(int, slots))
    if (descriptor.device != batch.device or len(slots) != len(batch.row_counts)
            or any(s < 0 or s >= descriptor.capacity_slots for s in slots)
            or any(r > descriptor.block_size for r in batch.row_counts)):
        raise ValueError("invalid trusted snapshot device, slots or rows")
    if not batch.storage_ptrs.isdisjoint(descriptor.storage_ptrs):
        raise ValueError("snapshot output aliases resident state")
    return _launch_snapshot_batch_kernel(descriptor.buffers, slots, batch.row_counts,
                                        descriptor.block_size, batch.outputs, batch.control)


def _launch_snapshot_batch_kernel(buffers, slots, rows, block_size, outputs, control):
    batch_start = diag.start()
    device = buffers[0].device
    with torch.cuda.device(device):
        host_np = control.host.numpy()
        host_np[:len(rows), 0] = slots
        host_np[:len(rows), 1] = rows
        stream = torch.cuda.current_stream(device)
        upload = diag.start()
        control.gpu[:len(rows)].copy_(control.host[:len(rows)], non_blocking=True)
        registration = diag.start()
        for buffer in buffers + outputs + (control.gpu,):
            buffer.record_stream(stream)
        launch = diag.start()
        pointers = outputs + (outputs[-1],) * (MAX_SNAPSHOT_BLOCKS - len(outputs))
        _snapshot_batch_kernel[(triton.cdiv(max(rows) * 118, 1024), len(rows))](
            *buffers, *pointers, control.gpu, block_size, 1024, num_warps=4)
        event = diag.start()
        ready = torch.cuda.Event()
        ready.record(stream)
    if batch_start:
        stop = diag.start()
        d = diag.active
        d.add("snapshot.batch", batch_start, stop, items=len(rows), size=sum(rows) * 472, span=True)
        d.add("snapshot.control", batch_start, upload)
        d.add("snapshot.upload", upload, registration, size=len(rows) * 2 * control.host.element_size(), span=True)
        d.add("snapshot.record_stream", registration, launch)
        d.add("snapshot.launch", launch, event)
        d.add("snapshot.event", event, stop)
    return SnapshotBatchResult(outputs, ready, control)


def snapshot_group_major(views, row_count):
    """Copy twelve original component views with one launch, without aliasing."""
    views = tuple(views)
    rows = int(row_count)
    if len(views) != 12 or not views:
        raise ValueError("snapshot requires twelve component views")
    device = views[0].device
    if not supports_batch(device, rows):
        raise ValueError("group-major snapshot requires CUDA, Triton, and 1..4096 rows")
    for g, view in enumerate(views):
        if (view.device != device or view.dtype != torch.float32 or view.ndim != 2
                or tuple(view.shape) != (rows, _WIDTHS[g % 6])):
            raise ValueError("invalid FP32 component view shape/device")
    with torch.cuda.device(device):
        out = torch.empty(rows * 118, dtype=torch.float32, device=device)
        stream = torch.cuda.current_stream(device)
        for view in views:
            view.record_stream(stream)
        _snapshot_kernel[(2 * sum(triton.cdiv(rows * w, 512) for w in _WIDTHS),)](
            *views, out, rows, *(stride for v in views for stride in v.stride()), 512)
    return out


class _Workspace:
    def __init__(self, device, batch, max_tiles=MAX_TILES, qtile_size=QTILE,
                 max_payload=MAX_PAYLOAD):
        self.scratch = torch.empty((batch, max_tiles, qtile_size), dtype=torch.uint8, device=device)
        self.meta = torch.empty((batch, max_tiles, 8), dtype=torch.int32, device=device)
        self.side = torch.empty((batch + 1, 8), dtype=torch.int32, device=device)
        self.output = torch.empty(batch * max_payload, dtype=torch.uint8, device=device)
        self.side_host = torch.empty_like(self.side, device="cpu", pin_memory=True)
        self.rows = torch.empty(batch, dtype=torch.int32, device=device)
        self.rows_host = torch.empty(batch, dtype=torch.int32, pin_memory=True)
        self.output_host = torch.empty(batch * max_payload, dtype=torch.uint8, pin_memory=True)
        self.length_ready = torch.cuda.Event()
        self.payload_ready = torch.cuda.Event()
        self.busy = False
        self.quarantined = False


class PendingBatch:
    """Own a slot until independent bytes have been materialized by finish()."""
    def __init__(self, encoder, slot, stagings, rows, length_ready):
        self.encoder, self.slot = encoder, slot
        self.stagings, self.rows = tuple(stagings), tuple(rows)
        self.length_ready = length_ready
        self.payload_ready = None
        self.result = None
        self.payload_d2h_bytes = 0
        self.sidecar_d2h_bytes = (encoder.max_batch_size + 1) * 8 * 4
        self.dispatch_count = 3

    def _copy_payload(self):
        if self.payload_ready is not None:
            return
        slot, encoder = self.slot, self.encoder
        if bool((slot.side_host[:len(self.rows), 6] < 0).any()):
            raise ValueError("pure INT8 state requires finite values and non-negative V")
        self.payload_d2h_bytes = int(slot.side_host[encoder.max_batch_size, 0])
        if not 0 <= self.payload_d2h_bytes <= slot.output.numel():
            raise RuntimeError("GPU payload length exceeds bounded workspace")
        with torch.cuda.device(encoder.device), torch.cuda.stream(encoder.copy_stream):
            # The length event follows pack on the encode stream.
            encoder.copy_stream.wait_event(self.length_ready)
            slot.output_host[:self.payload_d2h_bytes].copy_(
                slot.output[:self.payload_d2h_bytes], non_blocking=True)
            slot.output.record_stream(encoder.copy_stream)
            self.payload_ready = slot.payload_ready
            self.payload_ready.record(encoder.copy_stream)

    def _poll(self):
        if self.result is not None:
            return True
        if self.payload_ready is None:
            if not self.length_ready.query():
                return False
            self._copy_payload()
        return self.payload_ready.query()

    def poll(self):
        try:
            return self._poll()
        except BaseException as error:
            self.encoder._failure = error
            self.slot.quarantined = True
            raise

    def _finish(self):
        if self.result is not None:
            return self.result
        if self.payload_ready is None:
            self.length_ready.synchronize()
            self._copy_payload()
        self.payload_ready.synchronize()
        side = self.slot.side_host.numpy()
        raw = self.slot.output_host.numpy()
        result = []
        profile = self.encoder.profile
        for i, rows in enumerate(self.rows):
            start, size, zero, sparse, half, full = map(int, side[i, :6])
            result.append(StatePayload(
                CODEC_FIXED,
                rows, rows * 118 * 4, raw[start:start + size].tobytes(),
                qtile_size=self.encoder.qtile_size, codebook_id=profile.codebook_id, zero_tiles=zero,
                sparse_tiles=sparse, fp16_fallback_tiles=half, fp32_fallback_tiles=full))
        self.result = result
        self.stagings = ()
        with self.encoder._lock:
            if not self.slot.quarantined:
                self.slot.busy = False
        return result

    def finish(self):
        try:
            return self._finish()
        except BaseException as error:
            # A failed event/transfer cannot be reused safely. Retain the slot
            # and fail later submits explicitly, instead of silently filling
            # the pool. record_stream protects allocations on object cleanup.
            self.encoder._failure = error
            self.slot.quarantined = True
            raise

    wait = finish


class BatchStateEncoder:
    """Two reusable GPU/host slots and independent encode/copy streams.

    submit never waits for a device event on the CPU. poll progresses the
    two-stage transfer; finish waits only for this pending batch's events.
    """
    def __init__(self, device, max_batch_size=8, max_inflight=2, *, qtile_size=QTILE):
        profile = get_fixed_profile()
        self.device = torch.device(device)
        if self.device.type == "cuda" and self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        self.qtile_size = int(qtile_size)
        if not supports_batch(self.device, 1, self.qtile_size):
            raise ValueError("batch encoder requires CUDA, Triton, and tile size 512 or 2048")
        if not 1 <= int(max_batch_size) <= 8 or not 1 <= int(max_inflight) <= 2:
            raise ValueError("batch size must be 1..8 and inflight slots 1..2")
        self.max_batch_size = int(max_batch_size)
        self.profile = profile
        self.prefix_bytes = FIXED_PREFIX_SIZE
        self.max_tiles = 2 * sum((MAX_ROWS * w + self.qtile_size - 1) // self.qtile_size
                                 for w in _WIDTHS)
        self.max_payload = self.prefix_bytes + 32 * self.max_tiles + MAX_ROWS * 118
        self._lock = threading.Lock()
        self._failure = None
        with torch.cuda.device(self.device):
            self.encode_stream = torch.cuda.Stream(device=self.device)
            self.copy_stream = torch.cuda.Stream(device=self.device)
            self._slots = [_Workspace(self.device, self.max_batch_size, self.max_tiles,
                                      self.qtile_size, self.max_payload)
                           for _ in range(int(max_inflight))]
            self._profile_books, self._books_ready = get_device_codebook(self.device)
            self._profile_thresholds, self._thresholds_ready = get_device_thresholds(self.device)
            digest = bytearray(bytes.fromhex(profile.digest))
            self._digest = torch.frombuffer(digest, dtype=torch.uint8).to(self.device)
            self._init_ready = torch.cuda.Event()
            self._init_ready.record(torch.cuda.current_stream(self.device))
            for ready in (self._init_ready, self._books_ready, self._thresholds_ready):
                if ready is not None:
                    self.encode_stream.wait_event(ready)

    def submit(self, stagings, row_counts, ready_events=None):
        stagings, rows = tuple(stagings), tuple(map(int, row_counts))
        if not 1 <= len(rows) <= self.max_batch_size or len(stagings) != len(rows):
            raise ValueError("invalid batch size")
        for x, n in zip(stagings, rows):
            if (not supports_batch(self.device, n, self.qtile_size) or x.device != self.device
                    or x.dtype != torch.float32 or x.ndim != 1
                    or not x.is_contiguous() or x.numel() != n * 118):
                raise ValueError("batch inputs must be contiguous group-major FP32 snapshots")
        ready = tuple(ready_events) if ready_events is not None else (None,) * len(rows)
        if len(ready) != len(rows):
            raise ValueError("one ready event is required per snapshot")
        return self._submit_validated(stagings, rows, ready)

    def _submit_leased(self, stagings, row_counts, ready_events=None):
        """Internal path for validated pool snapshot views."""
        stagings, rows = tuple(stagings), tuple(map(int, row_counts))
        if not 1 <= len(rows) <= self.max_batch_size or len(stagings) != len(rows):
            raise ValueError("invalid batch size")
        if any(not supports_batch(self.device, n, self.qtile_size) for n in rows):
            raise ValueError("unsupported batch rows/device")
        ready = tuple(ready_events) if ready_events is not None else (None,) * len(rows)
        if len(ready) != len(rows):
            raise ValueError("one ready event is required per snapshot")
        return self._submit_validated(stagings, rows, ready)

    def _submit_validated(self, stagings, rows, ready):
        with self._lock:
            if self._failure is not None:
                raise RuntimeError("batch encoder is broken after an earlier asynchronous failure") from self._failure
            slot = next((s for s in self._slots if not s.busy and not s.quarantined), None)
            if slot is None:
                raise RuntimeError("all batch workspaces are in flight; finish the oldest batch")
            slot.busy = True
        try:
            submit_ready = None
            if any(event is None for event in ready):
                submit_ready = torch.cuda.Event()
                submit_ready.record(torch.cuda.current_stream(self.device))
            with torch.cuda.device(self.device), torch.cuda.stream(self.encode_stream):
                if submit_ready is not None:
                    self.encode_stream.wait_event(submit_ready)
                for i, n in enumerate(rows):
                    slot.rows_host[i] = n
                slot.rows.copy_(slot.rows_host, non_blocking=True)
                for buffer in (slot.scratch, slot.meta, slot.side, slot.output, slot.rows):
                    buffer.record_stream(self.encode_stream)
                seen_events = set()
                for x, event in zip(stagings, ready):
                    if event is not None and id(event) not in seen_events:
                        self.encode_stream.wait_event(event)
                        seen_events.add(id(event))
                    x.record_stream(self.encode_stream)
                half_tiles = max(sum(triton.cdiv(n * w, self.qtile_size) for w in _WIDTHS)
                                 for n in rows)
                pointers = stagings + (stagings[-1],) * (8 - len(stagings))
                _quantize_fixed_batch_kernel[(half_tiles, len(rows), 2)](
                    *pointers, self._profile_thresholds, slot.scratch, slot.meta,
                    slot.rows, len(rows), self.max_tiles, self.qtile_size,
                    num_warps=8, enable_fp_fusion=False)
                _scan_tiles_kernel[(len(rows),)](slot.meta, slot.side, slot.rows,
                                                self.max_tiles, triton.next_power_of_2(self.max_tiles),
                                                self.prefix_bytes, self.qtile_size,
                                                num_warps=4)
                pack_tiles = max(2 * half_tiles, triton.cdiv(self.prefix_bytes - 48, 256))
                self._digest.record_stream(self.encode_stream)
                _pack_kernel[(pack_tiles, len(rows))](slot.scratch, slot.meta, slot.side,
                    slot.output, self._digest, self.max_tiles,
                    self.prefix_bytes, len(rows), self.max_batch_size, self.qtile_size,
                    num_warps=4)
                # Keep tiny sidecar copies on the encode stream: queuing a
                # later batch's pack wait on the payload-copy stream would
                # make this batch's exact copy wait behind that later batch.
                slot.side_host.copy_(slot.side, non_blocking=True)
                lengths = slot.length_ready
                lengths.record(self.encode_stream)
            return PendingBatch(self, slot, stagings, rows, lengths)
        except BaseException as error:
            # Keep allocations alive until submitted work completes on error.
            self._failure = error
            slot.quarantined = True
            try:
                self.encode_stream.synchronize()
                self.copy_stream.synchronize()
            except BaseException:
                pass
            raise


_public_encoders = {}
_public_lock = threading.Lock()


def encode_flat_state(flat_state, *, qtile_size=QTILE):
    """Synchronous public API adapter; the worker uses submit directly."""
    device = flat_state.device
    qtile_size = int(qtile_size)
    rows = int(flat_state.shape[0])
    views = []
    for kind in (0, 1):
        column = kind * 59
        for width in _WIDTHS:
            views.append(flat_state[:, column:column + width])
            column += width
    # Public encode_state is synchronous. Serializing this small adapter keeps
    # its reusable pair of workspaces bounded across calling Python threads.
    with _public_lock:
        key = device, qtile_size
        encoder = _public_encoders.get(key)
        if encoder is None:
            encoder = BatchStateEncoder(device, max_batch_size=1, qtile_size=qtile_size)
            _public_encoders[key] = encoder
        snapshot = snapshot_group_major(views, rows)
        return encoder.submit([snapshot], [rows]).finish()[0]
