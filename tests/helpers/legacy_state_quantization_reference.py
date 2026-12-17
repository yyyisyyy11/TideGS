"""Test-only archived v1 encoders for historical payload fixtures.

Production callers must use storage.state_quantization.encode_state (off/int8).
This reference never invokes a production CUDA encoder.
"""

from __future__ import annotations

import os
import struct
import math
from dataclasses import dataclass
from typing import Iterable, Optional

import numpy as np
import torch


STATE_WIDTH = 118
DEFAULT_QTILE_SIZE = 512
CODEBOOK_ID = "dynamic_signed_positive_v1"
SIGNED_CODEBOOK_ID = "dynamic_signed_v1"
POSITIVE_CODEBOOK_ID = "dynamic_positive_v1"
SIGNED_CODEBOOK_TAG = 1
POSITIVE_CODEBOOK_TAG = 2

MAGIC = b"TIDEQST1"
PAYLOAD_VERSION = 1

# Header is deliberately fixed-width and little-endian.  The two codebook IDs
# are numeric tags; their textual names are stable module constants above.
HEADER = struct.Struct("<8sHHIHHIIIIHHII")
# kind, mode, flags, logical offset, element count, nonzero count,
# data offset, data size, scale, reserved
DESCRIPTOR = struct.Struct("<BBHIIIIIfI")

KIND_M = 0
KIND_V = 1

MODE_ZERO = 0
MODE_DENSE_INT8 = 1
MODE_SPARSE_INT8 = 2
MODE_FP16 = 3
MODE_FP32 = 4

CODEC_FP32 = "fp32_v1"
CODEC_FP16 = "fp16_v1"
CODEC_INT8 = "dynamic_int8_v1"
CODEC_CALIBRATED = "calibrated_int8_v1"

# Fallback thresholds are intentionally conservative for Adam's second moment.
MAX_M_NORMALIZED_ABS_ERROR = 0.125
MAX_V_RELATIVE_ERROR = 0.25

_MODE_NAMES = {
    MODE_ZERO: "zero",
    MODE_DENSE_INT8: "dense_int8",
    MODE_SPARSE_INT8: "sparse_int8",
    MODE_FP16: "fp16",
    MODE_FP32: "fp32",
}


from storage.state_quantization import StatePayload


def _create_dynamic_map(signed: bool) -> torch.Tensor:
    """Reproduce bitsandbytes' deterministic dynamic map construction."""

    total_bits = 8
    max_exponent_bits = 7
    non_sign_bits = total_bits - 1
    additional_items = 2 ** (non_sign_bits - max_exponent_bits) - 1
    data = []
    for exponent in range(max_exponent_bits):
        fraction_items = int(
            2 ** (exponent + non_sign_bits - max_exponent_bits) + 1
            if signed
            else 2 ** (exponent + non_sign_bits - max_exponent_bits + 1) + 1
        )
        boundaries = torch.linspace(0.1, 1.0, fraction_items, dtype=torch.float32)
        means = (boundaries[:-1] + boundaries[1:]) / 2.0
        magnitude = 10.0 ** (-(max_exponent_bits - 1) + exponent)
        data.extend((magnitude * means).tolist())
        if signed:
            data.extend((-magnitude * means).tolist())
    if additional_items > 0:
        boundaries = torch.linspace(
            0.1, 1.0, additional_items + 1, dtype=torch.float32
        )
        means = (boundaries[:-1] + boundaries[1:]) / 2.0
        magnitude = 10.0 ** (-(max_exponent_bits - 1) + exponent)
        data.extend((magnitude * means).tolist())
        if signed:
            data.extend((-magnitude * means).tolist())
    data.extend([0.0, 1.0])
    if len(data) != 2**total_bits:
        raise RuntimeError(f"dynamic map has {len(data)} entries, expected 256")
    return torch.tensor(sorted(data), dtype=torch.float32)


_SIGNED_CODEBOOK = _create_dynamic_map(True)
_POSITIVE_CODEBOOK = _create_dynamic_map(False)

# host-side clamp bounds, so device code never synchronizes on ``.item()``
_CODEBOOK_BOUNDS = {
    KIND_M: (float(_SIGNED_CODEBOOK[0]), float(_SIGNED_CODEBOOK[-1])),
    KIND_V: (float(_POSITIVE_CODEBOOK[0]), float(_POSITIVE_CODEBOOK[-1])),
}


def get_codebook(kind: int, device: Optional[torch.device] = None) -> torch.Tensor:
    if kind == KIND_M:
        codebook = _SIGNED_CODEBOOK
    elif kind == KIND_V:
        codebook = _POSITIVE_CODEBOOK
    else:
        raise ValueError(f"unknown state kind {kind}")
    return codebook if device is None else codebook.to(device=device)


def codebook_ids() -> tuple[str, str]:
    return SIGNED_CODEBOOK_ID, POSITIVE_CODEBOOK_ID


def _nearest_code(values: torch.Tensor, codebook: torch.Tensor) -> torch.Tensor:
    """Nearest sorted codebook entry without materialising a 256-way diff."""

    clipped = values.clamp(float(codebook[0].item()), float(codebook[-1].item()))
    right = torch.searchsorted(codebook, clipped, right=False).clamp(0, 255)
    left = (right - 1).clamp(0, 255)
    right_error = (codebook[right] - clipped).abs()
    left_error = (codebook[left] - clipped).abs()
    return torch.where(left_error <= right_error, left, right).to(torch.uint8)


def _nearest_code_bounded(
    values: torch.Tensor,
    codebook: torch.Tensor,
    low: float,
    high: float,
) -> torch.Tensor:
    """``_nearest_code`` with clamp bounds that are already on the host.

    ``values`` is already clamped to ``[low, high]`` by the caller, so the
    lower-bound search lands in ``[0, 255]`` and needs no upper clamp.
    """

    clipped = values.clamp(low, high)
    right = torch.searchsorted(codebook, clipped, right=False)
    left = (right - 1).clamp(0, 255)
    right_error = (codebook[right] - clipped).abs()
    left_error = (codebook[left] - clipped).abs()
    return torch.where(left_error <= right_error, left, right).to(torch.uint8)


def _error_ok(kind: int, original: torch.Tensor, decoded: torch.Tensor, scale: float) -> bool:
    if not bool(torch.isfinite(decoded).all().item()):
        return False
    if kind == KIND_M:
        if original.numel() == 0:
            return True
        error = (decoded - original).abs().max().item()
        return error <= MAX_M_NORMALIZED_ABS_ERROR * max(scale, 0.0)
    nonzero = original != 0
    if not bool(nonzero.any().item()):
        return True
    denom = original[nonzero].abs().clamp_min(1.0e-12)
    relative = ((decoded[nonzero] - original[nonzero]).abs() / denom).max().item()
    return relative <= MAX_V_RELATIVE_ERROR


def _error_ok_rows(
    kind: int,
    original: torch.Tensor,
    decoded: torch.Tensor,
    scale: torch.Tensor,
) -> torch.Tensor:
    """Row-batched form of :func:`_error_ok` for ``(tiles, elements)`` input.

    The reductions are exact maxima over the same element sets as the per-tile
    scalar checks, so both forms agree bit for bit on the same device.
    """

    finite = torch.isfinite(decoded).all(dim=-1)
    if kind == KIND_M:
        error = (decoded - original).abs().amax(dim=-1)
        return finite & (error <= MAX_M_NORMALIZED_ABS_ERROR * scale.clamp(min=0.0))
    nonzero = original != 0
    denom = original.abs().clamp_min(1.0e-12)
    relative = ((decoded - original).abs() / denom).masked_fill(~nonzero, 0.0).amax(dim=-1)
    return finite & (~nonzero.any(dim=-1) | (relative <= MAX_V_RELATIVE_ERROR))


def _bitmap(mask: torch.Tensor) -> bytes:
    values = mask.detach().to(device="cpu", dtype=torch.uint8).numpy()
    packed = np.packbits(values, bitorder="little")
    return packed.tobytes()


def _unpack_bitmap(data: bytes, count: int) -> np.ndarray:
    if len(data) != (count + 7) // 8:
        raise ValueError("invalid sparse state bitmap length")
    return np.unpackbits(np.frombuffer(data, dtype=np.uint8), bitorder="little")[:count].astype(bool)


def _raw_payload(flat_state: torch.Tensor, codec: str, qtile_size: int) -> StatePayload:
    row_count = int(flat_state.shape[0])
    raw_size = int(flat_state.numel() * 4)
    if codec == CODEC_FP16:
        data = flat_state.detach().to(dtype=torch.float16, device="cpu").numpy().tobytes()
    elif codec == CODEC_FP32:
        data = flat_state.detach().to(dtype=torch.float32, device="cpu").numpy().tobytes()
    else:
        raise ValueError(f"unsupported raw state codec {codec!r}")
    return StatePayload(codec, row_count, raw_size, data, qtile_size=qtile_size)


_WIDTHS = (3, 1, 3, 4, 3, 45)
_KIND_WIDTH = 59


def _iter_groups(row_count: int) -> Iterable[tuple[int, int, int]]:
    for kind in (KIND_M, KIND_V):
        base = kind * _KIND_WIDTH
        cursor = base
        for group_id, width in enumerate(_WIDTHS):
            yield kind, group_id, cursor
            cursor += width


@dataclass(frozen=True)
class _GroupTensors:
    """Per-group device tensors shared by the vectorized encoder and its caller."""

    kind: int
    group_id: int
    width: int
    n_tiles: int
    # row stride of the per-tile buffers (``qtile_size`` rounded up to the
    # kernel block size; equal to ``qtile_size`` on the PyTorch path)
    tile_stride: int
    # (n_tiles, 2 * tile_stride) uint8: nearest codes | nonzero mask
    codes_mask: torch.Tensor
    # (n_tiles, 4) int32: mode | count | nnz | scale bits
    meta: torch.Tensor
    # flat (n_tiles * tile_stride,) fallback sources, sliced by element offset
    fp16_source: torch.Tensor
    fp32_source: torch.Tensor


def _encode_group_tensors_torch(
    flat_state: torch.Tensor,
    kind: int,
    group_id: int,
    width: int,
    qtile_size: int,
) -> _GroupTensors:
    """Vectorized tile decisions for one component group (PyTorch path).

    Every per-tile scalar in the reference implementation (finiteness, nonzero
    count, scale, V non-negativity, INT8 error check, FP16 fallback and the
    dense/sparse choice) becomes one row reduction here; the serialized bytes
    are still assembled on the host.
    """

    device = flat_state.device
    column = kind * _KIND_WIDTH + sum(_WIDTHS[:group_id])
    values = flat_state[:, column : column + width].reshape(-1)
    element_count = int(values.numel())
    n_tiles = (element_count + qtile_size - 1) // qtile_size
    padded = values.new_zeros(n_tiles * qtile_size)
    padded[:element_count] = values
    tiles = padded.reshape(n_tiles, qtile_size)
    offsets = torch.arange(n_tiles, device=device) * qtile_size
    counts = (element_count - offsets).clamp(max=qtile_size)

    nonzero = tiles != 0
    nnz = nonzero.sum(dim=1)
    absmax = tiles.abs().amax(dim=1)
    # ``amax`` propagates NaN and Inf, so this one reduction decides finiteness.
    finite = torch.isfinite(absmax)
    zero_tiles = (nnz == 0) & finite
    if kind == KIND_V:
        invalid_positive = ((tiles < 0) & nonzero).any(dim=1)
    else:
        invalid_positive = torch.zeros_like(finite)
    candidates = finite & ~invalid_positive & (absmax > 0.0)

    # Zero out ineligible tiles so code search, decoding and the error checks
    # stay well defined everywhere; their results are discarded below.
    codebook = get_codebook(kind, device)
    low, high = _CODEBOOK_BOUNDS[kind]
    safe_values = torch.where(candidates.unsqueeze(1), tiles, torch.zeros_like(tiles))
    safe_scale = torch.where(candidates, absmax, torch.ones_like(absmax))
    normalized = (safe_values / safe_scale.unsqueeze(1)).clamp(low, high)
    codes = _nearest_code_bounded(normalized, codebook, low, high)
    decoded = codebook[codes.long()] * safe_scale.unsqueeze(1)
    int8_ok = candidates & _error_ok_rows(kind, safe_values, decoded, safe_scale)

    half_values = tiles.to(torch.float16)
    # fp32->fp16 rounding is monotone and ``absmax`` is attained by an element,
    # so the scalar decides overflow for the whole tile.
    half_ok = finite & torch.isfinite(absmax.to(torch.float16).to(torch.float32))
    half_decoded = half_values.to(torch.float32)
    half_ok = half_ok & _error_ok_rows(kind, tiles, half_decoded, absmax)
    half_use = half_ok & ~int8_ok

    # ``len(sparse) < len(dense)`` in bytes, decided without building either.
    sparse_bytes = (counts + 7) // 8 + nnz
    sparse_ok = int8_ok & (sparse_bytes < counts)

    mode = torch.full((n_tiles,), MODE_FP32, dtype=torch.uint8, device=device)
    # Same precedence as successive ``where`` calls, without the temporaries.
    mode.masked_fill_(half_use, MODE_FP16)
    mode.masked_fill_(int8_ok & ~sparse_ok, MODE_DENSE_INT8)
    mode.masked_fill_(sparse_ok, MODE_SPARSE_INT8)
    mode.masked_fill_(zero_tiles, MODE_ZERO)

    # The fallback rows are selected on the host from this metadata, so no
    # ``torch.nonzero`` (which synchronizes the device) runs per group.
    meta = torch.stack(
        (
            mode.to(torch.int32),
            counts.to(torch.int32),
            nnz.to(torch.int32),
            absmax.view(torch.int32),
        ),
        dim=1,
    )
    return _GroupTensors(
        kind=kind,
        group_id=group_id,
        width=width,
        n_tiles=n_tiles,
        tile_stride=qtile_size,
        codes_mask=torch.cat((codes, nonzero.to(torch.uint8)), dim=1),
        meta=meta,
        fp16_source=half_values.reshape(-1),
        fp32_source=tiles.reshape(-1),
    )


_ENCODE_BACKEND = os.environ.get("TIDE_STATE_ENCODE_BACKEND", "auto").strip().lower()


def _triton_enabled(device, qtile_size):
    return False


def _encode_group_tensors(
    flat_state: torch.Tensor,
    kind: int,
    group_id: int,
    width: int,
    qtile_size: int,
) -> _GroupTensors:
    """Per-group tile decisions; Triton on CUDA devices unless disabled."""

    if _triton_enabled(flat_state.device, qtile_size):
        from storage import state_quantization_triton

        return state_quantization_triton.encode_group_triton(
            flat_state, kind, group_id, width, qtile_size
        )
    return _encode_group_tensors_torch(flat_state, kind, group_id, width, qtile_size)


def encode_state(
    flat_state: torch.Tensor,
    *,
    quantization: str = "int8_dynamic",
    qtile_size: int = DEFAULT_QTILE_SIZE,
) -> StatePayload:
    """Encode an ``(rows, 118)`` FP32 state tensor.

    Quantization and error checks happen on the source device; only codes, the
    nonzero mask and metadata are copied to CPU, plus a group's fallback source
    when that group has any FP16/FP32 tile.  The produced payload is
    byte-for-byte identical to :func:`_encode_state_per_tile_reference`.
    """

    if not torch.is_tensor(flat_state):
        flat_state = torch.as_tensor(flat_state, dtype=torch.float32)
    if flat_state.dim() != 2 or int(flat_state.shape[1]) != STATE_WIDTH:
        raise ValueError(
            f"state must have shape (rows, {STATE_WIDTH}), got {tuple(flat_state.shape)}"
        )
    qtile_size = int(qtile_size)
    if qtile_size <= 0 or qtile_size > 0xFFFF:
        raise ValueError("qtile_size must be in [1, 65535]")
    flat_state = flat_state.detach().to(dtype=torch.float32).contiguous()
    quantization = str(quantization).lower()
    if quantization == "off":
        return _raw_payload(flat_state, CODEC_FP32, qtile_size)
    if quantization == "fp16":
        return _raw_payload(flat_state, CODEC_FP16, qtile_size)
    if quantization != "int8_dynamic":
        raise ValueError(
            f"unsupported state quantization {quantization!r}; expected off, fp16, int8_dynamic"
        )

    row_count = int(flat_state.shape[0])
    raw_size = int(flat_state.numel() * 4)
    device = flat_state.device
    groups = [
        _encode_group_tensors(flat_state, kind, group_id, _WIDTHS[group_id], qtile_size)
        for kind, group_id, _logical_base in _iter_groups(row_count)
    ]

    # First D2H: per-tile metadata.  The host then decides which rows need an
    # FP16/FP32 fallback, so the gathers use known indices and no device-side
    # ``nonzero`` (which would synchronize once per group).
    meta_host = torch.cat([t.meta for t in groups], dim=0).detach().cpu().numpy()
    codes_mask_host = torch.cat([t.codes_mask for t in groups], dim=0).detach().cpu().numpy()

    layout = []
    fp16_parts: list[torch.Tensor] = []
    fp32_parts: list[torch.Tensor] = []
    fp16_base = 0
    fp32_base = 0
    row_base = 0
    for tensors in groups:
        modes = meta_host[row_base : row_base + tensors.n_tiles, 0]
        has16 = bool((modes == MODE_FP16).any())
        has32 = bool((modes == MODE_FP32).any())
        layout.append(
            (
                tensors,
                row_base,
                fp16_base if has16 else -1,
                fp32_base if has32 else -1,
            )
        )
        # Whole-group flat fallback sources: the host knows from ``meta``
        # whether a group needs them, so nothing is transferred otherwise.
        if has16:
            fp16_parts.append(tensors.fp16_source)
            fp16_base += int(tensors.fp16_source.numel())
        if has32:
            fp32_parts.append(tensors.fp32_source)
            fp32_base += int(tensors.fp32_source.numel())
        row_base += tensors.n_tiles

    # Additional D2H copies only when a tile actually fell back.
    fp16_host = (
        torch.cat(fp16_parts, dim=0).detach().cpu().numpy()
        if fp16_parts
        else np.empty((0, qtile_size), dtype=np.float16)
    )
    fp32_host = (
        torch.cat(fp32_parts, dim=0).detach().cpu().numpy()
        if fp32_parts
        else np.empty((0, qtile_size), dtype=np.float32)
    )

    descriptors: list[tuple[int, int, int, int, int, int, int, int, float]] = []
    data_parts: list[bytes] = []
    data_cursor = 0
    zero_tiles = 0
    sparse_tiles = 0
    fp16_fallback_tiles = 0
    fp32_fallback_tiles = 0
    for tensors, tile_row_base, group_fp16_base, group_fp32_base in layout:
        kind = tensors.kind
        group_id = tensors.group_id
        for tile_index in range(tensors.n_tiles):
            mode, count, nnz, scale_bits = meta_host[tile_row_base + tile_index]
            mode = int(mode)
            count = int(count)
            # The descriptor offset is relative to this component group.  A
            # row-major ``(rows, 118)`` tensor is not contiguous by component,
            # so the decoder uses ``kind`` and ``group_id`` to scatter tiles
            # back into their original columns.
            logical_offset = tile_index * qtile_size
            if mode == MODE_ZERO:
                zero_tiles += 1
                descriptors.append(
                    (kind, group_id, MODE_ZERO, logical_offset, count, 0, data_cursor, 0, 0.0)
                )
                continue
            codes_row = codes_mask_host[tile_row_base + tile_index, :count]
            if mode == MODE_DENSE_INT8:
                encoded = codes_row.tobytes()
            elif mode == MODE_SPARSE_INT8:
                sparse_tiles += 1
                nonzero_row = codes_mask_host[
                    tile_row_base + tile_index,
                    tensors.tile_stride : tensors.tile_stride + count,
                ].view(np.bool_)
                encoded = (
                    np.packbits(nonzero_row, bitorder="little").tobytes()
                    + codes_row[nonzero_row].tobytes()
                )
            elif mode == MODE_FP16:
                fp16_fallback_tiles += 1
                offset = group_fp16_base + tile_index * tensors.tile_stride
                encoded = fp16_host[offset : offset + count].tobytes()
            else:
                fp32_fallback_tiles += 1
                offset = group_fp32_base + tile_index * tensors.tile_stride
                encoded = fp32_host[offset : offset + count].tobytes()
            data_parts.append(encoded)
            scale = float(np.array([scale_bits], dtype=np.int32).view(np.float32)[0])
            descriptor_scale = scale if math.isfinite(scale) else 0.0
            descriptors.append(
                (
                    kind,
                    group_id,
                    mode,
                    logical_offset,
                    count,
                    int(nnz),
                    data_cursor,
                    len(encoded),
                    descriptor_scale,
                )
            )
            data_cursor += len(encoded)

    tile_count = len(descriptors)
    header_size = HEADER.size + tile_count * DESCRIPTOR.size
    header = HEADER.pack(
        MAGIC,
        PAYLOAD_VERSION,
        0,
        row_count,
        STATE_WIDTH,
        qtile_size,
        tile_count,
        raw_size,
        header_size,
        data_cursor,
        SIGNED_CODEBOOK_TAG,
        POSITIVE_CODEBOOK_TAG,
        0,
        0,
    )
    descriptor_bytes = bytearray()
    for kind, group_id, mode, logical_offset, count, nnz, data_offset, data_size, scale in descriptors:
        descriptor_bytes.extend(
            DESCRIPTOR.pack(
                int(kind),
                int(mode),
                int(group_id),
                int(logical_offset),
                int(count),
                int(nnz),
                int(data_offset),
                int(data_size),
                float(scale),
                0,
            )
        )
    payload = bytes(header + descriptor_bytes + b"".join(data_parts))
    return StatePayload(
        CODEC_INT8,
        row_count,
        raw_size,
        payload,
        qtile_size=qtile_size,
        codebook_id=CODEBOOK_ID,
        zero_tiles=zero_tiles,
        sparse_tiles=sparse_tiles,
        fp16_fallback_tiles=fp16_fallback_tiles,
        fp32_fallback_tiles=fp32_fallback_tiles,
    )


# Retained explicitly for the first implementation's performance comparison.
encode_state_group_triton_legacy = encode_state


def encode_state(flat_state, *, quantization="int8_dynamic", qtile_size=DEFAULT_QTILE_SIZE, profile=None):
    if torch.is_tensor(flat_state):
        flat_state = flat_state.detach().to(device="cpu", dtype=torch.float32)
    if str(quantization).lower() == "int8_calibrated":
        from tests.helpers.legacy_calibrated_quantization_reference import encode_calibrated, get_profile
        return encode_calibrated(flat_state, profile=get_profile() if profile is None else profile, qtile_size=qtile_size)
    return encode_state_group_triton_legacy(flat_state, quantization=quantization, qtile_size=qtile_size)


def _encode_state_per_tile_reference(
    flat_state: torch.Tensor,
    *,
    quantization: str = "int8_dynamic",
    qtile_size: int = DEFAULT_QTILE_SIZE,
) -> StatePayload:
    """Original per-tile encoder, kept as the byte-for-byte test reference.

    It performs several host synchronizations per tile and must not be used on
    the training path.
    """

    if not torch.is_tensor(flat_state):
        flat_state = torch.as_tensor(flat_state, dtype=torch.float32)
    if flat_state.dim() != 2 or int(flat_state.shape[1]) != STATE_WIDTH:
        raise ValueError(
            f"state must have shape (rows, {STATE_WIDTH}), got {tuple(flat_state.shape)}"
        )
    qtile_size = int(qtile_size)
    if qtile_size <= 0 or qtile_size > 0xFFFF:
        raise ValueError("qtile_size must be in [1, 65535]")
    flat_state = flat_state.detach().to(dtype=torch.float32).contiguous()
    quantization = str(quantization).lower()
    if quantization == "off":
        return _raw_payload(flat_state, CODEC_FP32, qtile_size)
    if quantization == "fp16":
        return _raw_payload(flat_state, CODEC_FP16, qtile_size)
    if quantization != "int8_dynamic":
        raise ValueError(
            f"unsupported state quantization {quantization!r}; expected off, fp16, int8_dynamic"
        )

    row_count = int(flat_state.shape[0])
    raw_size = int(flat_state.numel() * 4)
    descriptors: list[tuple[int, int, int, int, int, int, int, int, float]] = []
    data_parts: list[bytes] = []
    data_cursor = 0
    zero_tiles = 0
    sparse_tiles = 0
    fp16_fallback_tiles = 0
    fp32_fallback_tiles = 0

    for kind, group_id, logical_base in _iter_groups(row_count):
        width = 0
        # The next group boundary is obtained from the fixed parameter layout.
        for candidate_kind, candidate_group, candidate_base in _iter_groups(row_count):
            if candidate_kind == kind and candidate_base == logical_base:
                width = (3, 1, 3, 4, 3, 45)[candidate_group]
                break
        if width <= 0:
            raise RuntimeError("failed to resolve state component width")
        column = logical_base - kind * 59
        values = flat_state[:, kind * 59 + column : kind * 59 + column + width].reshape(-1)
        for offset in range(0, int(values.numel()), qtile_size):
            tile = values[offset : offset + qtile_size]
            count = int(tile.numel())
            finite = bool(torch.isfinite(tile).all().item())
            nonzero = tile != 0
            nnz = int(nonzero.sum().item())
            # The descriptor offset is relative to this component group.  A
            # row-major ``(rows, 118)`` tensor is not contiguous by component,
            # so the decoder uses ``kind`` and ``group_id`` to scatter tiles
            # back into their original columns.
            logical_offset = int(offset)
            if nnz == 0 and finite:
                zero_tiles += 1
                descriptors.append((kind, group_id, MODE_ZERO, logical_offset, count, 0, data_cursor, 0, 0.0))
                continue

            scale_tensor = tile.abs().max()
            scale = float(scale_tensor.detach().cpu().item())
            invalid_positive = kind == KIND_V and bool((tile[nonzero] < 0).any().item())
            use_int8 = finite and not invalid_positive and scale > 0.0
            mode = MODE_DENSE_INT8
            encoded = b""
            if use_int8:
                codebook = get_codebook(kind, flat_state.device)
                normalized = (tile / scale).clamp(float(codebook[0].item()), float(codebook[-1].item()))
                codes = _nearest_code(normalized, codebook)
                decoded = codebook[codes.long()] * scale
                if not _error_ok(kind, tile, decoded, scale):
                    use_int8 = False
                else:
                    dense = codes.detach().to(device="cpu", dtype=torch.uint8).numpy().tobytes()
                    sparse = _bitmap(nonzero) + codes[nonzero].detach().to(device="cpu", dtype=torch.uint8).numpy().tobytes()
                    if len(sparse) < len(dense):
                        mode = MODE_SPARSE_INT8
                        sparse_tiles += 1
                        encoded = sparse
                    else:
                        encoded = dense

            if not use_int8:
                fp16_ok = finite and bool(torch.isfinite(tile.to(torch.float16)).all().item())
                if fp16_ok:
                    fp16_decoded = tile.to(torch.float16).to(torch.float32)
                    fp16_ok = _error_ok(kind, tile, fp16_decoded, scale)
                if fp16_ok:
                    mode = MODE_FP16
                    fp16_fallback_tiles += 1
                    encoded = tile.detach().to(device="cpu", dtype=torch.float16).numpy().tobytes()
                else:
                    mode = MODE_FP32
                    fp32_fallback_tiles += 1
                    encoded = tile.detach().to(device="cpu", dtype=torch.float32).numpy().tobytes()

            data_parts.append(encoded)
            descriptor_scale = scale if math.isfinite(scale) else 0.0
            descriptors.append(
                (
                    kind,
                    group_id,
                    mode,
                    logical_offset,
                    count,
                    nnz,
                    data_cursor,
                    len(encoded),
                    descriptor_scale,
                )
            )
            data_cursor += len(encoded)

    tile_count = len(descriptors)
    header_size = HEADER.size + tile_count * DESCRIPTOR.size
    header = HEADER.pack(
        MAGIC,
        PAYLOAD_VERSION,
        0,
        row_count,
        STATE_WIDTH,
        qtile_size,
        tile_count,
        raw_size,
        header_size,
        data_cursor,
        SIGNED_CODEBOOK_TAG,
        POSITIVE_CODEBOOK_TAG,
        0,
        0,
    )
    descriptor_bytes = bytearray()
    for kind, group_id, mode, logical_offset, count, nnz, data_offset, data_size, scale in descriptors:
        descriptor_bytes.extend(
            DESCRIPTOR.pack(
                int(kind),
                int(mode),
                int(group_id),
                int(logical_offset),
                int(count),
                int(nnz),
                int(data_offset),
                int(data_size),
                float(scale),
                0,
            )
        )
    payload = bytes(header + descriptor_bytes + b"".join(data_parts))
    return StatePayload(
        CODEC_INT8,
        row_count,
        raw_size,
        payload,
        qtile_size=qtile_size,
        codebook_id=CODEBOOK_ID,
        zero_tiles=zero_tiles,
        sparse_tiles=sparse_tiles,
        fp16_fallback_tiles=fp16_fallback_tiles,
        fp32_fallback_tiles=fp32_fallback_tiles,
    )


def _parse_payload(payload: StatePayload):
    if payload.codec != CODEC_INT8:
        return None
    data = payload.payload
    if len(data) < HEADER.size:
        raise ValueError("state payload is shorter than its header")
    (
        magic,
        version,
        _flags,
        row_count,
        width,
        qtile_size,
        tile_count,
        raw_size,
        header_size,
        payload_data_size,
        m_codebook,
        v_codebook,
        _reserved0,
        _reserved1,
    ) = HEADER.unpack_from(data, 0)
    if magic != MAGIC or int(version) != PAYLOAD_VERSION:
        raise ValueError("unsupported state payload magic/version")
    if int(m_codebook) != SIGNED_CODEBOOK_TAG or int(v_codebook) != POSITIVE_CODEBOOK_TAG:
        raise ValueError("state payload uses an unsupported codebook")
    if payload.codebook_id and payload.codebook_id != CODEBOOK_ID:
        raise ValueError("state payload codebook metadata mismatch")
    if qtile_size <= 0 or tile_count <= 0:
        raise ValueError("state payload has invalid tile metadata")
    if payload.qtile_size and int(payload.qtile_size) != int(qtile_size):
        raise ValueError("state payload tile-size metadata mismatch")
    if width != STATE_WIDTH or row_count != payload.row_count:
        raise ValueError("state payload shape metadata mismatch")
    if raw_size != payload.raw_size:
        raise ValueError("state payload raw-size metadata mismatch")
    if header_size != HEADER.size + tile_count * DESCRIPTOR.size:
        raise ValueError("state payload header size mismatch")
    if header_size + payload_data_size != len(data):
        raise ValueError("state payload data size mismatch")
    descriptors = []
    group_ranges: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for index in range(tile_count):
        try:
            descriptor = DESCRIPTOR.unpack_from(
                data, HEADER.size + index * DESCRIPTOR.size
            )
        except struct.error as error:
            raise ValueError("state payload descriptor table is truncated") from error
        kind, mode, group_id, logical_offset, count, nonzero_count, data_offset, data_size, scale, _reserved = descriptor
        if kind not in (KIND_M, KIND_V):
            raise ValueError("state payload has an invalid state kind")
        if mode not in _MODE_NAMES:
            raise ValueError("state payload has an invalid tile mode")
        widths = (3, 1, 3, 4, 3, 45)
        if group_id >= len(widths) or count <= 0:
            raise ValueError("state payload has an invalid tile descriptor")
        if logical_offset + count > row_count * widths[group_id]:
            raise ValueError("state payload tile exceeds its component group")
        group_ranges.setdefault((int(kind), int(group_id)), []).append(
            (int(logical_offset), int(logical_offset + count))
        )
        if data_offset + data_size > payload_data_size:
            raise ValueError("state payload tile exceeds its data section")
        if not np.isfinite(scale):
            raise ValueError("state payload tile scale is not finite")
        if nonzero_count > count:
            raise ValueError("state payload has an invalid nonzero count")
        if mode == MODE_ZERO and (data_size != 0 or nonzero_count != 0):
            raise ValueError("zero state tile must not contain data")
        if mode in (MODE_DENSE_INT8, MODE_SPARSE_INT8) and scale <= 0.0:
            raise ValueError("INT8 state tile scale must be positive")
        if mode == MODE_DENSE_INT8 and data_size != count:
            raise ValueError("dense INT8 tile length mismatch")
        if mode == MODE_SPARSE_INT8:
            if data_size != (count + 7) // 8 + nonzero_count:
                raise ValueError("sparse INT8 tile length mismatch")
        if mode == MODE_FP16 and data_size != count * 2:
            raise ValueError("FP16 tile length mismatch")
        if mode == MODE_FP32 and data_size != count * 4:
            raise ValueError("FP32 tile length mismatch")
        descriptors.append(descriptor)
    for kind in (KIND_M, KIND_V):
        for group_id, width in enumerate((3, 1, 3, 4, 3, 45)):
            ranges = sorted(group_ranges.get((kind, group_id), []))
            cursor = 0
            for start, end in ranges:
                if start != cursor:
                    raise ValueError("state payload has a gap or overlap between tiles")
                cursor = end
            if cursor != row_count * width:
                raise ValueError("state payload does not cover every state scalar")
    return descriptors, header_size


def validate_state_payload(payload: StatePayload) -> None:
    if not isinstance(payload, StatePayload):
        raise TypeError(f"expected StatePayload, got {type(payload).__name__}")
    if payload.row_count <= 0 or payload.raw_size != payload.row_count * STATE_WIDTH * 4:
        raise ValueError("invalid state payload row_count/raw_size")
    if payload.codec == CODEC_CALIBRATED:
        from tests.helpers.legacy_calibrated_quantization_reference import validate_calibrated
        validate_calibrated(payload)
    elif payload.codec == CODEC_INT8:
        _parse_payload(payload)
    elif payload.codec == CODEC_FP16:
        if len(payload.payload) != payload.row_count * STATE_WIDTH * 2:
            raise ValueError("invalid FP16 state payload length")
    elif payload.codec == CODEC_FP32:
        if len(payload.payload) != payload.raw_size:
            raise ValueError("invalid FP32 state payload length")
    else:
        raise ValueError(f"unsupported state payload codec {payload.codec!r}")


def decode_state(payload: StatePayload | torch.Tensor, device: Optional[torch.device | str] = None) -> torch.Tensor:
    """Decode a state payload to an FP32 ``(rows, 118)`` tensor."""

    if torch.is_tensor(payload):
        result = payload.to(dtype=torch.float32, device=device or payload.device)
        return result.reshape(-1, STATE_WIDTH).contiguous()
    validate_state_payload(payload)
    if payload.codec == CODEC_CALIBRATED:
        from tests.helpers.legacy_calibrated_quantization_reference import decode_calibrated
        return decode_calibrated(payload, device=device)
    target = torch.device(device) if device is not None else torch.device("cpu")
    if payload.codec == CODEC_FP32:
        array = np.frombuffer(payload.payload, dtype=np.float32).copy()
        return torch.from_numpy(array).reshape(payload.row_count, STATE_WIDTH).to(target)
    if payload.codec == CODEC_FP16:
        array = np.frombuffer(payload.payload, dtype=np.float16).copy()
        return torch.from_numpy(array).reshape(payload.row_count, STATE_WIDTH).to(target, dtype=torch.float32)

    descriptors, data_start = _parse_payload(payload)
    output = torch.zeros(payload.row_count * STATE_WIDTH, dtype=torch.float32, device=target)
    host = payload.payload
    for descriptor in descriptors:
        kind, mode, group_id, logical_offset, count, nonzero_count, data_offset, data_size, scale, _reserved = descriptor
        start = data_start + int(data_offset)
        end = start + int(data_size)
        raw = host[start:end]
        if mode == MODE_ZERO:
            continue
        if mode == MODE_DENSE_INT8:
            if len(raw) != count:
                raise ValueError("dense INT8 tile length mismatch")
            codes = torch.from_numpy(np.frombuffer(raw, dtype=np.uint8).copy()).to(target, dtype=torch.long)
            values = get_codebook(kind, target)[codes] * float(scale)
        elif mode == MODE_SPARSE_INT8:
            bitmap_size = (count + 7) // 8
            if len(raw) != bitmap_size + nonzero_count:
                raise ValueError("sparse INT8 tile length mismatch")
            mask = torch.from_numpy(_unpack_bitmap(raw[:bitmap_size], count)).to(target)
            codes = torch.from_numpy(np.frombuffer(raw[bitmap_size:], dtype=np.uint8).copy()).to(target, dtype=torch.long)
            values = torch.zeros(count, dtype=torch.float32, device=target)
            values[mask] = get_codebook(kind, target)[codes] * float(scale)
        elif mode == MODE_FP16:
            if len(raw) != count * 2:
                raise ValueError("FP16 tile length mismatch")
            values = torch.from_numpy(np.frombuffer(raw, dtype=np.float16).copy()).to(target, dtype=torch.float32)
        elif mode == MODE_FP32:
            if len(raw) != count * 4:
                raise ValueError("FP32 tile length mismatch")
            values = torch.from_numpy(np.frombuffer(raw, dtype=np.float32).copy()).to(target)
        else:
            raise ValueError(f"unknown state tile mode {mode}")
        widths = (3, 1, 3, 4, 3, 45)
        if int(group_id) < 0 or int(group_id) >= len(widths):
            raise ValueError("state tile has invalid component group")
        component_start = int(kind) * 59 + sum(widths[: int(group_id)])
        component_width = widths[int(group_id)]
        if int(logical_offset) + int(count) > payload.row_count * component_width:
            raise ValueError("state tile exceeds component group")
        linear = torch.arange(
            int(logical_offset),
            int(logical_offset) + int(count),
            device=target,
            dtype=torch.long,
        )
        row_indices = torch.div(linear, component_width, rounding_mode="floor")
        column_indices = linear.remainder(component_width) + component_start
        output_view = output.reshape(payload.row_count, STATE_WIDTH)
        output_view[row_indices, column_indices] = values
    return output.reshape(payload.row_count, STATE_WIDTH)


def state_payload_from_tensor(tensor: torch.Tensor, *, codec: str = CODEC_FP32, qtile_size: int = DEFAULT_QTILE_SIZE) -> StatePayload:
    """Wrap a legacy FP32 tensor or encode it using the requested codec."""

    if codec == CODEC_CALIBRATED:
        return encode_state(tensor, quantization="int8_calibrated", qtile_size=qtile_size)
    if codec == CODEC_INT8:
        return encode_state(tensor, quantization="int8_dynamic", qtile_size=qtile_size)
    if codec == CODEC_FP16:
        return encode_state(tensor, quantization="fp16", qtile_size=qtile_size)
    if codec == CODEC_FP32:
        return encode_state(tensor, quantization="off", qtile_size=qtile_size)
    raise ValueError(f"unsupported state codec {codec!r}")


__all__ = [
    "CODEBOOK_ID",
    "SIGNED_CODEBOOK_ID",
    "POSITIVE_CODEBOOK_ID",
    "CODEC_FP16",
    "CODEC_FP32",
    "CODEC_INT8",
    "CODEC_CALIBRATED",
    "DEFAULT_QTILE_SIZE",
    "StatePayload",
    "decode_state",
    "encode_state",
    "codebook_ids",
    "get_codebook",
    "state_payload_from_tensor",
    "validate_state_payload",
]

# Explicitly test-only name for the vectorized historical CPU writer.
_encode_state_fused_reference = encode_state_group_triton_legacy
