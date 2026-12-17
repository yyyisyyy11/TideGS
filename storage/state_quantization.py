"""Production off/fixed-INT8 writers and backward-compatible state readers.

New INT8 payloads use the single immutable codebook. Historical dynamic v1,
self-contained calibrated v2 and raw FP16/FP32 payloads remain read-only.
"""

from __future__ import annotations


import struct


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


HEADER = struct.Struct("<8sHHIHHIIIIHHII")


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
CODEC_FIXED = "fixed_int8_v1"


_MODE_NAMES = {
    MODE_ZERO: "zero",
    MODE_DENSE_INT8: "dense_int8",
    MODE_SPARSE_INT8: "sparse_int8",
    MODE_FP16: "fp16",
    MODE_FP32: "fp32",
}


@dataclass(frozen=True)
class StatePayload:
    """Opaque state bytes carried by the RAM cache and SSD extent.

    ``payload`` is always CPU-owned bytes.  It contains the fixed header and
    tile descriptors for encoded formats, while ``raw_size`` remains the
    uncompressed FP32 size used for validation and metrics.
    """

    codec: str
    row_count: int
    raw_size: int
    payload: bytes
    qtile_size: int = 0
    codebook_id: str = ""
    zero_tiles: int = 0
    sparse_tiles: int = 0
    fp16_fallback_tiles: int = 0
    fp32_fallback_tiles: int = 0

    @property
    def compressed_size(self) -> int:
        return len(self.payload)

    @property
    def is_compressed(self) -> bool:
        return self.codec != CODEC_FP32

    def as_bytes(self) -> bytes:
        return bytes(self.payload)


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


def _unpack_bitmap(data: bytes, count: int) -> np.ndarray:
    if len(data) != (count + 7) // 8:
        raise ValueError("invalid sparse state bitmap length")
    return np.unpackbits(np.frombuffer(data, dtype=np.uint8), bitorder="little")[:count].astype(bool)


_WIDTHS = (3, 1, 3, 4, 3, 45)


_KIND_WIDTH = 59


def _iter_groups(row_count: int) -> Iterable[tuple[int, int, int]]:
    for kind in (KIND_M, KIND_V):
        base = kind * _KIND_WIDTH
        cursor = base
        for group_id, width in enumerate(_WIDTHS):
            yield kind, group_id, cursor
            cursor += width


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
    from .state_dequantization_triton_batch import _cached_prepared_plan, prepare_payload
    if _cached_prepared_plan(payload) is not None:
        return
    if payload.row_count <= 0 or payload.raw_size != payload.row_count * STATE_WIDTH * 4:
        raise ValueError("invalid state payload row_count/raw_size")
    if payload.codec == CODEC_FIXED:
        if not isinstance(payload.payload, bytes):
            # Preserve the validator's bytes-only contract and error message.
            from .state_fixed_quantization import validate_fixed
            validate_fixed(payload)
        prepare_payload(payload)
    elif payload.codec == CODEC_CALIBRATED:
        if not isinstance(payload.payload, bytes):
            from .state_calibrated_quantization import validate_calibrated
            validate_calibrated(payload)
        prepare_payload(payload)
    elif payload.codec == CODEC_INT8:
        # Retain historical validation errors before preparing the cached plan.
        _parse_payload(payload)
        prepare_payload(payload)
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
    if payload.codec == CODEC_FIXED:
        from .state_fixed_quantization import decode_fixed
        return decode_fixed(payload, device=device)
    if payload.codec == CODEC_CALIBRATED:
        from .state_calibrated_quantization import decode_calibrated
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


def encode_state(flat_state: torch.Tensor, *, quantization: str = "int8",
                 qtile_size: int = DEFAULT_QTILE_SIZE) -> StatePayload:
    """Write raw FP32 or fixed-codebook INT8; historical codecs are read-only."""
    if not torch.is_tensor(flat_state):
        raise TypeError("state must be a torch.Tensor")
    if flat_state.ndim != 2 or int(flat_state.shape[1]) != STATE_WIDTH or int(flat_state.shape[0]) <= 0:
        raise ValueError("state must have shape (positive rows,118)")
    quantization = str(quantization).lower()
    if quantization not in {"off", "int8"}:
        raise ValueError(f"unsupported state quantization {quantization!r}; expected off or int8")
    qtile_size = int(qtile_size)
    if not 1 <= qtile_size <= 0xFFFF:
        raise ValueError("state quantization tile size must be in [1,65535]")
    state = flat_state.detach().to(dtype=torch.float32).contiguous()
    if quantization == "off":
        raw = state.to(device="cpu").numpy().tobytes()
        return StatePayload(CODEC_FP32, int(state.shape[0]), int(state.numel()) * 4,
                            raw, qtile_size=qtile_size)
    if state.device.type == "cuda":
        from .state_quantization_triton_batch import encode_flat_state, supports_batch
        if not supports_batch(state.device, int(state.shape[0]), qtile_size):
            raise ValueError("native fixed INT8 encoding requires <=4096 rows and qtile512 or 2048")
        return encode_flat_state(state, qtile_size=qtile_size)
    from .state_fixed_quantization import encode_fixed
    return encode_fixed(state, qtile_size=qtile_size)


def state_payload_from_tensor(tensor: torch.Tensor, *, codec: str = CODEC_FP32,
                              qtile_size: int = DEFAULT_QTILE_SIZE) -> StatePayload:
    """Create a new raw FP32 or fixed-codebook INT8 payload."""
    modes = {CODEC_FP32: "off", CODEC_FIXED: "int8"}
    if codec not in modes:
        raise ValueError(f"state codec {codec!r} is read-only or unsupported for new payloads")
    return encode_state(tensor, quantization=modes[codec], qtile_size=qtile_size)


__all__ = [
    "CODEBOOK_ID", "SIGNED_CODEBOOK_ID", "POSITIVE_CODEBOOK_ID",
    "CODEC_FP16", "CODEC_FP32", "CODEC_INT8", "CODEC_CALIBRATED", "CODEC_FIXED",
    "DEFAULT_QTILE_SIZE", "StatePayload", "decode_state", "encode_state",
    "codebook_ids", "get_codebook", "state_payload_from_tensor", "validate_state_payload",
]
