"""Fixed-codebook INT8 state wire format and CPU reference implementation.

The 32-byte fixed LUT identity is persisted once per payload. The immutable
tables live in code, so preparing a payload never decodes its state on the CPU.
"""
from __future__ import annotations

from dataclasses import dataclass
import struct
import numpy as np

from .state_fixed_codebook import FIXED_CODEBOOK_ID, FIXED_DIGEST, get_fixed_profile

CODEC_FIXED = CODEC = "fixed_int8_v1"
MAGIC = b"TIDEQST3"
PAYLOAD_VERSION = 3
SIGNED_CODEBOOK_TAG = 5
POSITIVE_CODEBOOK_TAG = 6
HEADER = struct.Struct("<8sHHIHHIIIIHHII")
DESCRIPTOR = struct.Struct("<BBHIIIIIfI")
PREFIX_SIZE = 80
LUT_DIGEST_SIZE = 32
DEFAULT_QTILE_SIZE = QTILE = 512
SUPPORTED_QTILE_SIZES = (512, 2048)
STATE_WIDTH = 118
WIDTHS = (3, 1, 3, 4, 3, 45)
MODE_ZERO, MODE_DENSE_INT8, MODE_SPARSE_INT8 = range(3)
DESCRIPTOR_DTYPE = np.dtype([
    ("kind", "u1"), ("mode", "u1"), ("group", "<u2"),
    ("logical", "<u4"), ("count", "<u4"), ("nnz", "<u4"),
    ("offset", "<u4"), ("size", "<u4"), ("scale", "<f4"),
    ("reserved", "<u4"),
])
_FIXED_DIGEST_BYTES = bytes.fromhex(FIXED_DIGEST)
_POPCOUNT = np.array([bin(value).count("1") for value in range(256)], dtype=np.uint8)
_WIDTHS = np.asarray(WIDTHS, dtype=np.uint64)
_BASES = np.cumsum((0,) + WIDTHS[:-1], dtype=np.uint64)
_ZERO_CODES = (get_fixed_profile().tables == 0).argmax(axis=-1).astype(np.uint8)


@dataclass(frozen=True)
class NumpyFixedPayload:
    codec: str
    row_count: int
    raw_size: int
    payload: bytes
    qtile_size: int = QTILE
    codebook_id: str = FIXED_CODEBOOK_ID
    zero_tiles: int = 0
    sparse_tiles: int = 0
    fp16_fallback_tiles: int = 0
    fp32_fallback_tiles: int = 0

    @property
    def compressed_size(self):
        return len(self.payload)


def _nearest_codes(values, scale, thresholds):
    with np.errstate(all="ignore"):
        normalized = np.asarray(values / np.float32(scale if scale > 0 else 1), dtype=np.float32)
        return np.searchsorted(thresholds[:255], normalized, side="left").astype(np.uint8)


def encode_fixed_numpy(flat, *, qtile_size=QTILE):
    """CPU reference: exact FP32 normalization, nearest LUT and zero packing."""
    if qtile_size not in SUPPORTED_QTILE_SIZES:
        raise ValueError("fixed INT8 requires qtile_size=512 or 2048")
    qtile_size = int(qtile_size)
    array = np.ascontiguousarray(flat, dtype="<f4")
    if array.ndim != 2 or array.shape[1] != STATE_WIDTH or array.shape[0] <= 0:
        raise ValueError("state must have shape (positive rows,118)")
    if not np.isfinite(array).all() or np.any(array[:, 59:] < 0):
        raise ValueError("fixed INT8 state requires finite values and non-negative V")
    rows = int(array.shape[0])
    raw_size = rows * STATE_WIDTH * 4
    if raw_size > 0xFFFFFFFF:
        raise ValueError("fixed state raw size exceeds wire uint32 limit")
    profile = get_fixed_profile()
    descriptors, parts, cursor = [], [], 0
    zero_tiles = sparse_tiles = 0
    for kind in (0, 1):
        column = kind * 59
        for group, width in enumerate(WIDTHS):
            values = array[:, column:column + width].reshape(-1)
            for logical in range(0, len(values), qtile_size):
                x = values[logical:logical + qtile_size]
                scale = np.float32(np.max(np.abs(x)))
                count = len(x)
                nonzero = x != 0
                nnz = int(nonzero.sum())
                if not nnz:
                    mode, data, scale = MODE_ZERO, b"", np.float32(0)
                    zero_tiles += 1
                else:
                    codes = _nearest_codes(x, scale, profile.thresholds[kind, group])
                    bitmap = np.packbits(nonzero, bitorder="little").tobytes()
                    if len(bitmap) + nnz < count:
                        mode = MODE_SPARSE_INT8
                        data = bitmap + codes[nonzero].tobytes()
                        sparse_tiles += 1
                    else:
                        mode, data = MODE_DENSE_INT8, codes.tobytes()
                descriptors.append(DESCRIPTOR.pack(kind, mode, group, logical, count, nnz,
                                                    cursor, len(data), float(scale), 0))
                parts.append(data)
                cursor += len(data)
            column += width
    header_size = PREFIX_SIZE + len(descriptors) * DESCRIPTOR.size
    header = HEADER.pack(MAGIC, PAYLOAD_VERSION, 0, rows, STATE_WIDTH, qtile_size,
        len(descriptors), raw_size, header_size, cursor, SIGNED_CODEBOOK_TAG,
        POSITIVE_CODEBOOK_TAG, 0, 0)
    wire = header + _FIXED_DIGEST_BYTES + b"".join(descriptors) + b"".join(parts)
    return NumpyFixedPayload(CODEC_FIXED, rows, raw_size, wire, qtile_size,
                             FIXED_CODEBOOK_ID, zero_tiles, sparse_tiles)


def encode_fixed(flat, *, qtile_size=QTILE):
    """Return the shared payload type without moving CUDA state to the CPU."""
    from .state_quantization import StatePayload
    if hasattr(flat, "detach"):
        if flat.device.type != "cpu":
            raise ValueError("fixed CPU reference does not accept CUDA tensors")
        flat = flat.detach().float().contiguous().numpy()
    return StatePayload(**vars(encode_fixed_numpy(flat, qtile_size=qtile_size)))


def _bitmap_matrix(raw, data_start, desc, qtile_size):
    counts = desc["count"].astype(np.uint64)
    lengths = (counts + 7) // 8
    max_len = (qtile_size + 7) // 8
    if np.all(lengths == max_len):
        # parse_fixed has checked byte bounds in uint64 before intp indexing.
        offsets = desc["offset"].astype(np.intp) + data_start
        lanes = np.arange(max_len, dtype=np.intp)
        return raw[offsets[:, None] + lanes], lengths
    lanes = np.arange(max_len, dtype=np.uint64)[None, :]
    valid = lanes < lengths[:, None]
    indices = np.where(valid, data_start + desc["offset"].astype(np.uint64)[:, None] + lanes, 0)
    return np.where(valid, raw[indices.astype(np.intp)], 0), lengths


def _validate_partial_dense_tiles(raw, data_start, desc, qtile_size):
    """Check nonzero upper bounds using byte views/buffers, without gathers."""
    offsets = desc["offset"].astype(np.intp) + data_start
    counts = desc["count"]
    zero_codes = _ZERO_CODES[desc["kind"], desc["group"]]
    full = counts == qtile_size
    if np.all(full) and np.all(offsets[1:] == offsets[:-1] + qtile_size):
        codes = raw[offsets[0]:offsets[0] + len(desc) * qtile_size].reshape(-1, qtile_size)
        if np.any(np.count_nonzero(codes != zero_codes[:, None], axis=1) > desc["nnz"]):
            raise ValueError("fixed dense code/nonzero metadata mismatch")
        return
    full_indices = np.flatnonzero(full)
    if len(full_indices):
        codes = np.empty((len(full_indices), qtile_size), dtype=np.uint8)
        for row, index in enumerate(full_indices):
            start = offsets[index]
            codes[row] = raw[start:start + qtile_size]
        if np.any(np.count_nonzero(codes != zero_codes[full_indices, None], axis=1)
                  > desc["nnz"][full_indices]):
            raise ValueError("fixed dense code/nonzero metadata mismatch")
    for index in np.flatnonzero(~full):
        start = offsets[index]
        if np.count_nonzero(raw[start:start + int(counts[index])] != zero_codes[index]) > desc["nnz"][index]:
            raise ValueError("fixed dense code/nonzero metadata mismatch")


def parse_fixed(payload):
    """Vectorized wire/coverage/bitmap validation; no CPU reconstruction.

    Every address is checked in uint64 before any gather. The returned views
    reference immutable payload bytes and may be uploaded directly to a GPU.
    """
    if getattr(payload, "codec", None) != CODEC_FIXED:
        raise ValueError("expected fixed state payload codec")
    data = payload.payload
    rows, raw_size = payload.row_count, payload.raw_size
    if not isinstance(data, bytes) or rows <= 0 or raw_size != rows * STATE_WIDTH * 4:
        raise ValueError("invalid fixed state shape/raw size/bytes")
    if len(data) < PREFIX_SIZE:
        raise ValueError("fixed payload shorter than header and codebook identity")
    (magic, version, flags, wire_rows, width, qtile, tiles, wire_raw, header_size,
     data_size, m_tag, v_tag, lut_size, reserved) = HEADER.unpack_from(data)
    if (magic != MAGIC or version != PAYLOAD_VERSION or flags or m_tag != SIGNED_CODEBOOK_TAG
            or v_tag != POSITIVE_CODEBOOK_TAG or lut_size or reserved):
        raise ValueError("unsupported fixed state header/version/codebook tags")
    if (wire_rows != rows or width != STATE_WIDTH or qtile not in SUPPORTED_QTILE_SIZES
            or wire_raw != raw_size
            or tiles != 2 * sum((rows * w + qtile - 1) // qtile for w in WIDTHS)):
        raise ValueError("fixed state shape/tile metadata mismatch")
    if getattr(payload, "qtile_size", 0) not in (0, qtile):
        raise ValueError("fixed state qtile metadata mismatch")
    if header_size != PREFIX_SIZE + tiles * DESCRIPTOR.size or header_size + data_size != len(data):
        raise ValueError("fixed state header/data size mismatch")
    if data[HEADER.size:PREFIX_SIZE] != _FIXED_DIGEST_BYTES:
        raise ValueError("fixed state codebook identity checksum mismatch")
    if getattr(payload, "codebook_id", "") not in ("", FIXED_CODEBOOK_ID):
        raise ValueError("fixed state codebook metadata mismatch")
    if getattr(payload, "fp16_fallback_tiles", 0) or getattr(payload, "fp32_fallback_tiles", 0):
        raise ValueError("fixed state cannot contain precision fallback")
    desc = np.frombuffer(data, dtype=DESCRIPTOR_DTYPE, count=tiles, offset=PREFIX_SIZE)
    kind, mode, group = desc["kind"], desc["mode"], desc["group"]
    count = desc["count"].astype(np.uint64)
    logical = desc["logical"].astype(np.uint64)
    nnz = desc["nnz"].astype(np.uint64)
    offset, size = desc["offset"].astype(np.uint64), desc["size"].astype(np.uint64)
    if (np.any(kind > 1) or np.any(mode > 2) or np.any(group >= 6) or np.any(desc["reserved"])
            or np.any(count == 0) or np.any(count > qtile) or np.any(nnz > count)):
        raise ValueError("invalid fixed tile descriptor")
    widths = _WIDTHS[group]
    if np.any(logical + count > np.uint64(rows) * widths) or np.any(logical % qtile):
        raise ValueError("fixed tile logical bounds/layout mismatch")
    if np.any(count != np.minimum(qtile, np.uint64(rows) * widths - logical)):
        raise ValueError("fixed tile count does not match component layout")
    if np.any(offset + size > data_size):
        raise ValueError("fixed tile data bounds mismatch")
    zero, dense, sparse = (mode == value for value in range(3))
    if np.any(~np.isfinite(desc["scale"])) or np.any(desc["scale"] < 0):
        raise ValueError("invalid fixed tile scale")
    if np.any(zero & ((nnz != 0) | (desc["scale"] != 0))):
        raise ValueError("fixed zero tile metadata mismatch")
    if np.any((dense | sparse) & ((desc["scale"] <= 0) | (nnz == 0))):
        raise ValueError("fixed INT8 tile scale/nonzero metadata mismatch")
    expected_size = np.where(zero, 0, np.where(dense, count, (count + 7) // 8 + nnz))
    if np.any(size != expected_size):
        raise ValueError("fixed tile byte length mismatch")
    # Canonical tiles make coverage a unique integer-key check for either size.
    tile_counts = (np.uint64(rows) * np.tile(_WIDTHS, 2) + qtile - 1) // qtile
    prefixes = np.cumsum(tile_counts, dtype=np.uint64) - tile_counts
    keys = prefixes[kind.astype(np.uint64) * 6 + group] + logical // qtile
    expected_keys = np.arange(tiles, dtype=np.uint64)
    if not np.array_equal(keys, expected_keys) and not np.array_equal(np.sort(keys), expected_keys):
        raise ValueError("fixed tiles have duplicate/gap/overlap coverage")
    # Non-empty byte spans must cover the data section exactly, in any order.
    nonempty = np.flatnonzero(size)
    ne_off = offset[nonempty]
    ordered = (nonempty[np.argsort(ne_off, kind="stable")]
               if len(ne_off) > 1 and np.any(ne_off[1:] < ne_off[:-1]) else nonempty)
    starts, ends = offset[ordered], (offset + size)[ordered]
    if (len(ordered) and (starts[0] != 0 or ends[-1] != data_size or np.any(starts[1:] != ends[:-1]))) or (not len(ordered) and data_size):
        raise ValueError("fixed data section has gaps/overlaps")
    raw = np.frombuffer(data, dtype=np.uint8)
    selected = desc[sparse]
    if len(selected):
        bitmap, lengths = _bitmap_matrix(raw, header_size, selected, qtile)
        tails = bitmap[np.arange(len(selected)), lengths.astype(np.intp) - 1]
        remainder = selected["count"].astype(np.uint64) % 8
        masks = np.where(remainder, (1 << remainder) - 1, 255).astype(np.uint8)
        if (np.any(tails & ~masks)
                or np.any(_POPCOUNT[bitmap].sum(axis=1, dtype=np.uint64) != selected["nnz"])):
            raise ValueError("fixed sparse bitmap/nonzero metadata mismatch")
    # nnz == count is an unconditional upper bound on nonzero code count.
    partial_dense = desc[dense & (nnz < count)]
    if len(partial_dense):
        _validate_partial_dense_tiles(raw, header_size, partial_dense, qtile)
    return desc, header_size, get_fixed_profile()


def validate_fixed(payload):
    parse_fixed(payload)


def decode_fixed_numpy(payload):
    desc, data_start, profile = parse_fixed(payload)
    qtile = HEADER.unpack_from(payload.payload)[5]
    result = np.zeros((payload.row_count, STATE_WIDTH), dtype="<f4")
    selected = desc[desc["mode"] != MODE_ZERO]
    if not len(selected):
        return result
    raw = np.frombuffer(payload.payload, dtype=np.uint8)
    lanes = np.arange(qtile, dtype=np.uint64)[None, :]
    counts = selected["count"].astype(np.uint64)
    valid = lanes < counts[:, None]
    sparse = selected["mode"] == MODE_SPARSE_INT8
    active = valid.copy()
    if np.any(sparse):
        bitmap, _ = _bitmap_matrix(raw, data_start, selected[sparse], qtile)
        active[sparse] = valid[sparse] & np.unpackbits(bitmap, axis=1, bitorder="little").astype(bool)
    offsets = selected["offset"].astype(np.uint64)[:, None]
    prefix = np.cumsum(active, axis=1, dtype=np.uint64)
    code_offsets = np.where(sparse[:, None], (counts[:, None] + 7) // 8 + prefix - 1, lanes)
    indices = np.where(active, data_start + offsets + code_offsets, 0)
    codes = raw[indices.astype(np.intp)]
    with np.errstate(all="ignore"):
        values = profile.tables[selected["kind"][:, None], selected["group"][:, None], codes] * selected["scale"][:, None]
    logical = selected["logical"].astype(np.uint64)[:, None] + lanes
    widths = _WIDTHS[selected["group"]][:, None]
    columns = selected["kind"].astype(np.uint64)[:, None] * 59 + _BASES[selected["group"]][:, None] + logical % widths
    result[(logical // widths)[active].astype(np.intp), columns[active].astype(np.intp)] = values[active]
    return result


def decode_fixed(payload, device=None):
    import torch
    return torch.from_numpy(decode_fixed_numpy(payload)).to(device=device or "cpu")
