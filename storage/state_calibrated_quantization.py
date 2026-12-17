"""Read-only compatibility for historical self-contained calibrated v2 payloads.

New state writes use the fixed INT8 codec; external profile selection and
experimental encoders live only in archived test fixtures.
"""

from __future__ import annotations


import hashlib


import math


import struct


from dataclasses import dataclass


import numpy as np


CODEC_CALIBRATED = "calibrated_int8_v1"


MAGIC = b"TIDEQST2"


PAYLOAD_VERSION = 2


SIGNED_CODEBOOK_TAG = 3


POSITIVE_CODEBOOK_TAG = 4


HEADER = struct.Struct("<8sHHIHHIIIIHHII")


DESCRIPTOR = struct.Struct("<BBHIIIIIfI")


STATE_WIDTH = 118


DEFAULT_QTILE_SIZE = 512


WIDTHS = (3, 1, 3, 4, 3, 45)


LUT_BYTES = 2 * 6 * 256 * 4


LUT_DIGEST_SIZE = 32


PREFIX_SIZE = HEADER.size + LUT_DIGEST_SIZE + LUT_BYTES


KIND_M, KIND_V = 0, 1


MODE_ZERO, MODE_DENSE_INT8, MODE_SPARSE_INT8, MODE_FP16, MODE_FP32 = range(5)


FLOAT32_TINY = float(np.finfo(np.float32).tiny)


def _has_subnormal(values):
    values = np.asarray(values, dtype=np.float32)
    return bool(np.any((values != 0) & (np.abs(values) < FLOAT32_TINY)))


@dataclass(frozen=True)
class CalibratedProfile:
    tables: np.ndarray
    lut_bytes: bytes
    digest: str
    codebook_id: str
    provenance: dict


def profile_from_tables(tables, *, provenance=None):
    with np.errstate(over="ignore", invalid="ignore"):
        array = np.array(tables, dtype="<f4", order="C", copy=True)
    if array.shape != (2, 6, 256):
        raise ValueError("calibrated tables must have shape (2,6,256)")
    if not np.isfinite(array).all() or not (np.diff(array, axis=-1) > 0).all():
        raise ValueError("calibrated tables must be finite and strictly increasing")
    if not ((array == 0).sum(axis=-1) == 1).all():
        raise ValueError("each calibrated table requires exactly one exact zero")
    if (not (array[0, :, 0] < 0).all() or not (array[0, :, -1] > 0).all()
            or np.any(np.abs(array[0]) > 1)):
        raise ValueError("M calibrated tables require both signs within [-1,1]")
    if (not (array[1, :, 0] == 0).all() or not (array[1, :, 1:] > 0).all()
            or not (array[1, :, -1] == 1).all()):
        raise ValueError("V calibrated tables require code0=0 and codes1..255 in (0,1]")
    # Canonicalize zero's sign; it has one semantic wire representation.
    array[array == 0] = np.float32(0)
    raw = array.tobytes(order="C")
    digest = hashlib.sha256(raw).hexdigest()
    array.flags.writeable = False
    return CalibratedProfile(array, raw, digest, "calibrated_sha256:" + digest,
                             dict(provenance or {}))


def parse_calibrated(payload):
    """Validate the complete self-contained format; return descriptors/start/LUT."""
    if getattr(payload, "codec", None) != CODEC_CALIBRATED:
        raise ValueError("expected calibrated state payload codec")
    rows, raw_size, data = payload.row_count, payload.raw_size, payload.payload
    if not isinstance(data, bytes) or rows <= 0 or raw_size != rows * STATE_WIDTH * 4:
        raise ValueError("invalid calibrated state shape/raw size/bytes")
    if len(data) < PREFIX_SIZE:
        raise ValueError("calibrated payload is shorter than header and LUT")
    (magic, version, flags, wire_rows, width, qtile, tile_count, wire_raw,
     header_size, data_size, m_tag, v_tag, lut_size, reserved) = HEADER.unpack_from(data)
    if (magic != MAGIC or version != PAYLOAD_VERSION or flags != 0
            or m_tag != SIGNED_CODEBOOK_TAG or v_tag != POSITIVE_CODEBOOK_TAG
            or lut_size != LUT_BYTES or reserved != 0):
        raise ValueError("unsupported calibrated state header/version/codebook tags")
    if (wire_rows != rows or width != STATE_WIDTH or wire_raw != raw_size
            or not 1 <= qtile <= 65535 or tile_count <= 0):
        raise ValueError("calibrated state shape/tile metadata mismatch")
    if tile_count != 2 * sum((rows * w + qtile - 1) // qtile for w in WIDTHS):
        raise ValueError("calibrated tile count does not match component layout")
    if getattr(payload, "qtile_size", 0) and payload.qtile_size != qtile:
        raise ValueError("calibrated state tile-size metadata mismatch")
    if header_size != PREFIX_SIZE + tile_count * DESCRIPTOR.size or header_size + data_size != len(data):
        raise ValueError("calibrated state header/data size mismatch")
    digest = data[HEADER.size:HEADER.size + LUT_DIGEST_SIZE]
    lut_raw = data[HEADER.size + LUT_DIGEST_SIZE:PREFIX_SIZE]
    if hashlib.sha256(lut_raw).digest() != digest:
        raise ValueError("calibrated LUT SHA256 mismatch")
    profile = profile_from_tables(np.frombuffer(lut_raw, dtype="<f4").reshape(2, 6, 256))
    if profile.lut_bytes != lut_raw:
        raise ValueError("calibrated LUT bytes are not canonical")
    if getattr(payload, "codebook_id", "") and payload.codebook_id != profile.codebook_id:
        raise ValueError("calibrated codebook metadata mismatch")
    descriptors, coverage, paired_modes, cursor = [], {}, {}, 0
    for index in range(tile_count):
        desc = DESCRIPTOR.unpack_from(data, PREFIX_SIZE + index * DESCRIPTOR.size)
        kind, mode, group, logical, count, nnz, offset, size, scale, reserved = desc
        if (kind not in (0, 1) or mode not in range(5) or group >= 6 or count <= 0
                or count > qtile or logical % qtile != 0 or reserved != 0
                or logical + count > rows * WIDTHS[group] or nnz > count):
            raise ValueError("invalid calibrated tile descriptor")
        if count != min(qtile, rows * WIDTHS[group] - logical):
            raise ValueError("calibrated tile count does not match qtile layout")
        if not math.isfinite(scale) or scale < 0 or offset != cursor or offset + size > data_size:
            raise ValueError("invalid calibrated tile scale/data bounds")
        expected = (0, count, (count + 7) // 8 + nnz, count * 2, count * 4)[mode]
        if size != expected or (mode == MODE_ZERO and (nnz != 0 or scale != 0)):
            raise ValueError("calibrated tile byte length/zero metadata mismatch")
        if mode in (MODE_DENSE_INT8, MODE_SPARSE_INT8) and scale <= 0:
            raise ValueError("calibrated INT8 tile scale must be positive")
        raw = data[header_size + offset:header_size + offset + size]
        if mode == MODE_SPARSE_INT8:
            bitmap_bytes = (count + 7) // 8
            bitmap = np.frombuffer(raw[:bitmap_bytes], dtype=np.uint8)
            mask = np.unpackbits(bitmap, bitorder="little")
            if np.any(mask[count:]) or int(mask[:count].sum()) != nnz:
                raise ValueError("calibrated sparse bitmap/nonzero metadata mismatch")
            codes = np.frombuffer(raw[bitmap_bytes:], dtype=np.uint8)
            with np.errstate(all="ignore"):
                decoded = profile.tables[kind, group, codes] * np.float32(scale)
            # nnz describes source nonzeros / sparse bitmap population. Pure
            # nearest-INT8 quantization may map some of those values to zero.
            if not np.isfinite(decoded).all():
                raise ValueError("calibrated sparse code must decode as finite")
        elif mode == MODE_DENSE_INT8:
            codes = np.frombuffer(raw, dtype=np.uint8)
            with np.errstate(all="ignore"):
                decoded = profile.tables[kind, group, codes] * np.float32(scale)
            if np.count_nonzero(decoded) > nnz or not np.isfinite(decoded).all():
                raise ValueError("calibrated dense code/nonzero metadata mismatch")
        elif mode in (MODE_FP16, MODE_FP32):
            values = np.frombuffer(raw, dtype="<f2" if mode == MODE_FP16 else "<f4")
            if np.count_nonzero(values) != nnz:
                raise ValueError("calibrated fallback/nonzero metadata mismatch")
            if mode == MODE_FP16 and _has_subnormal(values):
                raise ValueError("calibrated FP16 subnormal reconstruction requires FP32")
        coverage.setdefault((kind, group), []).append((logical, logical + count))
        paired_modes[(kind, group, logical)] = mode
        descriptors.append(desc)
        cursor += size
    if cursor != data_size:
        raise ValueError("calibrated data section has uncovered bytes")
    for kind in (0, 1):
        for group, width in enumerate(WIDTHS):
            end = 0
            for start, stop in sorted(coverage.get((kind, group), [])):
                if start != end:
                    raise ValueError("calibrated tiles have a gap or overlap")
                end = stop
            if end != rows * width:
                raise ValueError("calibrated tiles do not cover every state scalar")
    for group, width in enumerate(WIDTHS):
        for logical in range(0, rows * width, qtile):
            m_mode, v_mode = (paired_modes[(kind, group, logical)] for kind in (0, 1))
            # Sparse/dense storage is per moment, while fallback precision is paired.
            classes = [MODE_DENSE_INT8 if mode == MODE_SPARSE_INT8 else mode
                       for mode in (m_mode, v_mode)]
            if MODE_ZERO not in classes and classes[0] != classes[1]:
                raise ValueError("calibrated M/V fallback precision must be paired")
    return descriptors, header_size, profile


def validate_calibrated(payload):
    parse_calibrated(payload)


def decode_calibrated_numpy(payload):
    descriptors, start, profile = parse_calibrated(payload)
    result = np.zeros((payload.row_count, STATE_WIDTH), dtype="<f4")
    bases = np.cumsum((0,) + WIDTHS[:-1])
    for kind, mode, group, logical, count, nnz, offset, size, scale, _ in descriptors:
        if mode == MODE_ZERO:
            continue
        raw = payload.payload[start + offset:start + offset + size]
        if mode == MODE_DENSE_INT8:
            values = profile.tables[kind, group, np.frombuffer(raw, dtype=np.uint8)] * np.float32(scale)
        elif mode == MODE_SPARSE_INT8:
            nbitmap = (count + 7) // 8
            mask = np.unpackbits(np.frombuffer(raw[:nbitmap], dtype=np.uint8), bitorder="little")[:count].astype(bool)
            values = np.zeros(count, dtype=np.float32)
            values[mask] = profile.tables[kind, group, np.frombuffer(raw[nbitmap:], dtype=np.uint8)] * np.float32(scale)
        elif mode == MODE_FP16:
            values = np.frombuffer(raw, dtype="<f2").astype(np.float32)
        else:
            values = np.frombuffer(raw, dtype="<f4")
        linear = np.arange(logical, logical + count)
        result[linear // WIDTHS[group], kind * 59 + bases[group] + linear % WIDTHS[group]] = values
    return result


def decode_calibrated(payload, device=None):
    import torch
    return torch.from_numpy(decode_calibrated_numpy(payload)).to(device=device or "cpu")
