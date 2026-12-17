"""Test-only archived calibrated writer/loader for v2 reader fixtures.

No production module may depend on this experimental artifact selector.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import struct
import threading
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


from storage.state_calibrated_quantization import CalibratedProfile


@dataclass(frozen=True)
class NumpyCalibratedPayload:
    """Offline result with the same wire fields as the runtime StatePayload."""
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
    def compressed_size(self):
        return len(self.payload)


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


_profiles = {}
_profile_lock = threading.RLock()


def load_profile(path):
    path = Path(path).expanduser().resolve(strict=True)
    raw = path.read_bytes()
    artifact_digest = hashlib.sha256(raw).hexdigest()
    key = (str(path), artifact_digest)
    with _profile_lock:
        existing = _profiles.get(key)
        if existing is not None:
            return existing
    artifact = json.loads(raw)
    if not isinstance(artifact, dict) or artifact.get("schema") != 1 or "tables" not in artifact:
        raise ValueError("calibrated profile artifact requires schema=1 and tables")
    profile = profile_from_tables(artifact["tables"], provenance={
        k: v for k, v in artifact.items() if k != "tables"})
    for field in ("digest", "lut_sha256", "table_sha256"):
        if field in artifact and artifact[field] != profile.digest:
            raise ValueError("calibrated profile LUT digest mismatch")
    if "table_shape" in artifact and artifact["table_shape"] != [2, 6, 256]:
        raise ValueError("calibrated profile table_shape metadata mismatch")
    if "table_dtype" in artifact and artifact["table_dtype"] != "<f4":
        raise ValueError("calibrated profile table_dtype metadata mismatch")
    if artifact.get("codebook_id", profile.codebook_id) != profile.codebook_id:
        raise ValueError("calibrated profile codebook identity mismatch")
    with _profile_lock:
        _profiles[key] = profile
    return profile


def get_profile():
    path = os.environ.get("TIDE_STATE_CALIBRATED_CODEBOOK_PATH")
    if not path:
        raise ValueError("int8_calibrated requires TIDE_STATE_CALIBRATED_CODEBOOK_PATH")
    return load_profile(path)


def _nearest_codes(original, scale, table, *, kind):
    with np.errstate(all="ignore"):
        normalized = np.asarray(original / np.float32(scale if scale > 0 else 1), dtype=np.float32)
        normalized = np.clip(normalized, table[0], table[-1])
        right = np.searchsorted(table, normalized, side="left").clip(0, 255)
        left = (right - 1).clip(0, 255)
        # Match the original dynamic quantizer for both moments. In
        # particular, the zero entry competes with every nonzero V value.
        right_error = np.abs(table[right] - normalized)
        left_error = np.abs(table[left] - normalized)
        codes = np.where(left_error <= right_error, left, right)
        codes = codes.astype(np.uint8)
        decoded = np.asarray(table[codes] * np.float32(scale), dtype=np.float32)
    return codes, decoded


def encode_calibrated_numpy(flat, *, profile=None, qtile_size=DEFAULT_QTILE_SIZE):
    """Encode one block using only original-rule INT8 lookup and zero packing.

    No error guard, paired decision, or higher-precision fallback participates.
    Nonfinite inputs and negative variances are outside this codec's domain.
    """
    profile = get_profile() if profile is None else profile
    if not isinstance(profile, CalibratedProfile):
        raise TypeError("profile must be a CalibratedProfile")
    # Do not trust a caller-constructed dataclass with tables differing from bytes.
    verified = profile_from_tables(profile.tables)
    if (verified.digest != profile.digest or verified.lut_bytes != profile.lut_bytes
            or verified.codebook_id != profile.codebook_id):
        raise ValueError("calibrated profile fields disagree")
    array = np.ascontiguousarray(flat, dtype="<f4")
    if array.ndim != 2 or array.shape[1] != STATE_WIDTH or array.shape[0] <= 0:
        raise ValueError("state must have shape (positive rows,118)")
    if not np.isfinite(array).all() or np.any(array[:, 59:] < 0):
        raise ValueError("pure INT8 state requires finite values and non-negative V")
    qtile_size = int(qtile_size)
    if not 1 <= qtile_size <= 65535:
        raise ValueError("qtile_size must be in [1,65535]")
    rows = int(array.shape[0])
    raw_size = rows * STATE_WIDTH * 4
    if raw_size > 0xFFFFFFFF:
        raise ValueError("state block raw size exceeds wire uint32 limit")
    groups = {}
    column = 0
    for group, width in enumerate(WIDTHS):
        records = {KIND_M: [], KIND_V: []}
        for kind in (KIND_M, KIND_V):
            values = array[:, kind * 59 + column:kind * 59 + column + width].reshape(-1)
            for offset in range(0, values.size, qtile_size):
                x = values[offset:offset + qtile_size]
                scale = np.float32(np.max(np.abs(x)))
                encoded, _ = _nearest_codes(x, scale, profile.tables[kind, group], kind=kind)
                count = int(x.size)
                nonzero = x != 0
                nnz = int(np.count_nonzero(nonzero))
                effective_mode = MODE_DENSE_INT8
                if nnz == 0:
                    effective_mode, data, scale = MODE_ZERO, b"", np.float32(0)
                else:
                    bitmap = np.packbits(nonzero, bitorder="little").tobytes()
                    if len(bitmap) + nnz < count:
                        effective_mode = MODE_SPARSE_INT8
                        data = bitmap + encoded[nonzero].tobytes()
                    else:
                        data = encoded.tobytes()
                records[kind].append((effective_mode, offset, count, nnz, float(scale), data))
        groups[group] = records
        column += width
    descriptors, parts, cursor = [], [], 0
    counters = {MODE_ZERO: 0, MODE_SPARSE_INT8: 0, MODE_FP16: 0, MODE_FP32: 0}
    for kind in (KIND_M, KIND_V):
        for group in range(6):
            for mode, offset, count, nnz, scale, raw in groups[group][kind]:
                descriptors.append(DESCRIPTOR.pack(kind, mode, group, offset, count, nnz,
                                                    cursor, len(raw), scale, 0))
                parts.append(raw)
                cursor += len(raw)
                if mode in counters:
                    counters[mode] += 1
    tile_count = len(descriptors)
    header_size = PREFIX_SIZE + tile_count * DESCRIPTOR.size
    header = HEADER.pack(MAGIC, PAYLOAD_VERSION, 0, rows, STATE_WIDTH, qtile_size,
        tile_count, raw_size, header_size, cursor, SIGNED_CODEBOOK_TAG,
        POSITIVE_CODEBOOK_TAG, LUT_BYTES, 0)
    wire = header + bytes.fromhex(profile.digest) + profile.lut_bytes + b"".join(descriptors) + b"".join(parts)
    return NumpyCalibratedPayload(CODEC_CALIBRATED, rows, raw_size, wire, qtile_size,
        profile.codebook_id, counters[MODE_ZERO], counters[MODE_SPARSE_INT8],
        counters[MODE_FP16], counters[MODE_FP32])


def encode_calibrated(flat, *, profile=None, qtile_size=DEFAULT_QTILE_SIZE):
    """Runtime wrapper for the CPU reference, returning shared StatePayload."""
    from storage.state_quantization import StatePayload
    if hasattr(flat, "detach"):
        if flat.device.type != "cpu":
            raise ValueError("calibrated reference encoder is CPU-only; use the native CUDA batch encoder")
        flat = flat.detach().float().contiguous().numpy()
    result = encode_calibrated_numpy(flat, profile=profile, qtile_size=qtile_size)
    return StatePayload(**vars(result))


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
