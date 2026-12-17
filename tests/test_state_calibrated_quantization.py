"""Read-only v2 compatibility; historical writers live in test helpers."""
import dataclasses
import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from storage import state_quantization as legacy
from tests.helpers import legacy_state_quantization_reference as legacy_reference
from storage.state_calibrated_quantization import (
    CODEC_CALIBRATED, DESCRIPTOR, HEADER, PREFIX_SIZE, LUT_BYTES,
    MODE_ZERO, MODE_DENSE_INT8, MODE_FP16, MODE_FP32, MODE_SPARSE_INT8, FLOAT32_TINY,
    profile_from_tables, decode_calibrated_numpy, parse_calibrated,
)
from tests.helpers.legacy_calibrated_quantization_reference import (
    load_profile, get_profile, encode_calibrated_numpy, _nearest_codes,
)


def make_profile():
    m = np.concatenate((-np.geomspace(1, 1e-8, 127), [0], np.geomspace(1e-8, 1, 128))).astype(np.float32)
    v = np.concatenate(([0], np.geomspace(1e-20, 1, 255))).astype(np.float32)
    return profile_from_tables(np.asarray([[m] * 6, [v] * 6]))


def constant_sparse_state():
    state = np.zeros((8, 118), dtype=np.float32)
    state[0, :59] = 1e-9
    state[0, 59:] = 1e-18
    return state


def torch_reference(state, profile, qtile=512, device='cpu'):
    source = torch.as_tensor(state, dtype=torch.float32, device=device)
    restored = torch.empty_like(source)
    column = 0
    for group, width in enumerate((3, 1, 3, 4, 3, 45)):
        for kind in (0, 1):
            start = kind*59+column
            values = source[:, start:start+width].contiguous().reshape(-1)
            padded = torch.zeros(((values.numel()+qtile-1)//qtile)*qtile, device=device, dtype=torch.float32)
            padded[:values.numel()] = values
            tiles = padded.reshape(-1, qtile)
            scales = tiles.abs().amax(dim=1)
            normalized = tiles / torch.where(scales > 0, scales, torch.ones_like(scales))[:, None]
            table = torch.tensor(profile.tables[kind, group].copy(), device=device)
            codes = legacy_reference._nearest_code(normalized, table)
            decoded = table[codes.long()] * scales[:, None]
            restored[:, start:start+width] = decoded.reshape(-1)[:values.numel()].reshape(len(source), width)
        column += width
    return restored


def historical_fallback_payload(profile, mode, rows=2):
    descriptors, data, expected = [], bytearray(), np.empty((rows,118), dtype=np.float32)
    column = 0
    for group, width in enumerate((3,1,3,4,3,45)):
        for kind in (0,1):
            values = np.full(rows*width, -1e-4 if kind == 0 else 1e-12, dtype='<f4')
            if mode == MODE_FP16:
                raw = values.astype('<f2').tobytes()
                decoded = values.astype('<f2').astype(np.float32)
            else:
                values[0] = -np.nextafter(np.float32(0),np.float32(1)) if kind == 0 else np.nextafter(np.float32(0),np.float32(1))
                raw = values.tobytes(); decoded = values
            descriptors.append(DESCRIPTOR.pack(kind, mode, group, 0, len(values),
                int(np.count_nonzero(decoded)), len(data), len(raw), 1., 0))
            data.extend(raw)
            expected[:,kind*59+column:kind*59+column+width] = decoded.reshape(rows,width)
        column += width
    header_size = PREFIX_SIZE+12*DESCRIPTOR.size
    header = HEADER.pack(b'TIDEQST2',2,0,rows,118,512,12,rows*118*4,
        header_size,len(data),3,4,LUT_BYTES,0)
    wire = header+bytes.fromhex(profile.digest)+profile.lut_bytes+b''.join(descriptors)+data
    payload = legacy.StatePayload(CODEC_CALIBRATED, rows, rows*118*4, bytes(wire),
        qtile_size=512,codebook_id=profile.codebook_id,
        fp16_fallback_tiles=12 if mode == MODE_FP16 else 0,
        fp32_fallback_tiles=12 if mode == MODE_FP32 else 0)
    return payload, expected


class CalibratedCodecTest(unittest.TestCase):
    def setUp(self):
        self.profile = make_profile()

    def test_payload_is_self_contained_and_old_codec_remains_independent(self):
        state = constant_sparse_state()
        old_before = legacy_reference.encode_state(torch.from_numpy(state), qtile_size=8)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'profile.json'
            path.write_text(json.dumps({'schema': 1, 'tables': self.profile.tables.tolist(),
                'lut_sha256': self.profile.digest}))
            with patch.dict(os.environ, {'TIDE_STATE_CALIBRATED_CODEBOOK_PATH': str(path)}):
                selected = get_profile()
                self.assertEqual(selected.digest, self.profile.digest)
                payload = legacy_reference.encode_state(torch.from_numpy(state), quantization='int8_calibrated')
                old_after = legacy_reference.encode_state(torch.from_numpy(state), qtile_size=8)
            path.unlink()
            self.assertEqual(payload.codec, CODEC_CALIBRATED)
            self.assertEqual(old_before.payload, old_after.payload)
            legacy.validate_state_payload(payload)
            np.testing.assert_array_equal(legacy.decode_state(payload).numpy(), state)
            np.testing.assert_array_equal(legacy.decode_state(old_before).numpy(), legacy.decode_state(old_after).numpy())
        descriptors, data_start, book = parse_calibrated(payload)
        self.assertEqual(data_start, PREFIX_SIZE + 12 * DESCRIPTOR.size)
        self.assertEqual(book.digest, self.profile.digest)
        self.assertEqual(payload.sparse_tiles, 12)
        self.assertTrue(all(d[1] == MODE_SPARSE_INT8 for d in descriptors))
        self.assertEqual(len(book.lut_bytes), LUT_BYTES)

    def test_lut_and_identity_corruption_rejected(self):
        payload = encode_calibrated_numpy(constant_sparse_state(), profile=self.profile)
        raw = bytearray(payload.payload)
        raw[HEADER.size + 32 + 400] ^= 1
        with self.assertRaisesRegex(ValueError, 'SHA256'):
            parse_calibrated(dataclasses.replace(payload, payload=bytes(raw)))
        # A valid digest does not make a nonmonotone or zero-destroying table valid.
        raw = bytearray(payload.payload)
        start = HEADER.size + 32
        raw[start:start + 4] = np.float32(0).tobytes()
        raw[HEADER.size:HEADER.size + 32] = hashlib.sha256(raw[start:PREFIX_SIZE]).digest()
        with self.assertRaises(ValueError):
            parse_calibrated(dataclasses.replace(payload, payload=bytes(raw)))
        with self.assertRaisesRegex(ValueError, 'metadata'):
            parse_calibrated(dataclasses.replace(payload, codebook_id='calibrated_sha256:' + '0'*64))

    def test_profile_artifact_declared_hash_shape_and_dtype_are_verified(self):
        artifact = {'schema': 1, 'tables': self.profile.tables.tolist(),
            'table_sha256': self.profile.digest, 'table_shape': [2, 6, 256], 'table_dtype': '<f4'}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'profile.json'
            path.write_text(json.dumps(artifact))
            self.assertEqual(load_profile(path).digest, self.profile.digest)
            for field in ('digest', 'lut_sha256', 'table_sha256'):
                with self.subTest(field=field):
                    path.write_text(json.dumps(dict(artifact, **{field: '0'*64})))
                    with self.assertRaisesRegex(ValueError, 'digest mismatch'):
                        load_profile(path)
            for field, invalid in [('table_shape', [12, 256]), ('table_dtype', '>f4')]:
                with self.subTest(field=field):
                    path.write_text(json.dumps(dict(artifact, **{field: invalid})))
                    with self.assertRaisesRegex(ValueError, field + ' metadata mismatch'):
                        load_profile(path)

    def test_original_nearest_absolute_rule_includes_v_zero_and_ties(self):
        for kind in (0, 1):
            table = self.profile.tables[kind, 0]
            midpoints = ((table[:-1].astype(np.float64)+table[1:].astype(np.float64))/2).astype(np.float32)
            values = np.r_[table, midpoints, np.float32(0), np.nextafter(np.float32(0),np.float32(1))].astype(np.float32)
            codes, decoded = _nearest_codes(values, np.float32(1), table, kind=kind)
            expected = legacy_reference._nearest_code(torch.from_numpy(values),torch.tensor(table.copy()))
            np.testing.assert_array_equal(codes, expected.numpy())
            np.testing.assert_array_equal(decoded.view(np.uint32), table[expected.numpy()].view(np.uint32))
        values = np.asarray([0., self.profile.tables[1,0,1]/4, self.profile.tables[1,0,1]/2],np.float32)
        codes,_ = _nearest_codes(values,1.,self.profile.tables[1,0],kind=1)
        np.testing.assert_array_equal(codes,np.zeros(3,np.uint8))

    def test_all_finite_states_are_int8_without_error_or_subnormal_fallback(self):
        rng = np.random.default_rng(493)
        state = np.empty((19,118),np.float32)
        state[:,:59] = (10.**rng.uniform(-44,0,(19,59)))*rng.choice([-1.,1.],(19,59))
        state[:,59:] = 10.**rng.uniform(-44,0,(19,59))
        state[::3] = 0
        payload = encode_calibrated_numpy(state,profile=self.profile)
        descriptors,_,_ = parse_calibrated(payload)
        self.assertLessEqual(set(d[1]for d in descriptors),{0,1,2})
        self.assertEqual((payload.fp16_fallback_tiles,payload.fp32_fallback_tiles),(0,0))
        restored = decode_calibrated_numpy(payload)
        expected = torch_reference(state,self.profile).numpy()
        np.testing.assert_array_equal(restored.view(np.uint32),expected.view(np.uint32))
        self.assertTrue(np.any((state[:,59:] > 0)&(restored[:,59:] == 0)))

    def test_sparse_source_nonzeros_may_quantize_to_zero(self):
        state = np.zeros((8,118),np.float32)
        state[0,3],state[0,62] = 1.,1.
        state[1,3],state[1,62] = -1e-30,1e-40
        payload=encode_calibrated_numpy(state,profile=self.profile)
        descriptors,_,_=parse_calibrated(payload)
        pair=[d for d in descriptors if d[2]==1]
        self.assertTrue(all(d[1]==MODE_SPARSE_INT8 and d[5]==2 for d in pair))
        restored=decode_calibrated_numpy(payload)
        self.assertEqual(restored[1,3],0.)
        self.assertEqual(restored[1,62],0.)
        self.assertEqual((payload.fp16_fallback_tiles,payload.fp32_fallback_tiles),(0,0))

    def test_subnormal_lut_and_reconstruction_are_not_filtered(self):
        tiny=np.float32(FLOAT32_TINY)
        tables=self.profile.tables.copy()
        tables[1,1,1]=np.float32(1e-44)
        profile=profile_from_tables(tables)
        state=np.zeros((2,118),np.float32)
        state[:,62]=[np.float32(1e-6),np.float32(1e38)]
        payload=encode_calibrated_numpy(state,profile=profile)
        np.testing.assert_array_equal(decode_calibrated_numpy(payload).view(np.uint32),
            torch_reference(state,profile).numpy().view(np.uint32))
        self.assertEqual(payload.fp32_fallback_tiles,0)
        tables=self.profile.tables.copy()
        for kind in (0,1):
            i=int(np.searchsorted(tables[kind,1],np.float32(.499)))
            tables[kind,1,i]=np.float32(.499)
        profile=profile_from_tables(tables)
        for kind in (0,1):
            state=np.zeros((2,118),np.float32)
            state[:,kind*59+3]=[tiny,np.float32(2)*tiny]
            payload=encode_calibrated_numpy(state,profile=profile)
            restored=decode_calibrated_numpy(payload)
            self.assertGreater(restored[0,kind*59+3],0)
            self.assertLess(restored[0,kind*59+3],tiny)
            self.assertEqual(payload.fp32_fallback_tiles,0)

    def test_historical_fp16_and_fp32_payloads_remain_decodable(self):
        for mode in (MODE_FP16,MODE_FP32):
            payload,expected=historical_fallback_payload(self.profile,mode)
            np.testing.assert_array_equal(decode_calibrated_numpy(payload).view(np.uint32),expected.view(np.uint32))
            legacy.validate_state_payload(payload)

    def test_sparse_bitmap_is_validated_but_zero_codes_are_allowed(self):
        payload=encode_calibrated_numpy(constant_sparse_state(),profile=self.profile)
        descriptors,start,_=parse_calibrated(payload)
        d=next(d for d in descriptors if d[0]==1)
        raw=bytearray(payload.payload)
        raw[start+d[6]+(d[4]+7)//8]=0
        zeroed=dataclasses.replace(payload,payload=bytes(raw))
        parse_calibrated(zeroed)
        self.assertEqual(decode_calibrated_numpy(zeroed)[0,59],0.)
        state=np.zeros((3,118),np.float32)
        state[0,:59],state[0,59:]=1e-9,1e-18
        payload=encode_calibrated_numpy(state,profile=self.profile)
        descriptors,start,_=parse_calibrated(payload)
        d=next(d for d in descriptors if d[1]==MODE_SPARSE_INT8 and d[4]%8)
        raw=bytearray(payload.payload);raw[start+d[6]+(d[4]+7)//8-1]|=0x80
        with self.assertRaisesRegex(ValueError,'bitmap'):
            parse_calibrated(dataclasses.replace(payload,payload=bytes(raw)))

    def test_invalid_state_is_rejected_instead_of_precision_fallback(self):
        for column,value in ((0,np.nan),(0,np.inf),(60,-np.inf),(60,-1.)):
            state=np.zeros((7,118),np.float32);state[2,column]=value
            with self.subTest(column=column,value=value),self.assertRaisesRegex(ValueError,'finite values and non-negative V'):
                encode_calibrated_numpy(state,profile=self.profile,qtile_size=5)
        with patch.dict(os.environ,{},clear=False):
            os.environ.pop('TIDE_STATE_CALIBRATED_CODEBOOK_PATH',None)
            with self.assertRaisesRegex(ValueError,'TIDE_STATE_CALIBRATED_CODEBOOK_PATH'):
                get_profile()

    def test_tail_tiles_match_original_torch_quantizer(self):
        rng=np.random.default_rng(758)
        state=np.zeros((7,118),np.float32)
        state[:,:59]=rng.normal(size=(7,59))*1e-8
        state[:,59:]=rng.uniform(size=(7,59))*1e-14
        state[::3]=0
        payload=encode_calibrated_numpy(state,profile=self.profile,qtile_size=5)
        expected=torch_reference(state,self.profile,qtile=5).numpy()
        np.testing.assert_array_equal(decode_calibrated_numpy(payload).view(np.uint32),expected.view(np.uint32))



if __name__=='__main__':unittest.main()
