"""Fixed-codebook native batches and compatibility with immutable old payloads."""
import dataclasses
import os
import unittest

import numpy as np
import torch

from storage import state_dequantization_triton_batch as decoder_backend
from storage import state_quantization_triton_batch as encoder_backend
from storage.state_fixed_codebook import get_device_codebook, get_fixed_profile
from storage.state_fixed_quantization import encode_fixed, parse_fixed
from storage.state_quantization import HEADER, DESCRIPTOR, StatePayload, _WIDTHS, decode_state
from tests.test_state_fixed_quantization import original_torch_reference, state_fixture
from tests.helpers.legacy_state_quantization_reference import encode_state as encode_legacy
from tests.helpers.legacy_calibrated_quantization_reference import encode_calibrated, profile_from_tables


def historical_fallback_payload(mode, profile, rows=2):
    """An independent static v2 fixture; never call a production old writer."""
    descriptors, data = [], bytearray()
    expected = np.empty((rows, 118), np.float32)
    column = 0
    for kind in (0, 1):
        column = kind * 59
        for group, width in enumerate(_WIDTHS):
            values = np.full(rows * width, -1e-4 if kind == 0 else 1e-12, dtype='<f4')
            if mode == 3:
                values = values.astype('<f2')
                restored = values.astype(np.float32)
            else:
                values[0] = np.nextafter(np.float32(0), np.float32(1)) * (-1 if kind == 0 else 1)
                restored = values
            raw = values.tobytes()
            descriptors.append(DESCRIPTOR.pack(kind, mode, group, 0, len(values),
                int(np.count_nonzero(restored)), len(data), len(raw), 1., 0))
            data.extend(raw)
            expected[:, column:column + width] = restored.reshape(rows, width)
            column += width
    prefix = 48 + 32 + len(profile.lut_bytes)
    start = prefix + len(descriptors) * 32
    header = HEADER.pack(b'TIDEQST2', 2, 0, rows, 118, 512, len(descriptors), rows * 118 * 4,
                         start, len(data), 3, 4, len(profile.lut_bytes), 0)
    wire = header + bytes.fromhex(profile.digest) + profile.lut_bytes + b''.join(descriptors) + data
    payload = StatePayload('calibrated_int8_v1', rows, rows * 118 * 4, bytes(wire),
        qtile_size=512, codebook_id=profile.codebook_id,
        fp16_fallback_tiles=len(descriptors) if mode == 3 else 0,
        fp32_fallback_tiles=len(descriptors) if mode == 4 else 0)
    return payload, torch.from_numpy(expected)


class FixedPreparedContract(unittest.TestCase):
    def test_old_v1_v2_and_fixed_v3_are_prepared(self):
        state = torch.from_numpy(state_fixture(19))
        old_profile = profile_from_tables(get_fixed_profile().tables)
        payloads = [encode_legacy(state, quantization='int8_dynamic'),
                    encode_calibrated(state, profile=old_profile), encode_fixed(state)]
        prepareds = [decoder_backend.prepare_payload(p) for p in payloads]
        self.assertTrue(all(p.supported for p in prepareds))
        self.assertEqual([p.descriptor_start for p in prepareds], [48, 12368, 80])
        self.assertEqual([p.lut_offset for p in prepareds], [0, 80, 0])
        self.assertEqual(prepareds[-1].codebook_kind, 2)
        for p in prepareds:
            self.assertFalse(p.descriptors.flags.writeable)

    def test_old_historical_fallback_modes_remain_readable(self):
        profile = profile_from_tables(get_fixed_profile().tables)
        for mode in (3, 4):
            payload, expected = historical_fallback_payload(mode, profile)
            self.assertTrue(decoder_backend.prepare_payload(payload).supported)
            actual = decode_state(payload)
            self.assertTrue(torch.equal(actual.view(torch.int32), expected.view(torch.int32)))

    def test_invalid_gpu_sidecar_fails_before_payload_d2h(self):
        from types import SimpleNamespace
        side = torch.zeros((2, 8), dtype=torch.int32); side[0, 6] = -12
        encoder = SimpleNamespace(max_batch_size=1, _failure=None)
        slot = SimpleNamespace(side_host=side)
        ready = SimpleNamespace(synchronize=lambda: None)
        pending = encoder_backend.PendingBatch(encoder, slot, (), (1,), ready)
        with self.assertRaisesRegex(ValueError, 'finite values and non-negative V'):
            pending.finish()
        self.assertEqual(pending.payload_d2h_bytes, 0)
        self.assertIsInstance(encoder._failure, ValueError)


HAS_CUDA = torch.cuda.is_available() and encoder_backend.triton is not None


@unittest.skipUnless(HAS_CUDA, 'requires CUDA and Triton')
class FixedNativeBatch(unittest.TestCase):
    def assert_native(self, source, device='cuda:0'):
        state = torch.as_tensor(source, dtype=torch.float32, device=device)
        reference = original_torch_reference(state, device)
        payload = encoder_backend.encode_flat_state(state)
        prepared = decoder_backend.prepare_payload(payload)
        self.assertTrue(prepared.supported)
        self.assertLessEqual(set(prepared.descriptors['mode']), {0, 1, 2})
        self.assertEqual((payload.fp16_fallback_tiles, payload.fp32_fallback_tiles), (0, 0))
        self.assertEqual(payload.payload, encode_fixed(state.cpu()).payload)
        decoder = decoder_backend.BatchStateDecoder(device)
        upload = decoder.stage([prepared])
        buffers = [torch.full((len(state), width), -777., device=device) for _ in (0, 1) for width in _WIDTHS]
        decoder.restore(upload, [0], buffers, len(state)).finish()
        actual = torch.cat(buffers, dim=1)
        self.assertTrue(torch.equal(actual.view(torch.int32), reference.view(torch.int32)))
        decoder.drain()
        return payload

    def test_fixed_rule_on_tails_and_subnormal_sources(self):
        for rows in (1, 7, 19, 513):
            state = state_fixture(rows)
            state[-1, 3], state[-1, 62] = -1e-35, 1e-40
            self.assert_native(state)

    def test_lut_boundaries_next_to_signed_zero_tiles_preserve_exact_bytes(self):
        rows=1025
        source=np.zeros((rows,118),dtype=np.float32)
        for kind in (0,1):
            column=kind*59
            for group,width in enumerate(_WIDTHS):
                table=get_fixed_profile().tables[kind,group]
                middle=np.asarray(table[:-1]/np.float32(2)+table[1:]/np.float32(2),dtype=np.float32)
                probes=np.concatenate((np.array([0.,-0.],np.float32),middle,
                    np.nextafter(middle,np.float32(-np.inf)),
                    np.nextafter(middle,np.float32(np.inf))))
                values=np.zeros(rows*width,dtype=np.float32)
                for tile,start in enumerate(range(0,len(values),512)):
                    count=min(512,len(values)-start)
                    if tile%3==0:
                        values[start:start+count:2]=np.float32(-0.)
                    else:
                        values[start:start+count]=np.resize(probes,count)
                        values[start]=np.float32(-1. if kind==0 else 1.)
                source[:,column:column+width]=values.reshape(rows,width)
                column+=width
        self.assert_native(source)

    def test_subnormal_sources_and_scales_use_non_ftz_normalization(self):
        state = state_fixture(19)
        subnormals = np.arange(1, 20, dtype=np.uint32).view(np.float32)
        state[:, 3], state[:, 62] = -subnormals, subnormals
        state[1, 11:14] = [5.050139535580208e-41, -6.24278465856706e-41, 1e-40]
        state[1, 14:59] = -6.24278465856706e-41
        self.assert_native(state)

    def test_optional_real_state_blocks(self):
        source = os.environ.get('TIDE_TEST_FIXED_SAMPLES') or os.environ.get('TIDE_TEST_CALIBRATED_SAMPLES')
        if not source:
            self.skipTest('no bounded real-state sample supplied')
        with np.load(source, allow_pickle=False) as archive:
            blocks = archive['state']
            if blocks.ndim == 2:
                blocks = blocks[None]
            self.assertLessEqual(len(blocks), 8)
            for index, state in enumerate(blocks):
                with self.subTest(block=index):
                    self.assert_native(np.asarray(state, dtype=np.float32))

    def test_shared_codebook_cache_and_cross_device(self):
        if torch.cuda.device_count() < 2:
            self.skipTest('two CUDA devices required')
        for index in (0, 1):
            device = f'cuda:{index}'
            books, ready = get_device_codebook(device)
            same, same_ready = get_device_codebook(torch.device(device))
            self.assertIs(books, same); self.assertIs(ready, same_ready)
            decoder = decoder_backend.BatchStateDecoder(device)
            self.assertIs(decoder._fixed_books, books)
            self.assertEqual(books.device, torch.device(device))
            decoder.drain()
            self.assert_native(state_fixture(19), device)

    def test_eight_dense_max_blocks_exact_bytes_and_restore(self):
        states = [state_fixture(4096, False) * np.float32(1 + index / 8) for index in range(8)]
        stagings = []
        for source in states:
            gpu = torch.from_numpy(source).cuda()
            views = []
            for kind in (0, 1):
                column = kind * 59
                for width in _WIDTHS:
                    views.append(gpu[:, column:column + width]); column += width
            stagings.append(encoder_backend.snapshot_group_major(views, len(gpu)))
        encoder = encoder_backend.BatchStateEncoder('cuda', max_batch_size=8, max_inflight=2)
        pending = encoder.submit(stagings, [4096] * 8)
        payloads = pending.finish()
        self.assertEqual(pending.dispatch_count, 3)
        expected_bytes = 80 + 944 * 32 + 4096 * 118
        self.assertEqual(pending.payload_d2h_bytes, 8 * expected_bytes)
        self.assertEqual(pending.sidecar_d2h_bytes, 288)
        for payload, source in zip(payloads, states):
            self.assertEqual(len(payload.payload), expected_bytes)
            self.assertEqual(payload.payload, encode_fixed(source).payload)
        decoder = decoder_backend.BatchStateDecoder('cuda')
        prepared = [decoder.prepare(p) for p in payloads]
        upload = decoder.stage(prepared)
        buffers = [torch.zeros((8 * 4096, width), device='cuda') for _ in (0, 1) for width in _WIDTHS]
        decoder.restore(upload, list(range(8)), buffers, 4096).finish()
        actual = torch.cat(buffers, dim=1).cpu()
        expected = torch.cat([decode_state(p) for p in payloads], dim=0)
        self.assertTrue(torch.equal(actual.view(torch.int32), expected.view(torch.int32)))
        decoder.drain()

    def test_mixed_v1_v2_multilut_historical_modes_and_fixed_v3(self):
        profile = profile_from_tables(get_fixed_profile().tables)
        altered = get_fixed_profile().tables.copy()
        altered[0] = np.sign(altered[0]) * np.abs(altered[0]) ** np.float32(.95)
        altered[1] = altered[1] ** np.float32(.95)
        other = profile_from_tables(altered)
        payloads = [encode_legacy(torch.from_numpy(state_fixture(5)), quantization='int8_dynamic'),
                    encode_calibrated(state_fixture(19), profile=profile),
                    encode_calibrated(state_fixture(23), profile=other),
                    historical_fallback_payload(3, profile)[0],
                    historical_fallback_payload(4, other)[0],
                    encoder_backend.encode_flat_state(torch.from_numpy(state_fixture(17)).cuda())]
        prepared = [decoder_backend.prepare_payload(p) for p in payloads]
        expected = [decode_state(p) for p in payloads]
        decoder = decoder_backend.BatchStateDecoder('cuda')
        upload = decoder.stage(prepared)
        block_size = 32
        buffers = [torch.full((len(payloads) * block_size, width), -777., device='cuda')
                   for _ in (0, 1) for width in _WIDTHS]
        decoder.restore(upload, list(range(len(payloads))), buffers, block_size).finish()
        for slot, reference in enumerate(expected):
            column = 0
            for i, buffer in enumerate(buffers):
                width = _WIDTHS[i % 6]
                actual = buffer[slot * block_size:slot * block_size + len(reference)].cpu()
                self.assertTrue(torch.equal(actual.view(torch.int32), reference[:, column:column + width].contiguous().view(torch.int32)))
                self.assertTrue(torch.all(buffer[slot * block_size + len(reference):(slot + 1) * block_size] == -777.))
                column += width
        decoder.drain()

    def test_two_inflight_batches_and_heterogeneous_tail_workspace_reuse(self):
        def snapshot(source):
            gpu = torch.from_numpy(source).cuda()
            views = []
            for kind in (0, 1):
                column = kind * 59
                for width in _WIDTHS:
                    views.append(gpu[:, column:column + width]); column += width
            return encoder_backend.snapshot_group_major(views, len(gpu))
        sources = [state_fixture(rows) for rows in (19, 7, 513)]
        stagings = [snapshot(source) for source in sources]
        encoder = encoder_backend.BatchStateEncoder('cuda', max_batch_size=8, max_inflight=2)
        first = encoder.submit(stagings[:2], [19, 7])
        second = encoder.submit(stagings[2:], [513])
        with self.assertRaisesRegex(RuntimeError, 'in flight'):
            encoder.submit(stagings[:1], [19])
        second_payloads = second.finish()
        third = encoder.submit(stagings[1:2], [7])
        first_payloads = first.finish()
        third_payloads = third.finish()
        for payload, source in zip(first_payloads + second_payloads + third_payloads,
                                   sources[:2] + sources[2:] + sources[1:2]):
            self.assertEqual(payload.payload, encode_fixed(source).payload)

    def test_invalid_input_explicit_error_without_fallback(self):
        for column, value in ((0, float('nan')), (0, float('inf')), (62, -1.)):
            source = state_fixture(7); source[1, column] = value
            gpu = torch.from_numpy(source).cuda()
            views = []
            for kind in (0, 1):
                start = kind * 59
                for width in _WIDTHS:
                    views.append(gpu[:, start:start + width]); start += width
            snapshot = encoder_backend.snapshot_group_major(views, len(gpu))
            encoder = encoder_backend.BatchStateEncoder('cuda', max_batch_size=1, max_inflight=1)
            pending = encoder.submit([snapshot], [len(gpu)])
            with self.subTest(column=column, value=value), self.assertRaisesRegex(ValueError, 'finite values and non-negative V'):
                pending.finish()
            self.assertIsInstance(encoder._failure, ValueError)


if __name__ == '__main__':
    unittest.main()
