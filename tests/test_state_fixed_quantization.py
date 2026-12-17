"""Fixed INT8 wire, vectorized validation and original FP32 lookup contracts."""
import dataclasses
from contextlib import nullcontext
import hashlib
import unittest
from unittest import mock
import numpy as np
import torch

from storage.state_fixed_codebook import FIXED_DIGEST, FixedProfile, get_fixed_profile
from storage.state_fixed_quantization import (
    CODEC_FIXED, DESCRIPTOR, DESCRIPTOR_DTYPE, HEADER, MAGIC, PREFIX_SIZE,
    decode_fixed_numpy, encode_fixed, encode_fixed_numpy, parse_fixed,
)
from storage import state_fixed_quantization as fixed
from storage import state_fixed_codebook as codebook
from storage import state_dequantization_triton_batch as decoder


def state_fixture(rows, sparse=True):
    rng = np.random.default_rng(1973 + rows)
    state = np.empty((rows, 118), dtype=np.float32)
    state[:, :59] = rng.normal(size=(rows, 59)) * 1e-6
    state[:, 59:] = rng.uniform(.01, 1., size=(rows, 59)) * 1e-12
    if sparse:
        state[::3] = 0
    return state


def original_torch_reference(state, device='cpu', qtile_size=512):
    """Independent Torch original nearest rule, including FP32 underflow."""
    from tests.helpers.legacy_state_quantization_reference import _nearest_code
    source = torch.as_tensor(state, dtype=torch.float32, device=device)
    output = torch.empty_like(source)
    column = 0
    for group, width in enumerate(fixed.WIDTHS):
        for kind in (0, 1):
            start = kind * 59 + column
            values = source[:, start:start + width].contiguous().reshape(-1)
            padded = torch.zeros(((values.numel() + qtile_size - 1) // qtile_size) * qtile_size, device=device)
            padded[:values.numel()] = values
            tiles = padded.reshape(-1, qtile_size)
            scales = tiles.abs().amax(dim=1)
            normalized = tiles / torch.where(scales > 0, scales, torch.ones_like(scales))[:, None]
            table = torch.tensor(get_fixed_profile().tables[kind, group].copy(), device=device)
            codes = _nearest_code(normalized, table)
            decoded = table[codes.long()] * scales[:, None]
            output[:, start:start + width] = decoded.reshape(-1)[:values.numel()].reshape(len(source), width)
        column += width
    return output


def change_descriptor(payload, index, field, value):
    data = bytearray(payload.payload)
    descriptor = list(DESCRIPTOR.unpack_from(data, PREFIX_SIZE + index * 32))
    descriptor[field] = value
    DESCRIPTOR.pack_into(data, PREFIX_SIZE + index * 32, *descriptor)
    return dataclasses.replace(payload, payload=bytes(data))


class FixedCodebookTest(unittest.TestCase):
    def test_all_exact_threshold_boundaries_and_fp32_edges_match_original_rule(self):
        profile = get_fixed_profile()
        self.assertEqual(profile.thresholds.shape, (2, 6, 256))
        self.assertEqual(profile.thresholds.dtype, np.float32)
        self.assertEqual(profile.thresholds.nbytes, 12 * 1024)
        with self.assertRaises(ValueError):
            profile.thresholds.flags.writeable = True
        rng = np.random.default_rng(3060)
        random_values = rng.integers(0, 2**32, 50000, dtype=np.uint32).view(np.float32)
        random_values = random_values[np.isfinite(random_values)]
        edges = np.array([0, 0x80000000, 1, 0x80000001, 0x007fffff,
                          0x807fffff, 0x00800000, 0x80800000,
                          0x7f7fffff, 0xff7fffff, 0x7f800000,
                          0xff800000], dtype=np.uint32).view(np.float32)
        checked = 0
        for kind in (0, 1):
            for group in range(6):
                with self.subTest(kind=kind, group=group):
                    table = profile.tables[kind, group]
                    thresholds = profile.thresholds[kind, group]
                    self.assertTrue(np.isposinf(thresholds[-1]))
                    boundary = thresholds[:255]
                    below = np.nextafter(boundary, np.float32(-np.inf))
                    above = np.nextafter(boundary, np.float32(np.inf))
                    self.assertTrue(np.all(boundary[1:] > boundary[:-1]))
                    # Every threshold is the final FP32 value in its adjacent
                    # interval selecting the left code, including rounded ties.
                    self.assertTrue(np.all(np.abs(table[:-1] - boundary)
                                           <= np.abs(table[1:] - boundary)))
                    self.assertTrue(np.all(np.abs(table[:-1] - above)
                                           > np.abs(table[1:] - above)))
                    np.testing.assert_array_equal(fixed._nearest_codes(boundary, 1, thresholds),
                                                  np.arange(255, dtype=np.uint8))
                    np.testing.assert_array_equal(fixed._nearest_codes(above, 1, thresholds),
                                                  np.arange(1, 256, dtype=np.uint8))
                    values = np.concatenate((boundary, below, above, edges, table, random_values))
                    for scale in (np.float32(1), np.float32(3), np.float32(1e-38), np.float32(0)):
                        with np.errstate(all='ignore'):
                            y = np.asarray(values / (scale if scale > 0 else np.float32(1)), dtype=np.float32)
                            y = np.clip(y, table[0], table[-1])
                            right = np.searchsorted(table, y, side='left').clip(0, 255)
                            left = (right - 1).clip(0, 255)
                            expected = np.where(np.abs(table[left] - y) <= np.abs(table[right] - y),
                                                left, right).astype(np.uint8)
                        np.testing.assert_array_equal(fixed._nearest_codes(values, scale, thresholds), expected)
                    checked += len(boundary)
        self.assertEqual(checked, 3060)

    def test_fixed_profile_four_argument_constructor_keeps_exact_thresholds(self):
        profile = get_fixed_profile()
        compatible = FixedProfile(profile.tables, profile.lut_bytes, profile.digest, profile.codebook_id)
        np.testing.assert_array_equal(compatible.thresholds.view(np.uint32),
                                      profile.thresholds.view(np.uint32))

    def test_device_thresholds_upload_once_per_concrete_device(self):
        host = mock.Mock()
        tensor = host.to.return_value.contiguous.return_value
        event = mock.Mock()
        with mock.patch.dict(codebook._DEVICE_THRESHOLDS, clear=True), \
                mock.patch.object(torch.cuda, 'device', return_value=nullcontext()), \
                mock.patch.object(torch.cuda, 'current_device', return_value=2), \
                mock.patch.object(torch.cuda, 'current_stream') as current_stream, \
                mock.patch.object(torch.cuda, 'Event', return_value=event) as make_event, \
                mock.patch.object(torch, 'from_numpy', return_value=host) as from_numpy:
            first = codebook.get_device_thresholds('cuda')
            self.assertIs(first, codebook.get_device_thresholds('cuda:2'))
            self.assertEqual(first, (tensor, event))
            host.to.assert_called_once_with(torch.device('cuda:2'))
            uploaded = from_numpy.call_args.args[0]
            self.assertEqual(uploaded.nbytes, 12 * 1024)
            np.testing.assert_array_equal(uploaded, get_fixed_profile().thresholds)
            make_event.assert_called_once_with()
            event.record.assert_called_once_with(current_stream.return_value)
            codebook.get_device_thresholds('cuda:3')
            self.assertEqual(from_numpy.call_count, 2)
            self.assertEqual(make_event.call_count, 2)
        with self.assertRaisesRegex(ValueError, 'CUDA'):
            codebook.get_device_thresholds('cpu')

    def test_wire_sha256_is_unchanged_from_original_nearest_rule(self):
        fixtures = (
            (19, False, 512, 'ea88e4ce1ae12742829493c215b1865eb79668b5c446d982bbc0d1a8964d1008'),
            (513, True, 512, 'df1b1d1557d7b9672a12d011ca2e1bd7d21a0ae70db25dcad663841badcf4b2e'),
            (513, True, 2048, '1d8bb34476ae5f6dac3d6110c145b897c6b1c3fdceae775020840b25bd10e7f0'),
        )
        for rows, sparse, qtile, expected in fixtures:
            with self.subTest(rows=rows, sparse=sparse, qtile=qtile):
                payload = encode_fixed_numpy(state_fixture(rows, sparse), qtile_size=qtile)
                self.assertEqual(hashlib.sha256(payload.payload).hexdigest(), expected)

    def test_exact_selected_bits_are_immutable_singleton(self):
        profile = get_fixed_profile()
        self.assertIs(profile, get_fixed_profile())
        self.assertEqual(profile.tables.shape, (2, 6, 256))
        self.assertEqual(hashlib.sha256(profile.lut_bytes).hexdigest(), FIXED_DIGEST)
        self.assertEqual(profile.tables.tobytes(), profile.lut_bytes)
        self.assertEqual(profile.codebook_id, 'fixed_sha256:' + FIXED_DIGEST)
        with self.assertRaises(ValueError):
            profile.tables.flags.writeable = True

    def test_cpu_reference_matches_original_profile_bit_for_bit(self):
        for rows in (1, 7, 19, 513):
            state = state_fixture(rows)
            state[-1, 3], state[-1, 62] = -1e-35, 1e-40
            payload = encode_fixed_numpy(state)
            actual = decode_fixed_numpy(payload)
            expected = original_torch_reference(state).numpy()
            np.testing.assert_array_equal(actual.view(np.uint32), expected.view(np.uint32))

    def test_wire_contains_only_fixed_identity_not_lut_bytes(self):
        payload = encode_fixed(np.zeros((19, 118), np.float32))
        header = HEADER.unpack_from(payload.payload)
        desc, data_start, profile = parse_fixed(payload)
        self.assertEqual((header[0], header[1], header[10:]), (MAGIC, 3, (5, 6, 0, 0)))
        self.assertEqual(header[5], 512)
        self.assertEqual(payload.codec, CODEC_FIXED)
        self.assertEqual(payload.payload[48:80], bytes.fromhex(FIXED_DIGEST))
        self.assertEqual(data_start, 80 + len(desc) * 32)
        self.assertEqual(len(payload.payload), data_start)
        self.assertIs(profile, get_fixed_profile())
        self.assertEqual((payload.fp16_fallback_tiles, payload.fp32_fallback_tiles), (0, 0))

    def test_dense_sparse_zero_tails_and_max_block(self):
        for rows in (1, 7, 19, 513, 4096):
            for sparse in (False, True):
                payload = encode_fixed(state_fixture(rows, sparse))
                desc, _, _ = parse_fixed(payload)
                self.assertLessEqual(set(desc['mode']), {0, 1, 2})
                self.assertEqual(sum(map(int, desc['count'])), rows * 118)
                self.assertEqual(decode_fixed_numpy(payload).shape, (rows, 118))
                self.assertEqual(desc.dtype, DESCRIPTOR_DTYPE)
                self.assertFalse(desc.flags.writeable)
                prepared = decoder.prepare_payload(payload)
                self.assertTrue(prepared.supported)
                self.assertEqual((prepared.descriptor_start, prepared.lut_offset, prepared.codebook_kind), (80, 0, 2))

    def test_2048_tiles_match_independent_reference_and_keep_512_default_bytes(self):
        for rows in (1, 513, 4096):
            for sparse in (False, True):
                state = state_fixture(rows, sparse)
                state[-1, 3], state[-1, 62] = -1e-35, 1e-40
                payload = encode_fixed(state, qtile_size=2048)
                desc, _, profile = parse_fixed(payload)
                self.assertEqual((payload.qtile_size, HEADER.unpack_from(payload.payload)[5]), (2048, 2048))
                self.assertIs(profile, get_fixed_profile())
                self.assertEqual(sum(map(int, desc['count'])), rows * 118)
                np.testing.assert_array_equal(
                    decode_fixed_numpy(payload).view(np.uint32),
                    original_torch_reference(state, qtile_size=2048).numpy().view(np.uint32))
                self.assertEqual(encode_fixed(state).payload,
                                 encode_fixed(state, qtile_size=512).payload)
                with self.assertRaisesRegex(ValueError, 'qtile metadata'):
                    parse_fixed(dataclasses.replace(payload, qtile_size=512))

    def test_2048_sparse_bitmap_beyond_byte64_is_validated_and_decoded(self):
        state = np.zeros((1000, 118), np.float32)
        state[500, 0], state[750, 0] = -1e-9, 3e-9
        state[500, 59], state[750, 59] = 1e-18, 2e-18
        payload = encode_fixed(state, qtile_size=2048)
        desc, start, _ = parse_fixed(payload)
        np.testing.assert_array_equal(
            decode_fixed_numpy(payload).view(np.uint32),
            original_torch_reference(state, qtile_size=2048).numpy().view(np.uint32))
        self.assertEqual((int(desc[0]['count']), int(desc[0]['mode'])), (2048, 2))
        raw = bytearray(payload.payload)
        raw[start + int(desc[0]['offset']) + 1500 // 8] ^= 1 << (1500 % 8)
        with self.assertRaisesRegex(ValueError, 'bitmap'):
            parse_fixed(dataclasses.replace(payload, payload=bytes(raw)))

    def test_all_subnormal_scale_and_source_remain_pure_int8(self):
        state = np.zeros((19, 118), np.float32)
        tiny_values = np.arange(1, 20, dtype=np.uint32).view(np.float32)
        state[:, 3], state[:, 62] = -tiny_values, tiny_values
        payload = encode_fixed(state)
        actual = decode_fixed_numpy(payload)
        expected = original_torch_reference(state).numpy()
        np.testing.assert_array_equal(actual.view(np.uint32), expected.view(np.uint32))
        self.assertGreater(np.count_nonzero(actual), 0)

    def test_parser_does_not_reconstruct_or_access_lut_values(self):
        payload = encode_fixed(state_fixture(19))
        class NoLookup:
            def __getitem__(self, key):
                raise AssertionError('CPU preparation must not decode LUT values')
        fake = dataclasses.replace(get_fixed_profile(), tables=NoLookup())
        with mock.patch.object(fixed, 'get_fixed_profile', return_value=fake):
            desc, _, returned = parse_fixed(payload)
        self.assertIs(returned, fake)
        self.assertGreater(len(desc), 0)

    def test_reordered_descriptors_keep_valid_coverage_and_data(self):
        payload = encode_fixed(state_fixture(19))
        count = HEADER.unpack_from(payload.payload)[6]
        raw = bytearray(payload.payload)
        pieces = [bytes(raw[80 + i * 32:80 + (i + 1) * 32]) for i in range(count)]
        raw[80:80 + count * 32] = b''.join(reversed(pieces))
        reversed_payload = dataclasses.replace(payload, payload=bytes(raw))
        np.testing.assert_array_equal(decode_fixed_numpy(payload).view(np.uint32),
                                      decode_fixed_numpy(reversed_payload).view(np.uint32))

    def test_dense_equal_count_skips_code_validation_and_canonical_sorts(self):
        for qtile in (512, 2048):
            payload = encode_fixed_numpy(np.ones((qtile + 3, 118), np.float32), qtile_size=qtile)
            desc, start, _ = parse_fixed(payload)
            self.assertTrue(np.all(desc['mode'] == fixed.MODE_DENSE_INT8))
            self.assertTrue(np.all(desc['nnz'] == desc['count']))
            self.assertTrue(np.any(desc['count'] == qtile))
            self.assertTrue(np.any(desc['count'] < qtile))
            # nnz is an upper bound: zero codes remain legal when nnz == count.
            raw = bytearray(payload.payload)
            for tile in desc:
                raw[start + int(tile['offset'])] = int(fixed._ZERO_CODES[tile['kind'], tile['group']])
            payload = dataclasses.replace(payload, payload=bytes(raw))
            for reverse in (False, True):
                with self.subTest(qtile=qtile, reverse=reverse):
                    raw = bytearray(payload.payload)
                    if reverse:
                        raw[PREFIX_SIZE:start] = desc[::-1].tobytes()
                    candidate = dataclasses.replace(payload, payload=bytes(raw))
                    with mock.patch.object(fixed, '_validate_partial_dense_tiles',
                                           side_effect=AssertionError('unnecessary dense scan')):
                        if reverse:
                            parse_fixed(candidate)
                        else:
                            with mock.patch.object(fixed.np, 'sort', side_effect=AssertionError('coverage sort')), \
                                    mock.patch.object(fixed.np, 'argsort', side_effect=AssertionError('offset sort')):
                                parse_fixed(candidate)

    def test_partial_dense_full_tail_contiguous_scattered_and_forged_nnz(self):
        for qtile in (512, 2048):
            payload = encode_fixed_numpy(np.ones((qtile + 3, 118), np.float32), qtile_size=qtile)
            desc, start, _ = parse_fixed(payload)
            # Group 0 has three full tiles followed by a nine-element tail.
            self.assertEqual(list(desc['count'][:4]), [qtile, qtile, qtile, 9])
            for indices in ((0, 1), (0, 2), (3,), (0, 3), (0, len(desc) // 2)):
                for reverse in (False, True):
                    for forged in (False, True):
                        with self.subTest(qtile=qtile, indices=indices, reverse=reverse, forged=forged):
                            raw = bytearray(payload.payload)
                            changed = desc.copy()
                            for index in indices:
                                tile = changed[index]
                                raw[start + int(tile['offset'])] = int(fixed._ZERO_CODES[tile['kind'], tile['group']])
                                changed['nnz'][index] = int(tile['count']) - (2 if forged else 1)
                            raw[PREFIX_SIZE:start] = (changed[::-1] if reverse else changed).tobytes()
                            candidate = dataclasses.replace(payload, payload=bytes(raw))
                            # Dense validation must never return to uint64 lane gathers.
                            with mock.patch.object(fixed.np, 'where', wraps=np.where) as where:
                                if forged:
                                    with self.assertRaisesRegex(ValueError, '^fixed dense code/nonzero metadata mismatch$'):
                                        parse_fixed(candidate)
                                else:
                                    actual, _, _ = parse_fixed(candidate)
                                    np.testing.assert_array_equal(actual, changed[::-1] if reverse else changed)
                            self.assertTrue(all(np.ndim(call.args[0]) == 1 for call in where.call_args_list))

    def test_coverage_and_data_continuity_errors_keep_exact_messages(self):
        for qtile in (512, 2048):
            payload = encode_fixed_numpy(np.ones((qtile + 3, 118), np.float32), qtile_size=qtile)
            for field, value, message in (
                    (3, qtile, 'fixed tiles have duplicate/gap/overlap coverage'),
                    (6, 1, 'fixed data section has gaps/overlaps')):
                damaged = change_descriptor(payload, 0, field, value)
                for reverse in (False, True):
                    with self.subTest(qtile=qtile, field=field, reverse=reverse):
                        raw = bytearray(damaged.payload)
                        start = HEADER.unpack_from(raw)[8]
                        if reverse:
                            tiles = np.frombuffer(raw, dtype=DESCRIPTOR_DTYPE,
                                                  count=HEADER.unpack_from(raw)[6], offset=PREFIX_SIZE)
                            raw[PREFIX_SIZE:start] = tiles[::-1].tobytes()
                        with self.assertRaises(ValueError) as caught:
                            parse_fixed(dataclasses.replace(damaged, payload=bytes(raw)))
                        self.assertEqual(str(caught.exception), message)

    def test_full_length_sparse_bitmap_fast_path_and_tail_padding(self):
        for qtile in (512, 2048):
            for rows in (qtile, qtile + 3):
                state = np.zeros((rows, 118), np.float32)
                state[::2] = 1
                payload = encode_fixed_numpy(state, qtile_size=qtile)
                desc, start, _ = parse_fixed(payload)
                raw = np.frombuffer(payload.payload, dtype=np.uint8)
                selected = desc[desc['mode'] == fixed.MODE_SPARSE_INT8]
                for full in (True, False):
                    subset = selected[(selected['count'] == qtile) if full else (selected['count'] < qtile)]
                    if not len(subset):
                        continue
                    with self.subTest(qtile=qtile, rows=rows, full=full):
                        if full:
                            with mock.patch.object(fixed.np, 'where', side_effect=AssertionError('bitmap masking')):
                                bitmap, lengths = fixed._bitmap_matrix(raw, start, subset, qtile)
                        else:
                            bitmap, lengths = fixed._bitmap_matrix(raw, start, subset, qtile)
                        for index, tile in enumerate(subset):
                            length = (int(tile['count']) + 7) // 8
                            offset = start + int(tile['offset'])
                            self.assertEqual(int(lengths[index]), length)
                            np.testing.assert_array_equal(bitmap[index, :length], raw[offset:offset + length])
                            self.assertFalse(np.any(bitmap[index, length:]))
                damaged = bytearray(payload.payload)
                tile = selected[0]
                damaged[start + int(tile['offset'])] ^= 1
                with self.assertRaisesRegex(ValueError, '^fixed sparse bitmap/nonzero metadata mismatch$'):
                    parse_fixed(dataclasses.replace(payload, payload=bytes(damaged)))

    def test_invalid_source_and_qtile_are_rejected(self):
        for column, value in ((0, np.nan), (0, np.inf), (59, -1.)):
            state = state_fixture(2); state[0, column] = value
            with self.subTest(column=column, value=value), self.assertRaises(ValueError):
                encode_fixed(state)
        for qtile in (1, 7, 511, 513, 1024):
            with self.subTest(qtile=qtile), self.assertRaises(ValueError):
                encode_fixed(state_fixture(2), qtile_size=qtile)

    def test_corrupt_header_and_identity_rejected(self):
        payload = encode_fixed(state_fixture(19, False))
        for field in (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13):
            raw = bytearray(payload.payload)
            values = list(HEADER.unpack_from(raw))
            values[field] = b'BADSTATE' if field == 0 else values[field] + 1
            HEADER.pack_into(raw, 0, *values)
            with self.subTest(field=field), self.assertRaises(ValueError):
                decoder.prepare_payload(dataclasses.replace(payload, payload=bytes(raw)))
        raw = bytearray(payload.payload); raw[63] ^= 1
        for bad in (dataclasses.replace(payload, payload=bytes(raw)),
                    dataclasses.replace(payload, codebook_id='fixed_sha256:wrong'),
                    dataclasses.replace(payload, payload=payload.payload[:-1])):
            with self.assertRaises(ValueError):
                decoder.prepare_payload(bad)

    def test_corrupt_bounds_mode_scale_and_reserved_rejected(self):
        payload = encode_fixed(state_fixture(19, False))
        mutations = [(0, 2), (1, 3), (2, 6), (3, 0xFFFFFFFF), (4, 0xFFFFFFFF),
                     (4, 0), (5, 0xFFFFFFFF), (6, 0xFFFFFFFF), (7, 0xFFFFFFFF),
                     (8, np.nan), (8, np.inf), (8, -1.), (8, 0.), (9, 1)]
        for field, value in mutations:
            with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                decoder.prepare_payload(change_descriptor(payload, 0, field, value))
        with self.assertRaises(ValueError):
            parse_fixed(change_descriptor(payload, 1, 2, 0))
        with self.assertRaises(ValueError):
            parse_fixed(change_descriptor(payload, 1, 6, 0))

    def test_bad_sparse_bitmap_and_padding_are_rejected(self):
        state = np.zeros((7, 118), np.float32); state[0, 0] = 1.
        payload = encode_fixed(state)
        desc, start, _ = parse_fixed(payload)
        index = int(np.flatnonzero(desc['mode'] == 2)[0])
        offset = start + int(desc[index]['offset'])
        raw = bytearray(payload.payload); raw[offset] ^= 1
        with self.assertRaisesRegex(ValueError, 'bitmap'):
            parse_fixed(dataclasses.replace(payload, payload=bytes(raw)))
        raw = bytearray(payload.payload)
        last = offset + (int(desc[index]['count']) + 7) // 8 - 1
        raw[last] |= 0x80
        with self.assertRaisesRegex(ValueError, 'bitmap'):
            parse_fixed(dataclasses.replace(payload, payload=bytes(raw)))


if __name__ == '__main__':
    unittest.main()
