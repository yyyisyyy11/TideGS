"""Production writer contract and historical v1 reader fixtures."""
import unittest

import torch

from tests.helpers.legacy_state_quantization_reference import encode_state

from storage.state_quantization import (
    CODEC_FP16,
    CODEC_INT8,
    CODEC_FP32,
    CODEC_FIXED,
    state_payload_from_tensor,
    StatePayload,
    _WIDTHS,
    decode_state,
    get_codebook,
    validate_state_payload,
    HEADER,
)


class StateQuantizationTest(unittest.TestCase):
    def test_dynamic_codebooks_are_deterministic_and_have_expected_ranges(self):
        signed_a = get_codebook(0)
        signed_b = get_codebook(0)
        positive = get_codebook(1)
        self.assertTrue(torch.equal(signed_a, signed_b))
        self.assertLess(float(signed_a.min()), 0.0)
        self.assertGreater(float(signed_a.max()), 0.0)
        self.assertGreaterEqual(float(positive.min()), 0.0)
        self.assertGreater(float(positive.max()), 0.0)

    def test_int8_round_trip_preserves_shape_and_exact_zeros(self):
        state = torch.zeros((7, 118), dtype=torch.float32)
        state[:, 0] = torch.linspace(-0.25, 0.25, 7)
        state[:, 59] = torch.tensor([0.0, 1.0e-5, 2.0e-4, 1.0e-3, 1.0e-2, 0.1, 0.5])
        payload = encode_state(state, quantization="int8_dynamic", qtile_size=8)
        self.assertEqual(payload.codec, CODEC_INT8)
        validate_state_payload(payload)
        restored = decode_state(payload)
        self.assertEqual(tuple(restored.shape), tuple(state.shape))
        self.assertTrue(torch.equal(restored[state == 0], torch.zeros_like(restored[state == 0])))
        self.assertTrue(torch.isfinite(restored).all())

    def test_component_group_scatter_restores_all_columns(self):
        state = torch.arange(3 * 118, dtype=torch.float32).reshape(3, 118) / 17.0
        payload = encode_state(state, quantization="int8_dynamic", qtile_size=7)
        restored = decode_state(payload)
        self.assertEqual(tuple(restored.shape), tuple(state.shape))
        self.assertTrue(torch.isfinite(restored).all())
        self.assertTrue(torch.allclose(restored, state, atol=0.2, rtol=0.2))

    def test_fp16_and_fp32_payloads(self):
        state = torch.randn((3, 118), dtype=torch.float32)
        fp16 = encode_state(state, quantization="fp16")
        fp32 = encode_state(state, quantization="off")
        self.assertEqual(fp16.codec, CODEC_FP16)
        self.assertEqual(fp32.codec, CODEC_FP32)
        self.assertEqual(tuple(decode_state(fp16).shape), tuple(state.shape))
        self.assertTrue(torch.equal(decode_state(fp32), state))

    def test_corrupt_payload_is_rejected(self):
        state = torch.ones((2, 118), dtype=torch.float32)
        payload = encode_state(state, quantization="int8_dynamic", qtile_size=16)
        corrupt = StatePayload(
            payload.codec,
            payload.row_count,
            payload.raw_size,
            payload.payload[:-1],
            payload.qtile_size,
            payload.codebook_id,
        )
        with self.assertRaises(ValueError):
            validate_state_payload(corrupt)

    def test_unknown_codebook_is_rejected(self):
        state = torch.ones((2, 118), dtype=torch.float32)
        payload = encode_state(state, quantization="int8_dynamic", qtile_size=16)
        data = bytearray(payload.payload)
        header = list(HEADER.unpack_from(data, 0))
        header[10] = 99
        data[: HEADER.size] = HEADER.pack(*header)
        corrupt = StatePayload(
            payload.codec,
            payload.row_count,
            payload.raw_size,
            bytes(data),
            payload.qtile_size,
            payload.codebook_id,
        )
        with self.assertRaises(ValueError):
            validate_state_payload(corrupt)


class ProductionWriterContractTest(unittest.TestCase):
    def test_default_int8_uses_only_the_fixed_identity(self):
        from storage.state_quantization import encode_state as encode_production
        from storage.state_fixed_codebook import FIXED_CODEBOOK_ID
        state = torch.zeros((3, 118), dtype=torch.float32)
        state[:, 0] = .25
        state[:, 59] = .5
        payload = encode_production(state)
        self.assertEqual(payload.codec, CODEC_FIXED)
        self.assertEqual(payload.codebook_id, FIXED_CODEBOOK_ID)
        validate_state_payload(payload)
        self.assertTrue(torch.equal(decode_state(payload)[state == 0], state[state == 0]))

    def test_historical_modes_are_read_only_at_both_public_writers(self):
        from storage.state_quantization import encode_state as encode_production
        state = torch.ones((2, 118))
        for mode in ("fp16", "int8_dynamic", "int8_calibrated"):
            with self.subTest(mode=mode), self.assertRaisesRegex(ValueError, "off or int8"):
                encode_production(state, quantization=mode)
        for codec in (CODEC_FP16, CODEC_INT8, "calibrated_int8_v1"):
            with self.subTest(codec=codec), self.assertRaisesRegex(ValueError, "read-only"):
                state_payload_from_tensor(state, codec=codec)
        self.assertEqual(state_payload_from_tensor(state, codec=CODEC_FIXED).codec, CODEC_FIXED)
        self.assertTrue(torch.equal(decode_state(state_payload_from_tensor(state)), state))

    def test_archived_v1_zero_dense_sparse_and_fallback_modes_decode(self):
        from tests.helpers.legacy_state_quantization_reference import decode_state as decode_archived
        fixtures = [torch.zeros((16, 118)), torch.ones((16, 118))]
        sparse = torch.zeros((16, 118)); sparse[0, 0] = 1.; sparse[0, 59] = .5
        fixtures.append(sparse)
        fallbacks = torch.zeros((8, 118)); fallbacks[0, 59] = -1.; fallbacks[0, 0] = float("nan")
        fixtures.append(fallbacks)
        observed = set()
        from storage.state_quantization import _parse_payload
        for state in fixtures:
            payload = encode_state(state)
            descriptors, _ = _parse_payload(payload)
            observed.update(int(item[1]) for item in descriptors)
            torch.testing.assert_close(decode_state(payload), decode_archived(payload), rtol=0, atol=0, equal_nan=True)
        self.assertEqual(observed, {0, 1, 2, 3, 4})


if __name__ == "__main__":
    unittest.main()
