"""Fixed LUT tile-size changes preserve CPU/GPU wire and restore contracts."""
import unittest

import torch

from storage import state_dequantization_triton_batch as decode_backend
from storage import state_quantization_triton_batch as encode_backend
from storage.state_fixed_quantization import encode_fixed
from storage.state_quantization import _WIDTHS, decode_state


HAS_CUDA = torch.cuda.is_available() and encode_backend.triton is not None


def _state(rows, seed, mode="sparse"):
    generator = torch.Generator().manual_seed(seed)
    value = torch.randn(rows, 118, generator=generator) * .01
    value[:, 59:] = value[:, 59:].abs().square()
    if mode == "sparse":
        value[torch.rand(rows, 118, generator=generator) < .7] = 0
    elif mode == "zero":
        value.zero_()
        value[::2] = -0.0
    return value


def _snapshot(value):
    views = []
    for kind in (0, 1):
        col = kind * 59
        for width in _WIDTHS:
            views.append(value[:, col:col + width])
            col += width
    return encode_backend.snapshot_group_major(views, len(value))


class QuantTilePreparedTest(unittest.TestCase):
    def test_fixed_2048_descriptor_plan_and_partial_tail(self):
        for rows in (1, 19, 513, 2047, 2048, 2049, 4096):
            payload = encode_fixed(_state(rows, rows), qtile_size=2048)
            prepared = decode_backend.prepare_payload(payload)
            with self.subTest(rows=rows):
                self.assertTrue(prepared.supported)
                self.assertEqual(prepared.qtile_size, 2048)
                self.assertEqual(prepared.tile_count,
                                 2 * sum((rows * w + 2047) // 2048 for w in _WIDTHS))
                self.assertLessEqual(int(prepared.descriptors["count"].max()), 2048)


@unittest.skipUnless(HAS_CUDA, "requires CUDA and Triton")
class QuantTileGPU(unittest.TestCase):
    def test_2048_heterogeneous_eight_blocks_cpu_wire_identity_and_reuse(self):
        originals = [_state(rows, 901 + i, ("zero", "dense", "sparse")[i % 3])
                     for i, rows in enumerate((1, 7, 19, 513, 2048, 2049, 4095, 4096))]
        staged = [_snapshot(value.cuda()) for value in originals]
        encoder = encode_backend.BatchStateEncoder("cuda", qtile_size=2048)
        self.assertEqual(encoder.max_tiles, 236)
        for indices in (tuple(range(8)), (7,), (2, 5, 0), (6, 3)):
            expected = [encode_fixed(originals[i], qtile_size=2048) for i in indices]
            pending = encoder.submit([staged[i] for i in indices],
                                     [len(originals[i]) for i in indices])
            payloads = pending.finish()
            self.assertEqual(pending.dispatch_count, 3)
            self.assertEqual(pending.payload_d2h_bytes,
                             sum(len(payload.payload) for payload in expected))
            self.assertEqual([p.payload for p in payloads], [p.payload for p in expected])
            self.assertTrue(all(p.qtile_size == 2048 for p in payloads))
            self.assertTrue(all(p.fp16_fallback_tiles == p.fp32_fallback_tiles == 0
                                for p in payloads))

    def test_both_tile_sizes_public_encoder_preserve_subnormal_wire_bits(self):
        tiny = torch.tensor([1], dtype=torch.int32).view(torch.float32).item()
        value = _state(2051, 502)
        value[0, 0] = tiny
        value[1, 59] = tiny
        value[-1, 58] = -tiny
        device = value.cuda()
        for qtile in (512, 2048):
            with self.subTest(qtile=qtile):
                actual = encode_backend.encode_flat_state(device, qtile_size=qtile)
                expected = encode_fixed(value, qtile_size=qtile)
                self.assertEqual(actual.payload, expected.payload)
                self.assertEqual(actual.qtile_size, qtile)

    def test_2048_two_inflight_cross_stream_snapshot_lifetime(self):
        device = torch.device("cuda", torch.cuda.current_device())
        stream = torch.cuda.Stream(device=device)
        originals = [_state(513, 600), _state(4096, 601), _state(19, 602)]
        with torch.cuda.stream(stream):
            sources = [value.to(device) for value in originals]
            staged = [_snapshot(value) for value in sources]
            ready = torch.cuda.Event()
            ready.record(stream)
            # The staged data must be independent of the resident source.
            for value in sources:
                value.zero_()
        encoder = encode_backend.BatchStateEncoder(device, max_batch_size=1,
                                                    max_inflight=2, qtile_size=2048)
        first = encoder.submit(staged[:1], [513], ready_events=[ready])
        second = encoder.submit(staged[1:2], [4096], ready_events=[ready])
        with self.assertRaisesRegex(RuntimeError, "in flight"):
            encoder.submit(staged[2:], [19], ready_events=[ready])
        saved = first.finish()[0].payload
        third = encoder.submit(staged[2:], [19], ready_events=[ready])
        self.assertEqual(saved, encode_fixed(originals[0], qtile_size=2048).payload)
        self.assertEqual(second.finish()[0].payload,
                         encode_fixed(originals[1], qtile_size=2048).payload)
        self.assertEqual(third.finish()[0].payload,
                         encode_fixed(originals[2], qtile_size=2048).payload)
        self.assertEqual(saved, encode_fixed(originals[0], qtile_size=2048).payload)

    def test_mixed_512_2048_restore_reordered_slots_tail_clear_exact_bits(self):
        rows = (19, 4096, 513, 2049)
        tiles = (512, 2048, 2048, 512)
        originals = [_state(n, 701 + i) for i, n in enumerate(rows)]
        payloads = [encode_backend.encode_flat_state(value.cuda(), qtile_size=qtile)
                    for value, qtile in zip(originals, tiles)]
        decoder = decode_backend.BatchStateDecoder("cuda")
        prepareds = [decoder.prepare(payload) for payload in payloads]
        block_size, slots = 4096, (4, 1, 3, 0)
        buffers = tuple(torch.full((5 * block_size, width), 42., device="cuda")
                        for width in _WIDTHS * 2)
        uploaded = decoder.stage(prepareds, prefetch=True)
        decoder.restore(uploaded, slots[:2], buffers, block_size, indices=(0, 1)).finish()
        decoder.restore(uploaded, slots[2:], buffers, block_size, indices=(2, 3)).finish()
        decoder.clear(slots, rows, buffers, block_size).finish()
        for payload, slot in zip(payloads, slots):
            expected = decode_state(payload)
            col = 0
            for buffer, width in zip(buffers, _WIDTHS * 2):
                value = buffer.view(5, block_size, width)[slot]
                self.assertTrue(torch.equal(value[:payload.row_count].contiguous().view(torch.int32).cpu(),
                                            expected[:, col:col + width].contiguous().view(torch.int32)))
                self.assertTrue(torch.all(value[payload.row_count:] == 0))
                col += width
        self.assertTrue(all(torch.all(buffer.view(5, block_size, -1)[2] == 42)
                            for buffer in buffers))
        stats = decoder.stats_snapshot()
        self.assertEqual(stats["prefetch_live_bytes"], 0)
        self.assertEqual(stats["pending_restores"], 0)

    def test_2048_invalid_negative_v_has_no_payload_or_precision_fallback(self):
        value = _state(4096, 801)
        value[2077, 66] = -1.
        encoder = encode_backend.BatchStateEncoder("cuda", max_batch_size=1,
                                                    qtile_size=2048)
        pending = encoder.submit([_snapshot(value.cuda())], [len(value)])
        with self.assertRaisesRegex(ValueError, "finite values and non-negative V"):
            pending.finish()
        self.assertEqual(pending.payload_d2h_bytes, 0)
        self.assertIsInstance(encoder._failure, ValueError)


if __name__ == "__main__":
    unittest.main()
