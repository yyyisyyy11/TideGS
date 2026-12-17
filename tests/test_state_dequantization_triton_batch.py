import dataclasses
import struct
import threading
import unittest
import weakref
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from types import SimpleNamespace
from unittest import mock

import numpy as np
import torch

from storage import state_dequantization_triton_batch as backend
from storage.state_quantization import (
    CODEBOOK_ID, CODEC_INT8, DESCRIPTOR, HEADER, MAGIC, StatePayload,
    _WIDTHS, decode_state, encode_state, validate_state_payload,
)
from tests.helpers.legacy_state_quantization_reference import encode_state as encode_legacy_state

HAS_CUDA = torch.cuda.is_available() and backend.triton is not None


def _payload(rows=5, *, mode=None, qtile=512, reverse=False, half_nan=False):
    """Create valid v1 fixtures independently of the encoder's mode policy."""
    descriptors, data = [], bytearray()
    ordinal = 0
    for kind in (0, 1):
        for group, width in enumerate(_WIDTHS):
            for logical in range(0, rows * width, qtile):
                count = min(qtile, rows * width - logical)
                chosen = ordinal % 5 if mode is None else mode
                nnz, scale = count, 0.125
                if chosen == 0:
                    raw, nnz, scale = b"", 0, 0.
                elif chosen == 1:
                    raw = ((np.arange(count, dtype=np.uint32) + ordinal) % 256).astype(np.uint8).tobytes()
                elif chosen == 2:
                    nonzero = np.arange(count) % 11 == 0
                    nnz = int(nonzero.sum())
                    raw = (np.packbits(nonzero, bitorder="little").tobytes()
                           + (np.arange(nnz, dtype=np.uint8) + 7).tobytes())
                elif chosen == 3:
                    values = np.linspace(-0.25, 0.5, count, dtype=np.float32).astype(np.float16)
                    if half_nan:
                        values[0] = np.nan
                    raw = values.tobytes()
                else:
                    patterns = np.asarray([0x7FC01234, 0x7F800001, 0xFF800123,
                                           0xFF800000, 0x80000000, 0x00000001,
                                           0x7F7FFFFF, 0xFF7FFFFF], dtype="<u4")
                    raw = np.resize(patterns, count).tobytes()
                descriptors.append(DESCRIPTOR.pack(kind, chosen, group, logical, count,
                                                    nnz, len(data), len(raw), scale, 0))
                data.extend(raw)
                ordinal += 1
    if reverse:
        descriptors.reverse()
    header_size = 48 + len(descriptors) * 32
    header = HEADER.pack(MAGIC, 1, 0, rows, 118, qtile, len(descriptors),
                         rows * 118 * 4, header_size, len(data), 1, 2, 0, 0)
    return StatePayload(CODEC_INT8, rows, rows * 118 * 4,
                        header + b"".join(descriptors) + data,
                        qtile_size=qtile, codebook_id=CODEBOOK_ID)


def _change_descriptor(payload, index, field, value):
    raw = bytearray(payload.payload)
    descriptor = list(DESCRIPTOR.unpack_from(raw, 48 + index * 32))
    descriptor[field] = value
    DESCRIPTOR.pack_into(raw, 48 + index * 32, *descriptor)
    return dataclasses.replace(payload, payload=bytes(raw))


class PreparedPayloadTest(unittest.TestCase):
    def test_all_modes_reordered_descriptors_remain_valid(self):
        payload = _payload(19, reverse=True)
        validate_state_payload(payload)
        prepared = backend.prepare_payload(payload)
        self.assertTrue(prepared.supported)
        self.assertFalse(prepared.descriptors.flags.writeable)
        self.assertEqual(prepared.descriptors.dtype.itemsize, 32)
        self.assertEqual(prepared.row_count, 19)
        self.assertEqual(prepared.tile_count, HEADER.unpack_from(payload.payload)[6])
        self.assertEqual(set(prepared.descriptors["mode"]), set(range(5)))

    def test_valid_unsupported_layouts_and_half_nan(self):
        for payload in (_payload(qtile=7), _payload(4097, mode=0),
                        _payload(600, qtile=1024, mode=0), _payload(mode=3, half_nan=True),
                        encode_state(torch.zeros(1, 118), quantization="off"),
                        encode_legacy_state(torch.zeros(1, 118), quantization="fp16")):
            with self.subTest(rows=payload.row_count, qtile=payload.qtile_size, codec=payload.codec):
                validate_state_payload(payload)
                prepared = backend.prepare_payload(payload)
                self.assertFalse(prepared.supported)
                self.assertTrue(prepared.unsupported_reason)
        # qtile alone does not establish bounded count/tile count.
        wide = _payload(600, qtile=1024, mode=0)
        raw = bytearray(wide.payload)
        header = list(HEADER.unpack_from(raw))
        header[5] = 512
        HEADER.pack_into(raw, 0, *header)
        wide = dataclasses.replace(wide, payload=bytes(raw), qtile_size=512)
        validate_state_payload(wide)
        self.assertFalse(backend.prepare_payload(wide).supported)
        many_tiles = _payload(10, qtile=1, mode=0)
        raw = bytearray(many_tiles.payload)
        header = list(HEADER.unpack_from(raw))
        header[5] = 512
        HEADER.pack_into(raw, 0, *header)
        many_tiles = dataclasses.replace(many_tiles, payload=bytes(raw), qtile_size=512)
        validate_state_payload(many_tiles)
        self.assertGreater(HEADER.unpack_from(raw)[6], 944)
        self.assertFalse(backend.prepare_payload(many_tiles).supported)

    def test_sparse_tail_padding_bits_are_ignored(self):
        payload = _payload(1, mode=2)
        raw = bytearray(payload.payload)
        header_size = HEADER.unpack_from(raw)[8]
        descriptor = DESCRIPTOR.unpack_from(raw, 48)
        count, offset = descriptor[4], descriptor[6]
        self.assertEqual(count, 3)
        raw[header_size + offset] |= 0b11111000
        padded = dataclasses.replace(payload, payload=bytes(raw))
        self.assertTrue(backend.prepare_payload(padded).supported)
        torch.testing.assert_close(decode_state(padded), decode_state(payload), rtol=0, atol=0)

    def test_corrupt_sparse_popcount_is_rejected(self):
        payload = _payload(1, mode=2)
        raw = bytearray(payload.payload)
        header_size = HEADER.unpack_from(raw)[8]
        raw[header_size] ^= 1
        corrupt = dataclasses.replace(payload, payload=bytes(raw))
        with self.assertRaisesRegex(ValueError, "bitmap/nonzero"):
            backend.prepare_payload(corrupt)

    def test_uint32_offset_and_logical_overflow_cannot_bypass_validation(self):
        payload = _payload(1, mode=1)
        for field in (3, 4, 6, 7):
            corrupt = _change_descriptor(payload, 0, field, 0xFFFFFFFF)
            with self.subTest(field=field), self.assertRaises(ValueError):
                backend.prepare_payload(corrupt)

    def test_header_lengths_modes_scales_and_coverage_rejected(self):
        payload = _payload(2, mode=1)
        bad = [dataclasses.replace(payload, payload=payload.payload[:-1]),
               _change_descriptor(payload, 0, 0, 2),
               _change_descriptor(payload, 0, 1, 9),
               _change_descriptor(payload, 0, 2, 6),
               _change_descriptor(payload, 0, 3, 1),
               _change_descriptor(payload, 0, 4, 0),
               _change_descriptor(payload, 0, 5, 999),
               _change_descriptor(payload, 0, 8, float("nan")),
               _change_descriptor(payload, 0, 8, 0.)]
        for i, corrupt in enumerate(bad):
            with self.subTest(case=i), self.assertRaises(ValueError):
                backend.prepare_payload(corrupt)

    def test_bounded_bitmap_boundaries_and_scalar_reference(self):
        for rows in (1, 7, 8, 9, 511, 512, 4096):
            for mode in (2, None):
                with self.subTest(rows=rows, mode=mode):
                    payload = _payload(rows, mode=mode, reverse=True)
                    prepared = backend.prepare_payload(payload)
                    self.assertTrue(prepared.supported)
                    if rows == 4096:
                        self.assertEqual(prepared.tile_count, backend.MAX_TILES)
                    with mock.patch.object(backend, "_validate_sparse_bitmaps_bounded",
                                           backend._validate_sparse_bitmaps_scalar):
                        reference = backend.prepare_payload(dataclasses.replace(payload))
                    np.testing.assert_array_equal(prepared.descriptors, reference.descriptors)

    def test_final_short_bitmap_safe_gather_and_all_padding(self):
        # Final group contains a short bitmap at the payload boundary.
        for rows in (1, 7, 8, 9, 511, 512):
            payload = _payload(rows, mode=2)
            prepared = backend.prepare_payload(payload)
            raw = bytearray(payload.payload)
            for desc in prepared.descriptors:
                n = int(desc["count"])
                if n % 8:
                    at = prepared.data_start + int(desc["offset"]) + (n + 7) // 8 - 1
                    raw[at] |= (255 << (n % 8)) & 255
            self.assertTrue(backend.prepare_payload(
                dataclasses.replace(payload, payload=bytes(raw))).supported)

    def test_sparse_bounds_and_nnz_fail_before_unsafe_gather(self):
        payload = _payload(1, mode=2)
        for field, value in ((6, 0xFFFFFFFF), (7, 0xFFFFFFFF), (5, 0), (5, 4)):
            with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                backend.prepare_payload(_change_descriptor(payload, 0, field, value))
        with mock.patch.object(backend, "_validate_sparse_bitmaps_bounded",
                               side_effect=AssertionError("must use scalar")):
            self.assertFalse(backend.prepare_payload(_payload(9, mode=2, qtile=7)).supported)

    def test_mutable_input_is_copied_before_prepared_plan_is_retained(self):
        payload = _payload(1, mode=1)
        mutable = bytearray(payload.payload)
        prepared = backend.prepare_payload(dataclasses.replace(payload, payload=mutable))
        mutable[0] = 0
        self.assertIsInstance(prepared.payload.payload, bytes)
        self.assertTrue(prepared.payload.payload.startswith(MAGIC))


class PreparedPayloadCacheTest(unittest.TestCase):
    def fixed_payload(self):
        return encode_state(torch.zeros(2, 118))

    def test_validate_and_prepare_parse_fixed_once(self):
        from storage import state_fixed_quantization as fixed
        payload = self.fixed_payload()
        with mock.patch.object(fixed, "parse_fixed", wraps=fixed.parse_fixed) as parse:
            validate_state_payload(payload)
            first = backend.prepare_payload(payload)
            second = backend.prepare_payload(payload)
            validate_state_payload(payload)
            self.assertEqual(parse.call_count, 1)
            self.assertIs(first.payload, payload)
            self.assertIs(first.descriptors, second.descriptors)
            self.assertEqual((first.parse_ms, second.parse_ms), (0., 0.))
            # Direct parser calls must remain uncached.
            fixed.parse_fixed(payload)
            self.assertEqual(parse.call_count, 2)

    def test_replace_corruption_never_inherits_cache(self):
        from storage.state_fixed_quantization import PREFIX_SIZE, parse_fixed
        payload = self.fixed_payload()
        validate_state_payload(payload)
        mutations = [dict(row_count=3), dict(raw_size=1), dict(qtile_size=2048),
                     dict(codebook_id="wrong"), dict(fp16_fallback_tiles=1),
                     dict(fp32_fallback_tiles=1), dict(codec="unknown")]
        header = bytearray(payload.payload)
        header[0] ^= 1
        mutations.append(dict(payload=bytes(header)))
        descriptor = bytearray(payload.payload)
        descriptor[PREFIX_SIZE] = 2  # Invalid state kind.
        mutations.append(dict(payload=bytes(descriptor)))
        mutations.append(dict(payload=payload.payload[:-1]))
        for changes in mutations:
            with self.subTest(fields=tuple(changes)):
                corrupt = dataclasses.replace(payload, **changes)
                self.assertNotIn("_cached_prepared_entry", vars(corrupt))
                for validate in (validate_state_payload, backend.prepare_payload):
                    with self.assertRaises(ValueError):
                        validate(corrupt)
                if corrupt.codec == payload.codec:
                    with self.assertRaises(ValueError):
                        parse_fixed(corrupt)

    def test_mutable_buffers_and_subclasses_never_cache(self):
        payload = self.fixed_payload()
        validate_state_payload(payload)
        for wrap in (bytearray, lambda raw: memoryview(bytearray(raw))):
            with self.subTest(buffer=wrap):
                raw = wrap(payload.payload)
                mutable = dataclasses.replace(payload, payload=raw)
                prepared = backend.prepare_payload(mutable)
                self.assertNotIn("_cached_prepared_entry", vars(mutable))
                raw[0] ^= 1
                self.assertTrue(prepared.payload.payload.startswith(b"TIDEQST3"))
                for validate in (validate_state_payload, backend.prepare_payload):
                    with self.assertRaises(ValueError):
                        validate(mutable)

        class DerivedPayload(StatePayload):
            pass

        derived = DerivedPayload(**{f.name: getattr(payload, f.name)
                                   for f in dataclasses.fields(StatePayload)})
        backend.prepare_payload(derived)
        self.assertNotIn("_cached_prepared_entry", vars(derived))

    def test_signature_detects_changed_metadata_on_same_instance(self):
        payload = self.fixed_payload()
        validate_state_payload(payload)
        object.__setattr__(payload, "fp32_fallback_tiles", 1)
        for validate in (validate_state_payload, backend.prepare_payload):
            with self.assertRaisesRegex(ValueError, "fixed state cannot contain precision fallback"):
                validate(payload)

    def test_cached_payload_has_no_reference_cycle(self):
        payload = self.fixed_payload()
        prepared = backend.prepare_payload(payload)
        reference = weakref.ref(payload)
        cached = payload._cached_prepared_entry[1]
        self.assertTrue(dataclasses.is_dataclass(cached))
        self.assertNotIn("_cached_prepared_entry", {f.name for f in dataclasses.fields(payload)})
        del prepared, payload
        # No gc.collect(): the owner must disappear immediately, even while
        # the plan and its zero-copy descriptor array are still retained.
        self.assertIsNone(reference())
        self.assertFalse(cached.descriptors.flags.writeable)


class BatchStateDecoderCapacityTest(unittest.TestCase):
    def test_prefetch_budget_defaults_and_limits_without_cuda_allocations(self):
        with ExitStack() as stack:
            stack.enter_context(mock.patch.object(backend, "triton", object()))
            stack.enter_context(mock.patch.multiple(
                torch.cuda, device=mock.MagicMock(), Stream=mock.MagicMock(),
                Event=mock.MagicMock(), current_stream=mock.MagicMock()))
            stack.enter_context(mock.patch.object(backend, "_ArenaSlot", mock.MagicMock()))
            stack.enter_context(mock.patch.object(backend, "_MapSlot", mock.MagicMock()))
            stack.enter_context(mock.patch.object(backend, "_codebooks", return_value=((), None)))
            stack.enter_context(mock.patch.object(backend, "get_device_codebook", return_value=((), None)))
            self.assertEqual(backend.DEFAULT_PREFETCH_BYTES, 512 * backend.MIB)
            self.assertEqual(backend.BatchStateDecoder("cuda:0").prefetch_bytes, 512 * backend.MIB)
            for budget in (0, 1024, 2048 * backend.MIB):
                with self.subTest(budget=budget):
                    self.assertEqual(backend.BatchStateDecoder("cuda:0", prefetch_bytes=budget).prefetch_bytes,
                                     budget)
            for budget in (-1, 2048 * backend.MIB + 1):
                with self.subTest(budget=budget), self.assertRaisesRegex(ValueError, "invalid decoder memory budget"):
                    backend.BatchStateDecoder("cuda:0", prefetch_bytes=budget)

    def test_can_stage_prefetch_slots_budget_and_event_reaping(self):
        decoder = backend.BatchStateDecoder.__new__(backend.BatchStateDecoder)
        decoder._lock = threading.RLock()
        host = SimpleNamespace(owner=None)
        decoder._hosts = [host]
        decoder._pending, decoder._uploads = set(), set()
        decoder._prefetch_live = 0
        decoder._failure = None
        decoder._timing_event_pool, decoder._plain_event_pool = [], []
        decoder._prefetch_bucket_pool, decoder._prefetch_pool_bytes = {}, 0
        minimum = backend.CONTROL_BYTES + 16
        decoder.prefetch_bytes = minimum
        self.assertTrue(decoder.can_stage_prefetch())
        self.assertFalse(decoder.can_stage_prefetch(minimum + 1))
        decoder._prefetch_live = 1
        self.assertFalse(decoder.can_stage_prefetch())
        decoder._prefetch_live = 0
        host.owner = object()
        self.assertFalse(decoder.can_stage_prefetch())
        # A completed, dropped upload releases both its slot and live bytes.
        event = mock.Mock()
        event.query.return_value = False
        upload = mock.Mock(upload_event=event, upload_start=None, upload_ready_to_reap=True,
                           upload_done=False, _upload_accounted=True, _event_waiters=0,
                           host_slot=host, dropped=True, remaining=set(), active=set(),
                           demand_slot=None, prefetch=True, gpu_bytes=minimum)
        host.owner = upload
        decoder._uploads.add(upload)
        decoder._prefetch_live = minimum
        self.assertFalse(decoder.can_stage_prefetch())
        event.query.return_value = True
        self.assertTrue(decoder.can_stage_prefetch())
        self.assertIsNone(host.owner)
        self.assertEqual(decoder._prefetch_live, 0)
        self.assertTrue(upload.released)
        event.synchronize.assert_not_called()


class _CpuCudaTensor:
    """Real CPU storage with only CUDA lifetime operations mocked."""
    def __init__(self, tensor, state=None):
        self.tensor = tensor
        self.state = {} if state is None else state

    def __getitem__(self, index):
        return _CpuCudaTensor(self.tensor[index], self.state)

    def numpy(self):
        hook = self.state.get("numpy_hook")
        if hook is not None:
            hook()
        return self.tensor.numpy()

    def copy_(self, source, **kwargs):
        if "copy_error" in self.state:
            raise self.state["copy_error"]
        self.tensor.copy_(source.tensor)
        return self

    def record_stream(self, stream):
        pass

    def numel(self):
        return self.tensor.numel()

    def element_size(self):
        return self.tensor.element_size()


class _CpuCudaEvent:
    def __init__(self, enable_timing=False):
        self.enable_timing = enable_timing
        self.recorded = self.complete = False
        self.queries = self.synchronizations = 0

    def record(self, stream):
        self.recorded = True
        self.complete = False

    def query(self):
        if not self.recorded:
            raise AssertionError("queried an unrecorded event")
        self.queries += 1
        return self.complete

    def synchronize(self):
        if not self.recorded:
            raise AssertionError("synchronized an unrecorded event")
        self.synchronizations += 1
        self.complete = True

    def elapsed_time(self, other):
        return 0.25


class BatchStateDecoderMockTest(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.events = []
        real_empty = torch.empty

        def empty(*shape, **kwargs):
            kwargs.pop("device", None)
            kwargs.pop("pin_memory", None)
            return _CpuCudaTensor(real_empty(*shape, **kwargs))

        def event(**kwargs):
            result = _CpuCudaEvent(**kwargs)
            self.events.append(result)
            return result

        def arena(size, device=None):
            return SimpleNamespace(buffer=empty(size, dtype=torch.uint8), owner=None)

        def map_slot(device):
            slot = SimpleNamespace(host=empty((backend.MAX_BATCH, 4), dtype=torch.int32),
                                   gpu=empty((backend.MAX_BATCH, 4), dtype=torch.int32), owner=None)
            slot.release = lambda: setattr(slot, "owner", None)
            return slot

        self.current_stream = mock.Mock()
        self.stack.enter_context(mock.patch.object(backend, "triton", object()))
        self.stack.enter_context(mock.patch.multiple(
            torch.cuda, device=mock.MagicMock(), stream=mock.MagicMock(),
            Stream=mock.Mock(side_effect=lambda **kwargs: mock.Mock()),
            Event=mock.Mock(side_effect=event),
            current_stream=mock.Mock(return_value=self.current_stream)))
        self.stack.enter_context(mock.patch.object(torch, "empty", side_effect=empty))
        self.stack.enter_context(mock.patch.object(backend, "_ArenaSlot", side_effect=arena))
        self.stack.enter_context(mock.patch.object(backend, "_MapSlot", side_effect=map_slot))
        self.stack.enter_context(mock.patch.object(backend, "_codebooks", return_value=((), None)))
        self.stack.enter_context(mock.patch.object(backend, "get_device_codebook", return_value=((), None)))
        self.prepared = backend.prepare_payload(_payload(1, mode=0))

    def decoder(self, **kwargs):
        return backend.BatchStateDecoder("cuda:0", workspace_bytes=1024 * 1024, **kwargs)

    def complete(self):
        for event in self.events:
            if event.recorded:
                event.complete = True

    def launch(self, decoder, ready_events=None):
        with decoder._lock:
            return decoder._launch(decoder._map_slot(), None, (), (), [], 0, 1,
                                   "clear", ready_events)

    def test_map_slots_default_override_and_inflight_floor(self):
        for kwargs, expected in (({}, 64), ({"map_slots": 3}, 3),
                                 ({"map_slots": 0, "max_inflight": 2}, 2)):
            with self.subTest(kwargs=kwargs):
                decoder = self.decoder(**kwargs)
                self.assertEqual(len(decoder._maps), expected)
                self.assertEqual(len(decoder._hosts), decoder.max_inflight)
                self.assertEqual(len(decoder._demands), decoder.max_inflight)

    def test_wide_control_table_keeps_payload_offsets_aligned_and_bounded(self):
        decoder = self.decoder(max_batch_size=16)
        for n in (9, 16):
            upload = decoder.stage([self.prepared] * n)
            packed = upload.gpu.tensor.numpy()
            table = packed[:n * 32].view("<u4").reshape(n, 8)
            expected = np.frombuffer(self.prepared.payload.payload, dtype=np.uint8)
            for i, offset in enumerate(table[:, 0]):
                self.assertGreaterEqual(int(offset), n * 32)
                self.assertEqual(int(offset) % 16, 0)
                np.testing.assert_array_equal(packed[offset:offset+len(expected)], expected)
                self.assertEqual(table[i, 3], i * self.prepared.tile_count)
            upload.drop()
            self.complete()
            decoder.collect()
        with self.assertRaisesRegex(ValueError, "invalid batch size"):
            decoder.stage([self.prepared] * 17)

    def test_upload_events_reused_only_after_completed_release(self):
        decoder = self.decoder()
        upload = decoder.stage([self.prepared])
        original = {id(upload.upload_start), id(upload.upload_event)}
        upload.drop()
        decoder.collect()
        self.assertFalse(decoder._timing_event_pool)
        self.assertFalse(upload.released)
        self.complete()
        decoder.collect()
        self.assertTrue(upload.released)
        self.assertEqual({id(event) for event in decoder._timing_event_pool}, original)
        count = len(self.events)
        replacement = decoder.stage([self.prepared])
        self.assertEqual({id(replacement.upload_start), id(replacement.upload_event)}, original)
        self.assertEqual(len(self.events), count)
        # A released lease must not synchronize its events after they are reused.
        upload.wait_ready()
        self.assertFalse(replacement.upload_event.complete)

    def test_launch_ready_event_identity_dedup_and_event_reuse(self):
        decoder = self.decoder()
        ready = _CpuCudaEvent()
        ready.record(self.current_stream)
        decoder.decode_stream.wait_event.reset_mock()
        torch.cuda.current_stream.reset_mock()
        pending = self.launch(decoder, [ready, None, ready])
        torch.cuda.current_stream.assert_not_called()
        decoder.decode_stream.wait_event.assert_called_once_with(ready)
        decoder.collect()
        self.assertFalse(decoder._timing_event_pool)
        self.complete()
        decoder.collect()
        self.assertEqual(len(decoder._timing_event_pool), 4)
        timing_ids = {id(event) for event in decoder._timing_event_pool}
        count = len(self.events)
        next_pending = self.launch(decoder, [ready])
        self.assertEqual(len(self.events), count)
        self.assertEqual({id(next_pending.start_event), id(next_pending.done_event),
                          id(next_pending.h2d_start_event), id(next_pending.h2d_done_event)}, timing_ids)
        pending.finish()
        self.assertFalse(next_pending.done_event.complete)

        self.complete()
        decoder.collect()
        pending = self.launch(decoder, [None, None])
        torch.cuda.current_stream.assert_called_once_with(decoder.device)
        self.assertFalse(decoder._plain_event_pool)
        self.complete()
        decoder.collect()
        self.assertEqual(len(decoder._plain_event_pool), 1)
        plain = decoder._plain_event_pool[0]
        count = len(self.events)
        self.launch(decoder)
        self.assertEqual(len(self.events), count)
        self.assertIs(decoder.decode_stream.wait_event.call_args_list[-1].args[0], plain)

    def test_completed_event_pools_have_256_entry_caps(self):
        decoder = self.decoder(map_slots=260)
        for _ in range(260):
            self.launch(decoder)
        self.complete()
        decoder.collect()
        self.assertEqual(len(decoder._timing_event_pool), 256)
        self.assertEqual(len(decoder._plain_event_pool), 256)

    def test_prefetch_bucket_reuse_idle_cap_and_drain(self):
        bucket = backend.PREFETCH_BUCKET_BYTES
        decoder = self.decoder(prefetch_bytes=2 * bucket)
        a = decoder.stage([self.prepared], prefetch=True)
        b = decoder.stage([self.prepared], prefetch=True)
        self.assertEqual((a.gpu_bytes, b.gpu_bytes), (bucket, bucket))
        self.assertEqual(decoder._prefetch_live, 2 * bucket)
        original = {id(a.gpu), id(b.gpu)}
        a.drop()
        b.drop()
        self.assertFalse(decoder._prefetch_bucket_pool)
        self.complete()
        decoder.collect()
        self.assertEqual(decoder._prefetch_live, 0)
        pooled = decoder._prefetch_bucket_pool[bucket]
        self.assertEqual(len(pooled), 1)  # idle cap is half of active budget.
        self.assertIn(id(pooled[0]), original)
        cached = pooled[0]
        replacement = decoder.stage([self.prepared], prefetch=True)
        self.assertIs(replacement.gpu, cached)
        self.assertEqual(decoder._prefetch_live, bucket)
        replacement.drop()
        self.complete()
        decoder.collect()
        decoder.drain()
        self.assertFalse(decoder._prefetch_bucket_pool)

    def test_small_budget_1024_preserves_exact_byte_accounting(self):
        decoder = self.decoder(prefetch_bytes=1024)
        used = backend.CONTROL_BYTES + len(self.prepared.payload.payload)
        upload = decoder.stage([self.prepared], prefetch=True)
        self.assertEqual(upload.gpu_bytes, used)
        self.assertEqual(upload.gpu.numel(), used)
        self.assertEqual(decoder._prefetch_live, used)
        with self.assertRaises(backend.DecoderBusy):
            decoder.stage([self.prepared], prefetch=True)
        upload.drop()
        self.complete()
        decoder.collect()
        self.assertEqual(decoder._prefetch_live, 0)

    def test_prefetch_rounding_falls_back_to_exact_remaining_quota(self):
        bucket = backend.PREFETCH_BUCKET_BYTES
        used = backend.CONTROL_BYTES + len(self.prepared.payload.payload)
        decoder = self.decoder(prefetch_bytes=bucket + used)
        first = decoder.stage([self.prepared], prefetch=True)
        second = decoder.stage([self.prepared], prefetch=True)
        self.assertEqual(first.gpu_bytes, bucket)
        self.assertEqual(second.gpu_bytes, used)
        self.assertEqual(decoder._prefetch_live, decoder.prefetch_bytes)

    def test_cpu_pack_releases_lock_and_placeholder_is_not_reaped(self):
        decoder = self.decoder()
        entered, release = threading.Event(), threading.Event()

        def pause_pack():
            entered.set()
            if not release.wait(5):
                raise AssertionError("CPU pack remained blocked")

        decoder._hosts[0].buffer.state["numpy_hook"] = pause_pack
        with ThreadPoolExecutor(max_workers=2) as pool:
            stage = pool.submit(decoder.stage, [self.prepared])
            try:
                self.assertTrue(entered.wait(5))
                # Another thread can collect while CPU writes the exclusive host.
                pool.submit(decoder.collect).result(timeout=2)
                with decoder._lock:
                    self.assertEqual(len(decoder._uploads), 1)
                    placeholder = next(iter(decoder._uploads))
                    self.assertFalse(placeholder.upload_ready_to_reap)
                    self.assertIs(decoder._hosts[0].owner, placeholder)
                    self.assertIs(decoder._demands[0].owner, placeholder)
                    self.assertFalse(placeholder.released)
            finally:
                release.set()
            upload = stage.result(timeout=5)
        self.assertTrue(upload.upload_ready_to_reap)
        self.assertTrue(upload.upload_event.recorded)
        expected = np.frombuffer(self.prepared.payload.payload, dtype=np.uint8)
        np.testing.assert_array_equal(upload.gpu.tensor.numpy()[backend.CONTROL_BYTES:
                                      backend.CONTROL_BYTES + len(expected)], expected)

    def test_cpu_pack_and_h2d_failures_roll_back_without_event_recycling(self):
        for prefetch in (False, True):
            for phase in ("pack", "copy"):
                with self.subTest(prefetch=prefetch, phase=phase):
                    decoder = self.decoder(prefetch_bytes=2 * backend.PREFETCH_BUCKET_BYTES)
                    error = RuntimeError("injected " + phase)
                    if phase == "pack":
                        decoder._hosts[0].buffer.state["numpy_hook"] = mock.Mock(side_effect=error)
                    elif prefetch:
                        # Prefetch allocations use the same fake tensor copy operation.
                        patcher = mock.patch.object(_CpuCudaTensor, "copy_", side_effect=error)
                    else:
                        decoder._demands[0].buffer.state["copy_error"] = error
                    with ExitStack() as stack:
                        if phase == "copy" and prefetch:
                            stack.enter_context(patcher)
                        with self.assertRaisesRegex(RuntimeError, "injected"):
                            decoder.stage([self.prepared], prefetch=prefetch)
                    self.assertIs(decoder._failure, error)
                    self.assertTrue(all(slot.owner is None for slot in decoder._hosts))
                    self.assertTrue(all(slot.owner is None for slot in decoder._demands))
                    self.assertEqual(decoder._prefetch_live, 0)
                    self.assertFalse(decoder._uploads)
                    self.assertFalse(decoder._timing_event_pool)
                    self.assertFalse(decoder._plain_event_pool)
                    self.assertFalse(decoder._prefetch_bucket_pool)
                    with self.assertRaisesRegex(RuntimeError, "broken"):
                        decoder.collect()

    def test_drain_waits_for_cpu_pack_submission_outside_lock(self):
        decoder = self.decoder()
        entered, release, waiting = threading.Event(), threading.Event(), threading.Event()

        def pause_pack():
            entered.set()
            if not release.wait(5):
                raise AssertionError("CPU pack remained blocked")

        decoder._hosts[0].buffer.state["numpy_hook"] = pause_pack
        with ThreadPoolExecutor(max_workers=2) as pool:
            stage = pool.submit(decoder.stage, [self.prepared])
            try:
                self.assertTrue(entered.wait(5))
                with decoder._lock:
                    upload = next(iter(decoder._uploads))
                real_wait = upload._submission_complete.wait

                def submission_wait():
                    waiting.set()
                    return real_wait()

                with mock.patch.object(upload._submission_complete, "wait", side_effect=submission_wait):
                    drain = pool.submit(decoder.drain)
                    self.assertTrue(waiting.wait(5))
                    self.assertFalse(drain.done())
                    # drain must release the decoder lock before waiting for pack.
                    with decoder._lock:
                        self.assertFalse(upload.upload_ready_to_reap)
                    release.set()
                    stage.result(timeout=5)
                    drain.result(timeout=5)
            finally:
                release.set()
        self.assertTrue(upload.upload_done)

    def test_cpu_event_wait_prevents_collect_from_recycling_live_waiter(self):
        for kind in ("upload", "restore"):
            with self.subTest(kind=kind):
                decoder = self.decoder()
                if kind == "upload":
                    work = decoder.stage([self.prepared])
                    work.drop()
                    event = work.upload_event
                    finish = work.wait_ready
                else:
                    work = self.launch(decoder)
                    event = work.done_event
                    finish = work.finish
                real_synchronize = event.synchronize

                def synchronize():
                    self.complete()
                    decoder.collect()
                    self.assertEqual(work._event_waiters, 1)
                    self.assertFalse(decoder._timing_event_pool)
                    self.assertFalse(decoder._plain_event_pool)
                    real_synchronize()

                with mock.patch.object(event, "synchronize", side_effect=synchronize):
                    finish()
                self.assertEqual(work._event_waiters, 0)
                self.assertIn(event, decoder._timing_event_pool)

    def test_launch_failure_does_not_recycle_quarantined_events(self):
        decoder = self.decoder()
        decoder._maps[0].gpu.state["copy_error"] = RuntimeError("metadata copy failed")
        with self.assertRaisesRegex(RuntimeError, "metadata copy failed"):
            self.launch(decoder)
        self.complete()
        self.assertFalse(decoder._timing_event_pool)
        self.assertFalse(decoder._plain_event_pool)
        with self.assertRaisesRegex(RuntimeError, "broken"):
            decoder.collect()


@unittest.skipUnless(HAS_CUDA, "CUDA and Triton are required")
class BatchStateDecoderTest(unittest.TestCase):
    def buffers(self, slots=8, block_size=65, device="cuda", fill=42.):
        return tuple(torch.full((slots * block_size, w), fill, dtype=torch.float32, device=device)
                     for _kind in (0, 1) for w in _WIDTHS)

    def assert_slot_bits(self, buffers, slot, block_size, payload):
        golden = decode_state(payload, device=buffers[0].device)
        column = 0
        for i, width in enumerate(_WIDTHS * 2):
            actual = buffers[i].view(-1, block_size, width)[slot, :payload.row_count]
            expected = golden[:, column:column + width].contiguous()
            self.assertTrue(torch.equal(actual.contiguous().view(torch.int32), expected.view(torch.int32)),
                            f"component {i} raw FP32 bits differ")
            column += width

    def test_bound_descriptor_restore_clear_and_validation(self):
        decoder = backend.BatchStateDecoder("cuda")
        buffers = self.buffers(slots=2, block_size=5)
        descriptor = decoder.bind_components(buffers, 5, owner_id=17, storage_version=3)
        self.assertIsInstance(descriptor, backend.ResidentStateDescriptor)
        self.assertTrue(descriptor.non_overlapping_verified)
        self.assertEqual((descriptor.owner_id, descriptor.storage_version), (17, 3))
        payload = _payload(3)
        upload = decoder.stage([decoder.prepare(payload)])
        for components in (buffers, descriptor):
            for slots in ([-1], [2], [0, 0]):
                with self.subTest(slots=slots, descriptor=components is descriptor):
                    with self.assertRaisesRegex(ValueError, "target slot"):
                        decoder.restore(upload, slots, components, 5)
                    with self.assertRaisesRegex(ValueError, "target slot"):
                        decoder.clear(slots, [0] * len(slots), components, 5)
        for invalid in (
                dataclasses.replace(descriptor, non_overlapping_verified=False),
                dataclasses.replace(descriptor, block_size=4),
                dataclasses.replace(descriptor, device=torch.device("cpu"))):
            with self.subTest(invalid=invalid):
                with self.assertRaises(ValueError):
                    decoder.restore(upload, [0], invalid, 5)
                with self.assertRaises(ValueError):
                    decoder.clear([0], [0], invalid, 5)
        with mock.patch.object(decoder, "_component_layout", side_effect=AssertionError("layout rechecked")):
            pending = decoder.restore(upload, [1], descriptor, 5)
            pending.finish()
            decoder.clear([1], [3], descriptor, 5).finish()
        self.assert_slot_bits(buffers, 1, 5, payload)
        for buffer, width in zip(buffers, _WIDTHS * 2):
            self.assertTrue(torch.all(buffer.view(2, 5, width)[1, 3:] == 0))
            self.assertTrue(torch.all(buffer.view(2, 5, width)[0] == 42))
        with mock.patch.object(backend, "build_resident_state_descriptor",
                return_value=dataclasses.replace(descriptor, device=torch.device("cpu"))) as build:
            with self.assertRaises(ValueError):
                decoder.bind_components(buffers, 5, owner_id=17, storage_version=3)
            build.assert_called_once_with(buffers, 5, verify_non_overlap=True,
                                          owner_id=17, storage_version=3)

    def test_wide_decode_restores_all_sixteen_reordered_slots(self):
        decoder = backend.BatchStateDecoder("cuda", max_batch_size=16)
        payloads = [_payload(i + 1, reverse=bool(i % 2)) for i in range(16)]
        buffers = self.buffers(slots=16)
        targets = list(reversed(range(16)))
        for prefetch in (False, True):
            upload = decoder.stage([decoder.prepare(p) for p in payloads], prefetch=prefetch)
            decoder.restore(upload, targets, buffers, 65).finish()
            for slot, payload in zip(targets, payloads):
                self.assert_slot_bits(buffers, slot, 65, payload)
        self.assertEqual(decoder.stats_snapshot()["restore_batches"], 2)

    def test_all_modes_partial_batch_reordered_descriptor_exact_slot_bits(self):
        decoder = backend.BatchStateDecoder("cuda")
        payloads = [_payload(rows, reverse=bool(i % 2)) for i, rows in enumerate((1, 2, 3, 5, 9, 17, 31, 65))]
        prepared = [decoder.prepare(p) for p in payloads]
        buffers = self.buffers(slots=10)
        targets = [7, 3, 8, 0, 4, 6, 2, 9]
        upload = decoder.stage(prepared, prefetch=True)
        # Background upload must not write any component at all.
        upload.wait_ready()
        self.assertTrue(all(torch.all(b == 42) for b in buffers))
        first = decoder.restore(upload, targets[:3], buffers, 65, indices=[0, 1, 2])
        first.finish()
        self.assertFalse(upload.released)
        second = decoder.restore(upload, targets[3:], buffers, 65, indices=[3, 4, 5, 6, 7])
        with mock.patch.object(torch.cuda, "synchronize", side_effect=AssertionError("device-wide sync")):
            second.finish()
            decoder.clear(targets, [p.row_count for p in payloads], buffers, 65).finish()
        self.assertTrue(upload.released)
        self.assertEqual(decoder.stats_snapshot()["prefetch_live_bytes"], 0)
        for target, payload in zip(targets, payloads):
            self.assert_slot_bits(buffers, target, 65, payload)
            for i, width in enumerate(_WIDTHS * 2):
                tail = buffers[i].view(-1, 65, width)[target, payload.row_count:]
                self.assertTrue(torch.all(tail == 0))
        for i, width in enumerate(_WIDTHS * 2):
            self.assertTrue(torch.all(buffers[i].view(-1, 65, width)[1] == 42))
        stats = decoder.stats_snapshot()
        self.assertGreater(stats["h2d_bytes"], sum(len(p.payload) for p in payloads))
        self.assertGreater(stats["decode_ms"], 0)

    def test_sparse_bitmap_boundaries_and_maximum_tile_count(self):
        decoder = backend.BatchStateDecoder("cuda", max_batch_size=1)
        for rows in (1, 7, 8, 9, 511, 512, 4096):
            payload = _payload(rows, mode=2, reverse=True)
            buffers = self.buffers(1, rows)
            upload = decoder.stage([decoder.prepare(payload)])
            decoder.restore(upload, [0], buffers, rows).finish()
            self.assert_slot_bits(buffers, 0, rows, payload)
        self.assertEqual(backend.prepare_payload(_payload(4096, mode=0)).tile_count, 944)

    def test_dense_codebook_scale_rounding_and_float_extremes(self):
        decoder = backend.BatchStateDecoder("cuda", max_batch_size=1)
        payload = _payload(17, mode=1)
        for scale in (np.float32(2**-126), np.nextafter(np.float32(0), np.float32(1)),
                      np.float32(np.finfo(np.float32).max), np.float32(0.1)):
            modified = payload
            for i in range(backend.prepare_payload(payload).tile_count):
                modified = _change_descriptor(modified, i, 8, float(scale))
            buffers = self.buffers(1, 17)
            upload = decoder.stage([decoder.prepare(modified)])
            decoder.restore(upload, [0], buffers, 17).finish()
            self.assert_slot_bits(buffers, 0, 17, modified)

    def test_corrupt_prepare_cannot_write_slots(self):
        decoder = backend.BatchStateDecoder("cuda")
        buffers = self.buffers()
        corrupt = _change_descriptor(_payload(1), 0, 6, 0xFFFFFFFF)
        with self.assertRaises(ValueError):
            decoder.prepare(corrupt)
        self.assertTrue(all(torch.all(b == 42) for b in buffers))

    def test_two_demand_slots_prefetch_budget_drop_and_concurrent_consumption(self):
        prepared = backend.prepare_payload(_payload(9))
        decoder = backend.BatchStateDecoder("cuda", max_batch_size=1, prefetch_bytes=1024)
        buffers = self.buffers(3, 9)
        a, b = decoder.stage([prepared]), decoder.stage([prepared])
        with self.assertRaises(backend.DecoderBusy):
            decoder.stage([prepared])
        decoder.restore(a, [0], buffers, 9).finish()
        decoder.restore(b, [1], buffers, 9).finish()
        self.assertTrue(a.released and b.released)
        # Exact compressed live budget, independent of demand arenas.
        size = a.gpu_bytes
        decoder.prefetch_bytes = size
        cached = decoder.stage([prepared], prefetch=True)
        cached.wait_ready()
        with self.assertRaises(backend.DecoderBusy):
            decoder.stage([prepared], prefetch=True)
        work = decoder.restore(cached, [2], buffers, 9)
        cached.drop()
        work.finish()
        decoder.drain()
        self.assertEqual(decoder.stats_snapshot()["prefetch_live_bytes"], 0)
        self.assert_slot_bits(buffers, 2, 9, prepared.payload)

    def test_cross_stream_ready_and_drop_keeps_inflight_storage_live(self):
        decoder = backend.BatchStateDecoder("cuda", max_batch_size=1)
        prepared = decoder.prepare(_payload(31))
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            buffers = self.buffers(1, 31)
            ready = torch.cuda.Event()
            ready.record(stream)
        upload = decoder.stage([prepared], prefetch=True)
        work = decoder.restore(upload, [0], buffers, 31, ready_events=[ready])
        upload.drop()
        work.finish()
        self.assertTrue(upload.released)
        self.assert_slot_bits(buffers, 0, 31, prepared.payload)

    def test_many_clear_slots_in_one_launch_and_partial_tails(self):
        decoder = backend.BatchStateDecoder("cuda")
        buffers = self.buffers(4096, 2)
        rows = [i % 3 for i in range(4096)]
        decoder.clear(range(4096), rows, buffers, 2).finish()
        for buffer, width in zip(buffers, _WIDTHS * 2):
            slots = buffer.view(4096, 2, width)
            for keep in (0, 1, 2):
                chosen = slots[torch.arange(4096, device=buffer.device) % 3 == keep]
                self.assertTrue(torch.all(chosen[:, :keep] == 42))
                self.assertTrue(torch.all(chosen[:, keep:] == 0))
        self.assertEqual(decoder.stats_snapshot()["clear_batches"], 1)

    def test_stage_and_foreground_restore_are_thread_safe(self):
        decoder = backend.BatchStateDecoder("cuda", max_batch_size=1)
        prepared = decoder.prepare(_payload(3))
        buffers = self.buffers(2, 3)
        barrier = threading.Barrier(2)
        def run(target):
            upload = decoder.stage([prepared], prefetch=True)
            barrier.wait(timeout=10)
            work = decoder.restore(upload, [target], buffers, 3)
            work.finish()
        with ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(run, [0, 1]))
        for target in (0, 1):
            self.assert_slot_bits(buffers, target, 3, prepared.payload)

    def test_overlapping_component_views_rejected_without_write(self):
        decoder = backend.BatchStateDecoder("cuda")
        buffers = list(self.buffers(1, 5))
        storage = torch.ones(5 * 3 + 1, dtype=torch.float32, device="cuda")
        buffers[0] = storage[:-1].view(5, 3)
        buffers[2] = storage[1:].view(5, 3)
        with self.assertRaisesRegex(ValueError, "overlap"):
            decoder.clear([0], [0], buffers, 5)
        self.assertTrue(torch.all(storage == 1))

    def test_decoder_device_independent_of_calling_thread_current_device(self):
        if torch.cuda.device_count() < 2:
            self.skipTest("two CUDA devices are required")
        with torch.cuda.device(0):
            decoder = backend.BatchStateDecoder("cuda:1", max_batch_size=1)
            payload = _payload(5, reverse=True)
            buffers = self.buffers(1, 7, device="cuda:1")
            upload = decoder.stage([decoder.prepare(payload)], prefetch=True)
            decoder.restore(upload, [0], buffers, 7).finish()
            decoder.clear([0], [5], buffers, 7).finish()
            self.assert_slot_bits(buffers, 0, 7, payload)
            self.assertEqual(torch.cuda.current_device(), 0)


if __name__ == "__main__":
    unittest.main()
