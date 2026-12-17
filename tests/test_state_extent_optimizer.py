import queue as queue_module
import threading
import time
import unittest
from contextlib import ExitStack, contextmanager, nullcontext
from types import SimpleNamespace
from unittest import mock

import torch

from storage.state_errors import DecoderBusy
from storage.state_quantization import StatePayload, encode_state, decode_state
from tests.helpers.legacy_state_quantization_reference import encode_state as encode_legacy_state
from strategies.tide_engine.gpu_resident_optimizer import GPUResidentAdam, _StateEncodeJob


class FakeExtentCache:
    def __init__(self):
        self.state_payloads = {}
        self.state_payloads_lock = threading.RLock()

    def attach_block_state(self, block_id, payload, *, step=0, state_version=None):
        if isinstance(payload, StatePayload):
            cached_value = payload
        else:
            cached_value = payload.detach().to("cpu").contiguous()
        version = int(state_version) if state_version is not None else 0
        with self.state_payloads_lock:
            self.state_payloads[int(block_id)] = (cached_value, int(step), version)

    def state_prefetch(self, block_ids, *, allow_storage=True):
        result = {}
        with self.state_payloads_lock:
            for block_id in block_ids:
                entry = self.state_payloads.get(int(block_id))
                if entry is not None:
                    state_value, step, version = entry
                    result[int(block_id)] = {
                        "payload": state_value,
                        "row_count": int(
                            state_value.row_count
                            if isinstance(state_value, StatePayload)
                            else state_value.shape[0]
                        ),
                        "step": int(step),
                        "version": int(version),
                    }
        return result

    def take_block_state(self, block_id):
        with self.state_payloads_lock:
            entry = self.state_payloads.pop(int(block_id), None)
        if entry is None:
            return None
        state_value, step, version = entry
        result = {"payload": state_value, "step": int(step), "version": int(version)}
        if torch.is_tensor(state_value):
            result["tensor"] = state_value
        return result

    def peek_block_state(self, block_id):
        return self.state_prefetch([block_id]).get(int(block_id))

    def take_block_state_if_match(self, block_id, *, payload, step, version):
        with self.state_payloads_lock:
            entry = self.state_payloads.get(int(block_id))
            if (entry is None or entry[0] is not payload or entry[1] != step
                    or entry[2] != version):
                return None
            return self.take_block_state(block_id)


class StateExtentOptimizerTest(unittest.TestCase):
    def setUp(self):
        self.optimizer = GPUResidentAdam(
            batch_size=2, block_size=4, capacity_blocks=4, device="cpu"
        )
        self.cache = FakeExtentCache()

    def _fill_slot(self, slot, row_count, base):
        offset = 0
        for name, _, width, _ in self.optimizer.COMPONENT_SPECS:
            avg = self.optimizer._exp_avg[name].view(
                self.optimizer._allocated_slots, self.optimizer.block_size, width
            )
            sq = self.optimizer._exp_avg_sq[name].view(
                self.optimizer._allocated_slots, self.optimizer.block_size, width
            )
            values = torch.arange(width, dtype=torch.float32) + float(base + offset)
            avg[slot, :row_count] = values
            sq[slot, :row_count] = values.square()
            offset += 1

    def test_resident_descriptor_cache_rebinds_after_storage_expansion(self):
        from storage.state_quantization_triton_batch import ResidentStateDescriptor

        optimizer = self.optimizer

        def bind(buffers, block_size, *, verify_non_overlap, owner_id, storage_version):
            return ResidentStateDescriptor(tuple(buffers), block_size, buffers[0].shape[0],
                buffers[0].shape[0] // block_size, optimizer.device,
                frozenset(b.data_ptr() for b in buffers), verify_non_overlap,
                owner_id, storage_version)

        # Exercise cache/version wiring on CPU; production binding requires CUDA.
        with mock.patch('storage.state_quantization_triton_batch.build_resident_state_descriptor',
                        side_effect=bind) as builder:
            optimizer._ensure_storage(1)
            snapshot = optimizer._get_resident_state_descriptor()
            decoder = optimizer._get_resident_state_descriptor(for_decoder=True)
            self.assertIs(snapshot, optimizer._get_resident_state_descriptor())
            self.assertIs(decoder, optimizer._get_resident_state_descriptor(for_decoder=True))
            self.assertFalse(snapshot.non_overlapping_verified)
            self.assertTrue(decoder.non_overlapping_verified)
            self.assertEqual(builder.call_count, 2)
            optimizer._ensure_storage(optimizer._allocated_slots + 1)
            for for_decoder, old in ((False, snapshot), (True, decoder)):
                rebound = optimizer._get_resident_state_descriptor(for_decoder=for_decoder)
                self.assertIsNot(rebound, old)
                self.assertEqual(rebound.storage_version, optimizer._storage_version)
                self.assertGreater(rebound.capacity_slots, old.capacity_slots)
                for tensor, previous in zip(rebound.buffers, old.buffers):
                    self.assertNotEqual(tensor.data_ptr(), previous.data_ptr())
                self.assertIs(rebound.buffers[0], optimizer._exp_avg['xyz'])
                self.assertIs(rebound.buffers[6], optimizer._exp_avg_sq['xyz'])
            self.assertEqual(builder.call_count, 4)
            self.assertEqual(len(optimizer._resident_state_descriptors), 2)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA descriptor validation required")
    def test_cuda_resident_descriptor_rebinds_actual_buffers(self):
        optimizer = GPUResidentAdam(block_size=4, device='cuda')
        try:
            optimizer._ensure_storage(1)
            old = [optimizer._get_resident_state_descriptor(for_decoder=flag)
                   for flag in (False, True)]
            optimizer._ensure_storage(2)
            for flag, previous in zip((False, True), old):
                current = optimizer._get_resident_state_descriptor(for_decoder=flag)
                self.assertIsNot(current, previous)
                self.assertTrue(current.storage_ptrs.isdisjoint(previous.storage_ptrs))
                self.assertIs(current.buffers[0], optimizer._exp_avg['xyz'])
                self.assertEqual(current.non_overlapping_verified, flag)
        finally:
            optimizer.close()

    def test_flat_snapshot_restore_round_trip(self):
        self.optimizer._ensure_storage(2)
        self.optimizer._slot_steps = [3, 7]
        self.optimizer._slot_row_counts = [4, 2]
        self.optimizer._slot_initialized = [True, True]
        self._fill_slot(1, 2, 10.0)
        expected = {
            name: (
                self.optimizer._exp_avg[name].view(
                    self.optimizer._allocated_slots, self.optimizer.block_size, width
                )[1, :2].clone(),
                self.optimizer._exp_avg_sq[name].view(
                    self.optimizer._allocated_slots, self.optimizer.block_size, width
                )[1, :2].clone(),
            )
            for name, _, width, _ in self.optimizer.COMPONENT_SPECS
        }

        flat, step = self.optimizer._snapshot_slot_flat(1, 1)
        self.assertEqual(step, 7)
        self.assertEqual(
            tuple(flat.shape), (2, 2 * self.optimizer.TOTAL_WIDTH)
        )

        for name, _, width, _ in self.optimizer.COMPONENT_SPECS:
            self.optimizer._exp_avg[name].view(
                self.optimizer._allocated_slots, self.optimizer.block_size, width
            ).zero_()
            self.optimizer._exp_avg_sq[name].view(
                self.optimizer._allocated_slots, self.optimizer.block_size, width
            ).zero_()

        self.optimizer._restore_slot_flat(1, 1, flat, 2)
        for name, _, width, _ in self.optimizer.COMPONENT_SPECS:
            restored_avg = self.optimizer._exp_avg[name].view(
                self.optimizer._allocated_slots, self.optimizer.block_size, width
            )[1, :2]
            restored_sq = self.optimizer._exp_avg_sq[name].view(
                self.optimizer._allocated_slots, self.optimizer.block_size, width
            )[1, :2]
            self.assertTrue(torch.equal(restored_avg, expected[name][0]))
            self.assertTrue(torch.equal(restored_sq, expected[name][1]))

    def test_resident_cycle_attaches_and_restores_state(self):
        self.optimizer.enable_state_extent(self.cache)
        self.optimizer.set_resident_blocks([0, 1])
        for block_id in [0, 1]:
            slot = self.optimizer._block_to_slot[block_id]
            self.optimizer._slot_row_counts[slot] = 4
            self.optimizer._slot_initialized[slot] = True
            self.optimizer._slot_steps[slot] = 5
            self._fill_slot(slot, 4, 100.0 * (block_id + 1))

        slot_zero = self.optimizer._block_to_slot[0]
        snapshot = {
            name: (
                self.optimizer._exp_avg[name].view(
                    self.optimizer._allocated_slots, self.optimizer.block_size, width
                )[slot_zero, :4].clone(),
                self.optimizer._exp_avg_sq[name].view(
                    self.optimizer._allocated_slots, self.optimizer.block_size, width
                )[slot_zero, :4].clone(),
            )
            for name, _, width, _ in self.optimizer.COMPONENT_SPECS
        }

        self.optimizer.set_resident_blocks([2, 3])
        self.assertIn(0, self.cache.state_payloads)
        self.assertIn(1, self.cache.state_payloads)

        self.optimizer.set_resident_blocks([0, 1])
        slot = self.optimizer._block_to_slot[0]
        self.assertNotIn(0, self.cache.state_payloads)
        self.assertNotIn(1, self.cache.state_payloads)
        for name, _, width, _ in self.optimizer.COMPONENT_SPECS:
            restored_avg = self.optimizer._exp_avg[name].view(
                self.optimizer._allocated_slots, self.optimizer.block_size, width
            )[slot, :4]
            restored_sq = self.optimizer._exp_avg_sq[name].view(
                self.optimizer._allocated_slots, self.optimizer.block_size, width
            )[slot, :4]
            self.assertTrue(torch.equal(restored_avg, snapshot[name][0]))
            self.assertTrue(torch.equal(restored_sq, snapshot[name][1]))

    def test_quantized_resident_cycle_keeps_payload_opaque_until_restore(self):
        self.optimizer.enable_state_extent(
            self.cache,
            quantization="int8",
            qtile_size=512,
        )
        self.optimizer.set_resident_blocks([0])
        slot = self.optimizer._block_to_slot[0]
        self.optimizer._slot_row_counts[slot] = 4
        self.optimizer._slot_initialized[slot] = True
        self.optimizer._slot_steps[slot] = 9
        self._fill_slot(slot, 4, 2.0)

        self.optimizer.set_resident_blocks([1])
        self.optimizer.wait_for_state_encode([0])
        cached = self.cache.state_payloads[0][0]
        self.assertIsInstance(cached, StatePayload)
        self.assertEqual(cached.codec, "fixed_int8_v1")

        self.optimizer.set_resident_blocks([0])
        restored_slot = self.optimizer._block_to_slot[0]
        self.assertEqual(self.optimizer._slot_row_counts[restored_slot], 4)
        self.assertEqual(self.optimizer._slot_steps[restored_slot], 9)
        self.assertTrue(
            torch.isfinite(
                self.optimizer._exp_avg["xyz"]
                .view(self.optimizer._allocated_slots, self.optimizer.block_size, 3)[
                    restored_slot, :4
                ]
            ).all()
        )


class BatchedRestoreTest(unittest.TestCase):
    def make_optimizer(self, count=10):
        optimizer = GPUResidentAdam(block_size=4, capacity_blocks=count, device="cpu")
        cache = FakeExtentCache()
        optimizer.enable_state_extent(cache)
        optimizer._ensure_storage(count)
        for buffers in (optimizer._exp_avg, optimizer._exp_avg_sq):
            for value in buffers.values():
                value.fill_(77)
        return optimizer, cache

    def test_corrupt_payload_fails_before_any_write_in_target_batch(self):
        optimizer, cache = self.make_optimizer()
        good = encode_legacy_state(torch.ones(2, 118), quantization="fp16")
        cache.attach_block_state(0, good, step=4)
        from dataclasses import replace
        bad = replace(good, payload=good.payload[:-1])
        cache.attach_block_state(1, bad, step=4)
        with self.assertRaises(ValueError):
            optimizer.set_resident_blocks([0, 1])
        self.assertTrue(optimizer._residency_corrupted)
        self.assertEqual(set(cache.state_payloads), {0, 1})
        for buffers in (optimizer._exp_avg, optimizer._exp_avg_sq):
            for value in buffers.values():
                self.assertTrue(torch.all(value == 77))
        optimizer.close()

    def _gpu_contract_case(self, busy=False):
        optimizer, cache = self.make_optimizer(18)
        for block in range(18):
            cache.attach_block_state(block, encode_legacy_state(torch.ones(2, 118) * (block + 1), quantization="fp16"), step=4)
        log = []

        class Pending:
            stats = {"decode_ms": .5, "h2d_ms": .01}

            def __init__(self, name, action):
                self.name, self.action = name, action

            def finish(self):
                log.append(("finish", self.name))
                self.action()

        class Upload:
            stats = {"h2d_ms": .1, "pack_ms": .01}

            def __init__(self, prepared):
                self.prepareds = prepared

        class Decoder:
            def __init__(self):
                self.busy_calls = {"stage16", "stage2", "restore16", "clear"} if busy else set()

            def maybe_busy(self, key):
                if key in self.busy_calls:
                    self.busy_calls.remove(key)
                    log.append(("busy", key))
                    raise DecoderBusy("another thread owns bounded stage")

            def drain(self):
                log.append(("drain", 0))

            def prepare(self, value):
                from types import SimpleNamespace
                return SimpleNamespace(supported=True, payload=value)

            def stage(self, prepared, *, prefetch):
                self.maybe_busy(f"stage{len(prepared)}")
                log.append(("stage", len(prepared)))
                return Upload(prepared)

            def restore(self, uploaded, slots, buffers, block_size, *, indices, ready_events):
                self.maybe_busy(f"restore{len(slots)}")
                log.append(("restore", len(slots)))

                def write():
                    for slot, index in zip(slots, indices):
                        flat = decode_state(uploaded.prepareds[index].payload)
                        offset = 0
                        for component, (_, _, width, _) in enumerate(optimizer.COMPONENT_SPECS):
                            for moment in range(2):
                                buffers[component + 6 * moment].view(-1, 4, width)[slot, :2].copy_(
                                    flat[:, moment * 59 + offset:moment * 59 + offset + width])
                            offset += width
                return Pending(len(slots), write)

            def clear(self, slots, rows, buffers, block_size, *, ready_events):
                self.maybe_busy("clear")
                log.append(("clear", len(slots)))

                def clear():
                    for slot, row in zip(slots, rows):
                        for component, (_, _, width, _) in enumerate(optimizer.COMPONENT_SPECS):
                            for moment in range(2):
                                buffers[component + 6 * moment].view(-1, 4, width)[slot, row:].zero_()
                return Pending("clear", clear)

        with mock.patch.object(optimizer, "_use_batch_state_decoding", return_value=True), \
                mock.patch.object(optimizer, "_get_state_batch_decoder", return_value=Decoder()), \
                mock.patch.object(optimizer, "_get_resident_state_descriptor", side_effect=lambda **_: (
                    [optimizer._exp_avg[n] for n, *_ in optimizer.COMPONENT_SPECS]
                    + [optimizer._exp_avg_sq[n] for n, *_ in optimizer.COMPONENT_SPECS])), \
                mock.patch("torch.cuda.Event"), mock.patch("torch.cuda.current_stream"):
            optimizer.set_resident_blocks(list(range(18)), target_iteration=64)
        if not busy:
            self.assertLess(log.index(("stage", 2)), log.index(("finish", 16)))
        else:
            self.assertEqual({item[1] for item in log if item[0] == "busy"},
                             {"stage16", "stage2", "restore16", "clear"})
            self.assertGreaterEqual(sum(item[0] == "drain" for item in log), 2)
            self.assertLess(log.index(("finish", 16)), log.index(("stage", 2)))
        self.assertEqual([item for item in log if item[0] == "clear"], [("clear", 18)])
        self.assertEqual(cache.state_payloads, {})
        for block, slot in optimizer._block_to_slot.items():
            self.assertTrue(torch.all(optimizer._exp_avg["xyz"].view(-1, 4, 3)[slot, :2] == block + 1))
            self.assertTrue(torch.all(optimizer._exp_avg["xyz"].view(-1, 4, 3)[slot, 2:] == 0))
        self.assertGreater(optimizer.get_stats()["state_decode_ms"], 0)
        self.assertGreater(optimizer.get_stats()["state_admit_h2d_ms"], 0)
        optimizer.close()

    def test_gpu_contract_pipelines_two_batches_and_clears_once(self):
        self._gpu_contract_case()

    def test_busy_stage_restore_and_clear_progress_without_poisoning(self):
        self._gpu_contract_case(busy=True)


    def test_decode_backend_environment_cannot_change_fixed_gpu_path(self):
        module = "strategies.tide_engine.gpu_resident_optimizer"
        for backend, prefetch in (("torch", "gpu_compressed"), ("auto", "off")):
            with self.subTest(backend=backend, prefetch=prefetch), \
                    mock.patch.dict("os.environ", {"TIDE_STATE_DECODE_BACKEND": backend,
                                                  "TIDE_STATE_PREFETCH": prefetch}), \
                    mock.patch(module + ".triton", object()), \
                    mock.patch("torch.cuda.is_available", return_value=False):
                optimizer = GPUResidentAdam(device="cuda")
                optimizer._state_quantization = "int8"
                self.assertTrue(optimizer._use_batch_state_decoding())
                self.assertIsNone(optimizer._state_batch_decoder)
                self.assertIsNone(optimizer._state_prefetch_manager)
                optimizer.close()

    def test_conditional_take_preserves_new_attachment_during_restore(self):
        optimizer, cache = self.make_optimizer()
        old = torch.ones(2, 118)
        new = torch.ones(2, 118) * 9
        cache.attach_block_state(0, old, step=3, state_version=1)
        original = optimizer._restore_slot_payload

        def restore(*args):
            original(*args)
            cache.attach_block_state(0, new, step=4, state_version=2)

        with mock.patch.object(optimizer, "_restore_slot_payload", side_effect=restore):
            with self.assertRaisesRegex(RuntimeError, "changed during restore"):
                optimizer.set_resident_blocks([0])
        self.assertTrue(optimizer._residency_corrupted)
        self.assertEqual(optimizer._block_to_slot, {})
        self.assertEqual(cache.state_payloads[0][1:], (4, 2))
        self.assertTrue(torch.equal(cache.state_payloads[0][0], new))
        optimizer.close()

    def test_claim_is_returned_if_eviction_snapshot_fails_before_restore(self):
        from contextlib import nullcontext
        optimizer, cache = self.make_optimizer()
        optimizer.set_resident_blocks([0])
        slot = optimizer._block_to_slot[0]
        optimizer._slot_initialized[slot] = True
        optimizer._slot_row_counts[slot] = 2
        ticket = object()
        manager = mock.Mock()
        manager.demand.side_effect = nullcontext
        manager.claim.return_value = {1: ticket}
        optimizer._state_prefetch_manager = manager
        with mock.patch.object(optimizer, "_snapshot_slot_payload", side_effect=RuntimeError("snapshot failed")):
            with self.assertRaisesRegex(RuntimeError, "snapshot failed"):
                optimizer.set_resident_blocks([1], target_iteration=64)
        manager.release.assert_called_once_with([ticket])
        self.assertEqual(optimizer._state_admission_claims, {})
        optimizer.close()

    def test_failed_restore_drops_unconsumed_demand_upload(self):
        from types import SimpleNamespace
        optimizer, cache = self.make_optimizer()
        cache.attach_block_state(0, encode_legacy_state(torch.ones(2, 118), quantization="fp16"), step=4)

        class Upload:
            dropped = False

            def drop(self):
                self.dropped = True

        upload = Upload()
        decoder = mock.Mock()
        decoder.prepare.return_value = SimpleNamespace(supported=True)
        decoder.stage.return_value = upload
        decoder.restore.side_effect = RuntimeError("restore submit failed")
        # This test injects a decoder-submit failure into a CPU optimizer. Keep
        # the new CUDA-only descriptor construction at the same fake boundary.
        descriptor = object()
        with mock.patch.object(optimizer, "_use_batch_state_decoding", return_value=True), \
                mock.patch.object(optimizer, "_get_state_batch_decoder", return_value=decoder), \
                mock.patch.object(optimizer, "_get_resident_state_descriptor", return_value=descriptor):
            with self.assertRaisesRegex(RuntimeError, "restore submit failed"):
                optimizer.set_resident_blocks([0])
        decoder.restore.assert_called_once()
        self.assertIs(decoder.restore.call_args.args[2], descriptor)
        self.assertTrue(upload.dropped)
        self.assertTrue(optimizer._residency_corrupted)
        self.assertIn(0, cache.state_payloads)
        optimizer.close()


class RestoreSchedulingTest(unittest.TestCase):
    """Exercise CUDA scheduling contracts without requiring a CUDA runtime."""

    class Event:
        def __init__(self, *args, **kwargs):
            self.ready = False
            self.recorded_on = None
            self.synchronizations = 0
            self.log = None

        def record(self, stream):
            self.recorded_on = stream
            if self.log is not None:
                self.log.append(('event_record', self))

        def query(self):
            return self.ready

        def synchronize(self):
            self.synchronizations += 1
            self.ready = True

    class Cache(FakeExtentCache):
        def __init__(self):
            super().__init__()
            self.peek_calls, self.fetch_calls, self.consume_calls = [], [], []

        def peek_block_states(self, blocks):
            self.peek_calls.append(list(blocks))
            return {b: dict(payload=v, step=s, version=n)
                    for b, (v, s, n) in self.state_payloads.items() if b in blocks}

        def state_prefetch(self, blocks, **kwargs):
            self.fetch_calls.append(list(blocks))
            return super().state_prefetch(blocks, **kwargs)

        def consume_block_states_if_match(self, records):
            self.consume_calls.append(dict(records))
            for block, record in records.items():
                taken = self.take_block_state_if_match(block, payload=record['payload'],
                    step=record.get('step', 0), version=record.get('version', 0))
                if taken is None and block in self.state_payloads:
                    raise RuntimeError('optimizer state changed during consume')

        def state_payload_stats(self):
            return len(self.state_payloads), sum(v.compressed_size
                for v, _, _ in self.state_payloads.values())

    class Decoder:
        def __init__(self, owner):
            self.owner = owner
            self.pending, self.restores, self.clears, self.log = [], [], [], []
            self.decode_stream = mock.Mock()
            self.decode_stream.wait_event.side_effect = lambda event: self.log.append(('wait_event', event))
            self.busy_after = None

        def prepare(self, payload):
            return SimpleNamespace(supported=True, payload=payload)

        def stage(self, prepareds, *, prefetch):
            return SimpleUpload(prepareds)

        def _pending(self, name):
            owner = self

            class Pending:
                stats = dict(decode_ms=.5, clear_ms=.2, h2d_ms=.1)

                def __init__(self):
                    self.done_event = RestoreSchedulingTest.Event()
                    self.finishes = 0

                def poll(self):
                    return self.done_event.query()

                def finish(self):
                    self.finishes += 1
                    self.done_event.ready = True
                    owner.log.append(('finish', name))

            pending = Pending()
            self.pending.append(pending)
            return pending

        def restore(self, uploaded, slots, buffers, block_size, *, indices, ready_events):
            if self.busy_after == len(self.restores):
                self.busy_after = None
                self.log.append(('busy', len(self.restores)))
                raise DecoderBusy('map slots temporarily exhausted')
            self.restores.append((list(slots), ready_events))
            self.log.append(('restore', len(self.restores)))
            return self._pending('restore')

        def clear(self, slots, rows, buffers, block_size, *, ready_events):
            self.clears.append((list(slots), list(rows), ready_events))
            self.log.append(('clear', len(slots)))
            return self._pending('clear')

        def drain(self):
            self.log.append(('drain', 0))

    @contextmanager
    def restored(self, rows=(4,), *, prefetch=False, defer=True, busy_after=None, cuda_ready=False, optimizer_cls=GPUResidentAdam, decoder_cls=None, payloads=None, batch_decode=True):
        optimizer = optimizer_cls(block_size=4, capacity_blocks=len(rows), device='cpu')
        cache = self.Cache()
        optimizer.enable_state_extent(cache)
        optimizer._ensure_storage(len(rows))
        decoder = (decoder_cls or self.Decoder)(self)
        decoder.busy_after = busy_after
        tickets = {}
        for block, count in enumerate(rows):
            if count is None:
                continue
            payload = (payloads[block] if payloads is not None and block in payloads
                       else encode_legacy_state(torch.ones(count, 118), quantization='fp16'))
            cache.attach_block_state(block, payload, step=4, state_version=2)
            if prefetch is True or (prefetch and block < int(prefetch)):
                record = dict(payload=payload, step=4, version=2)
                prepared = decoder.prepare(payload)
                tickets[block] = SimpleNamespace(record=record, prepared=prepared,
                    uploaded=SimpleUpload([prepared]), index=0)
        manager = mock.Mock()
        manager.demand.side_effect = nullcontext
        manager.claim.return_value = tickets
        optimizer._state_prefetch_manager = manager
        stream = mock.Mock()
        events = []

        def event(*args, **kwargs):
            value = self.Event()
            value.log = decoder.log
            events.append(value)
            return value

        restore_payload = optimizer._restore_slot_payload

        def fallback_write(*args, **kwargs):
            restore_payload(*args, **kwargs)
            decoder.log.append(('fallback', args[0]))

        with ExitStack() as stack:
            stack.enter_context(mock.patch.object(optimizer, 'wait_for_state_encode',
                                                 wraps=optimizer.wait_for_state_encode))
            if cuda_ready:
                stack.enter_context(mock.patch.object(optimizer, 'device', torch.device('cuda')))
            stack.enter_context(mock.patch.object(optimizer, '_finish_state_stream',
                side_effect=lambda: decoder.log.append(('finish_current', 0))))
            stack.enter_context(mock.patch.object(optimizer, '_restore_slot_payload', side_effect=fallback_write))
            stack.enter_context(mock.patch.object(optimizer, '_use_batch_state_decoding', return_value=batch_decode))
            stack.enter_context(mock.patch.object(optimizer, '_get_state_batch_decoder', return_value=decoder))
            stack.enter_context(mock.patch.object(optimizer, '_get_resident_state_descriptor',
                side_effect=lambda **_: ([optimizer._exp_avg[n] for n, *_ in optimizer.COMPONENT_SPECS]
                    + [optimizer._exp_avg_sq[n] for n, *_ in optimizer.COMPONENT_SPECS])))
            stack.enter_context(mock.patch('torch.cuda.Event', side_effect=event))
            stack.enter_context(mock.patch('torch.cuda.current_stream', return_value=stream))
            optimizer.set_resident_blocks(list(range(len(rows))), target_iteration=64,
                                          defer_restore_wait=defer)
            try:
                yield optimizer, cache, decoder, stream, events, manager
            finally:
                optimizer.close()

    @contextmanager
    def restored_fallback(self, dtype, mixed, *, defer, encoded=False, cuda_ready=False, batch_decode=True):
        flat = torch.arange(4 * 118, dtype=torch.float32).reshape(4, 118).div_(8).to(dtype)
        fallback = (encode_legacy_state(flat, quantization='fp16' if dtype == torch.float16 else 'off')
                    if encoded else flat)
        payloads = {0: fallback}
        if mixed:
            payloads[1] = encode_legacy_state(torch.ones(4, 118), quantization='int8_dynamic')

        class Decoder(self.Decoder):
            def prepare(self, payload):
                plan = super().prepare(payload)
                plan.supported = payload is not fallback
                return plan

        with self.restored((4,) * len(payloads), defer=defer, payloads=payloads,
                           decoder_cls=Decoder, cuda_ready=cuda_ready, batch_decode=batch_decode) as case:
            yield case, flat

    def test_full_row_fallback_sync_finishes_current_stream_after_decodes(self):
        for dtype in (torch.float32, torch.float16):
            for mixed in (False, True):
                for encoded in (False, True):
                    with self.subTest(dtype=dtype, mixed=mixed, encoded=encoded), self.restored_fallback(
                            dtype, mixed, defer=False, encoded=encoded) as (case, flat):
                        optimizer, cache, decoder, _, events, _ = case
                        optimizer._finish_state_stream.assert_called_once_with()
                        self.assertEqual(decoder.log[-1], ('finish_current', 0))
                        self.assertEqual(len(decoder.restores), int(mixed))
                        self.assertTrue(all(p.finishes == 1 for p in decoder.pending))
                        self.assertEqual(decoder.clears, [])
                        self.assertEqual(events, [])
                        self.assertEqual(cache.state_payloads, {})
                        actual, _ = optimizer._snapshot_slot_flat(0, optimizer._block_to_slot[0])
                        torch.testing.assert_close(actual, flat.float(), rtol=0, atol=0)

    def test_full_row_fallback_without_decoder_finishes_current_stream(self):
        for dtype in (torch.float32, torch.float16):
            with self.subTest(dtype=dtype), self.restored_fallback(
                    dtype, False, defer=True, batch_decode=False) as (case, _):
                optimizer, _, _, _, events, _ = case
                optimizer._finish_state_stream.assert_called_once_with()
                self.assertEqual(events, [])
                self.assertFalse(optimizer._deferred_state_restores)

    def test_full_row_fallback_deferred_orders_events_and_drains(self):
        for dtype in (torch.float32, torch.float16):
            for mixed in (False, True):
                for encoded in (False, True):
                    with self.subTest(dtype=dtype, mixed=mixed, encoded=encoded), self.restored_fallback(
                            dtype, mixed, defer=True, encoded=encoded) as (case, flat):
                        optimizer, cache, decoder, stream, events, manager = case
                        fallback_event, marker = events
                        self.assertIs(fallback_event.recorded_on, stream)
                        decoder.decode_stream.wait_event.assert_called_once_with(fallback_event)
                        self.assertIs(marker, optimizer._pending_restore_event)
                        self.assertIs(marker.recorded_on, decoder.decode_stream)
                        self.assertLess(decoder.log.index(('fallback', 0)),
                                        decoder.log.index(('event_record', fallback_event)))
                        self.assertLess(decoder.log.index(('event_record', fallback_event)),
                                        decoder.log.index(('wait_event', fallback_event)))
                        self.assertLess(decoder.log.index(('wait_event', fallback_event)),
                                        decoder.log.index(('event_record', marker)))
                        optimizer._finish_state_stream.assert_not_called()
                        self.assertEqual(len(decoder.restores), int(mixed))
                        self.assertTrue(all(p.finishes == 0 for p in decoder.pending))
                        self.assertEqual(decoder.clears, [])
                        self.assertEqual(cache.state_payloads, {})
                        optimizer._finish_deferred_state_restores()
                        self.assertEqual(fallback_event.synchronizations, 1)
                        self.assertEqual(marker.synchronizations, 1)
                        self.assertTrue(all(p.finishes == 1 for p in decoder.pending))
                        self.assertFalse(optimizer._deferred_state_restores)
                        self.assertIsNone(optimizer._pending_restore_event)
                        self.assertTrue(manager.add.called)
                        actual, _ = optimizer._snapshot_slot_flat(0, optimizer._block_to_slot[0])
                        torch.testing.assert_close(actual, flat.float(), rtol=0, atol=0)

    def test_fallback_poll_keeps_marker_until_current_stream_completes(self):
        with self.restored_fallback(torch.float32, True, defer=True, cuda_ready=True) as (case, _):
            optimizer, _, decoder, stream, events, _ = case
            ready, fallback_event, marker = events
            self.assertIs(ready.recorded_on, stream)
            self.assertIs(fallback_event.recorded_on, stream)
            self.assertLess(decoder.log.index(('event_record', ready)),
                            decoder.log.index(('fallback', 0)))
            for pending in decoder.pending:
                pending.done_event.ready = True
            optimizer._poll_deferred_state_restores()
            self.assertEqual(len(optimizer._deferred_state_restores), 1)
            self.assertIs(optimizer._pending_restore_event, marker)
            self.assertEqual(fallback_event.synchronizations, 0)
            fallback_event.ready = True
            optimizer._poll_deferred_state_restores()
            self.assertFalse(optimizer._deferred_state_restores)
            self.assertIsNone(optimizer._pending_restore_event)
            self.assertEqual(marker.synchronizations, 0)

    def test_full_rows_skip_clear_and_partial_or_missing_rows_only_clear_tail(self):
        for rows, expected in (((4, 4), []), ((4, 2, None), [0, 2])):
            with self.subTest(rows=rows), self.restored(rows, defer=False) as case:
                optimizer, cache, decoder, _, _, _ = case
                actual = [row for _, values, _ in decoder.clears for row in values]
                self.assertEqual(sorted(actual), expected)
                self.assertEqual(len(decoder.clears), int(bool(expected)))
                self.assertEqual(cache.state_payloads, {})

    def test_twenty_misses_use_one_fetch_peek_consume_and_encode_wait(self):
        with self.restored((4,) * 20, defer=False) as case:
            optimizer, cache, decoder, _, _, _ = case
            optimizer.wait_for_state_encode.assert_called_once_with(list(range(20)))
            self.assertEqual(cache.peek_calls, [list(range(20))])
            self.assertEqual(cache.fetch_calls, [list(range(20))])
            self.assertEqual(len(cache.consume_calls), 1)
            self.assertEqual(set(cache.consume_calls[0]), set(range(20)))
            self.assertEqual([len(slots) for slots, _ in decoder.restores], [16, 4])

    def test_one_stream_ready_event_is_shared_by_all_restores_and_clear(self):
        with self.restored((2,) * 20, cuda_ready=True) as case:
            _, _, decoder, stream, events, _ = case
            ready_lists = [ready for _, ready in decoder.restores]
            ready_lists += [ready for _, _, ready in decoder.clears]
            ready = ready_lists[0][0]
            self.assertTrue(all(value == [ready] for value in ready_lists))
            self.assertIs(ready.recorded_on, stream)
            self.assertEqual(sum(event.recorded_on is stream for event in events), 1)

    def test_incremental_payload_stats_avoid_cache_walk(self):
        optimizer = GPUResidentAdam(device='cpu')
        cache = self.Cache()
        optimizer.enable_state_extent(cache)
        with mock.patch.object(cache, 'state_payload_stats', return_value=(7, 1234)) as stats:
            optimizer._update_persistent_state_stats()
            stats.assert_called_once_with()
            self.assertEqual(optimizer._stats['persistent_state_blocks'], 7)
            self.assertEqual(optimizer._stats['persistent_state_bytes'], 1234)
        optimizer.close()

    def test_prefetch_hits_queue_back_to_back_and_busy_retry_finishes_oldest(self):
        for busy_after in (None, 8):
            with self.subTest(busy_after=busy_after), self.restored(
                    (4,) * 24, prefetch=True, busy_after=busy_after) as case:
                _, cache, decoder, _, _, manager = case
                self.assertEqual(len(decoder.restores), 24)
                self.assertEqual(cache.fetch_calls, [])
                if busy_after is None:
                    self.assertFalse(any(p.finishes for p in decoder.pending))
                else:
                    self.assertLess(decoder.log.index(('finish', 'restore')),
                                    decoder.log.index(('restore', 9)))
                self.assertEqual(cache.state_payloads, {})
                self.assertTrue(any(c.kwargs.get('consumed') for c in manager.release.call_args_list))

    def test_clear_busy_advances_past_many_prefetch_flights_to_free_demand_slot(self):
        class BoundedDecoder(self.Decoder):
            clear_retries = 0

            def stage(self, prepareds, *, prefetch):
                uploaded = super().stage(prepareds, prefetch=prefetch)
                uploaded.demand = not prefetch
                return uploaded

            def restore(self, uploaded, *args, **kwargs):
                if sum(not p.finishes for p in self.pending) >= 64:
                    raise DecoderBusy('all 64 map slots are occupied')
                pending = super().restore(uploaded, *args, **kwargs)
                pending.demand = getattr(uploaded, 'demand', False)
                return pending

            def clear(self, *args, **kwargs):
                if sum(getattr(p, 'demand', False) and not p.finishes for p in self.pending) >= 2:
                    self.clear_retries += 1
                    raise DecoderBusy('clear needs one of the two demand arenas')
                return super().clear(*args, **kwargs)

        # Fill the 64 map slots, then both 16-block demand arenas.
        with self.restored((2,) * 96, prefetch=64, decoder_cls=BoundedDecoder) as case:
            optimizer, cache, decoder, _, _, _ = case
            self.assertEqual(len(decoder.restores), 66)
            self.assertGreater(decoder.clear_retries, 3)
            self.assertEqual(len(decoder.clears), 1)
            self.assertFalse(optimizer._residency_corrupted)
            self.assertEqual(cache.state_payloads, {})
            self.assertTrue(optimizer._deferred_state_restores)
            demands = [p for p in decoder.pending if getattr(p, 'demand', False)]
            self.assertEqual(len(demands), 2)
            self.assertTrue(demands[0].finishes)
            self.assertFalse(demands[1].finishes)

    def test_deferred_step_waits_on_stream_and_poll_does_not_block(self):
        from tests.test_resident_optimizer_checkpoint import _gaussians
        with self.restored((2,)) as case:
            optimizer, _, decoder, stream, _, _ = case
            pending_event = optimizer._pending_restore_event
            self.assertIs(pending_event.recorded_on, decoder.decode_stream)
            self.assertTrue(decoder.clears)
            self.assertTrue(all(p.finishes == 0 for p in decoder.pending))
            model = _gaussians(rows=2)
            model.gpu_working_set_manager.loaded_blocks = [0]
            model.gpu_working_set_manager.block_to_gpu_slice = {0: slice(0, 2)}
            with mock.patch.object(optimizer, '_component_step') as update:
                optimizer.step(1, model, torch.tensor([0]), {
                    name: torch.zeros(2, width) for name, _, width, _ in optimizer.COMPONENT_SPECS})
            self.assertEqual(update.call_count, 6)
            stream.wait_event.assert_called_with(pending_event)
            self.assertTrue(all(p.finishes == 0 for p in decoder.pending))
            self.assertEqual(pending_event.synchronizations, 0)
            pending_event.ready = True
            for pending in decoder.pending:
                pending.done_event.ready = True
            optimizer._poll_deferred_state_restores()
            self.assertFalse(optimizer._deferred_state_restores)
            self.assertEqual(pending_event.synchronizations, 0)


    def test_empty_step_then_cpu_boundaries_finish_deferred_restores(self):
        for boundary in ('set_resident_blocks', 'export_persistent_state', 'drain_state_prefetch',
                         'flush_persistent_state', 'state_prefetch_runtime_status', '_ensure_storage',
                         '_snapshot_slot_flat', '_snapshot_slot_payload', '_snapshot_slot_state', 'close'):
            with self.subTest(boundary=boundary), self.restored((2,)) as case:
                optimizer, _, decoder, _, _, _ = case
                optimizer.step(1, None, torch.empty(0, dtype=torch.long), {})
                self.assertTrue(all(p.finishes == 0 for p in decoder.pending))
                if boundary == 'set_resident_blocks':
                    optimizer.set_resident_blocks([0])
                elif boundary == 'export_persistent_state':
                    optimizer.export_persistent_state('unused-for-extent-mode')
                elif boundary == '_ensure_storage':
                    optimizer._ensure_storage(1)
                elif boundary.startswith('_snapshot_slot_'):
                    getattr(optimizer, boundary)(0, optimizer._block_to_slot[0])
                elif boundary == 'state_prefetch_runtime_status':
                    optimizer._state_prefetch_manager = None
                    optimizer.state_prefetch_runtime_status()
                else:
                    getattr(optimizer, boundary)()
                self.assertTrue(all(p.finishes for p in decoder.pending))
                self.assertFalse(optimizer._deferred_state_restores)
                self.assertIsNone(optimizer._pending_restore_event)


class SimpleUpload:
    def __init__(self, prepareds):
        self.prepareds = prepareds
        self.stats = dict(h2d_ms=.1, pack_ms=.01)

    def drop(self):
        pass


class BackgroundEncodeTest(unittest.TestCase):
    """Eviction only submits; a worker encodes and attaches; waits are metered."""

    def setUp(self):
        self.optimizer = GPUResidentAdam(
            batch_size=2, block_size=4, capacity_blocks=4, device="cpu"
        )
        self.cache = FakeExtentCache()
        self.addCleanup(self.optimizer.close)

    def _fill_slot(self, slot, row_count, base):
        offset = 0
        for name, _, width, _ in self.optimizer.COMPONENT_SPECS:
            avg = self.optimizer._exp_avg[name].view(
                self.optimizer._allocated_slots, self.optimizer.block_size, width
            )
            sq = self.optimizer._exp_avg_sq[name].view(
                self.optimizer._allocated_slots, self.optimizer.block_size, width
            )
            values = torch.arange(width, dtype=torch.float32) + float(base + offset)
            avg[slot, :row_count] = values
            sq[slot, :row_count] = values.square()
            offset += 1

    def _make_resident(self, block_id, rows=4, step=5):
        slot = self.optimizer._block_to_slot[block_id]
        self.optimizer._slot_row_counts[slot] = rows
        self.optimizer._slot_initialized[slot] = True
        self.optimizer._slot_steps[slot] = step
        self._fill_slot(slot, rows, 10.0 * (block_id + 1))

    def test_worker_attaches_payload_and_reports_counters(self):
        self.optimizer.enable_state_extent(
            self.cache, quantization="int8", qtile_size=512
        )
        self.optimizer.set_resident_blocks([0])
        self._make_resident(0)
        self.optimizer.set_resident_blocks([1])

        self.optimizer.wait_for_state_encode([0])
        cached = self.cache.state_payloads[0][0]
        self.assertIsInstance(cached, StatePayload)
        stats = self.optimizer.get_stats()
        self.assertEqual(stats["encode_blocks"], 1)
        self.assertGreater(stats["state_encode_ms"], 0.0)
        self.assertEqual(stats["encode_errors"], 0)
        self.assertEqual(stats["encode_sync_fallbacks"], 0)
        self.assertEqual(stats["state_raw_bytes"], 4 * 118 * 4)

    def test_admission_waits_for_in_flight_encode(self):
        from strategies.tide_engine import gpu_resident_optimizer as optimizer_module

        self.optimizer.enable_state_extent(
            self.cache, quantization="int8", qtile_size=512
        )
        self.optimizer.set_resident_blocks([0])
        self._make_resident(0, step=9)

        original = optimizer_module.encode_state

        def slow_encode(*args, **kwargs):
            time.sleep(0.25)
            return original(*args, **kwargs)

        with mock.patch.object(
            optimizer_module, "encode_state", side_effect=slow_encode
        ):
            self.optimizer.set_resident_blocks([1])
            self.optimizer.set_resident_blocks([0])

        deltas = self.optimizer.take_state_timing_deltas()
        self.assertGreater(deltas["encode_wait_ms"], 0.0)
        stats = self.optimizer.get_stats()
        self.assertGreaterEqual(stats["encode_wait_blocks"], 1)
        slot = self.optimizer._block_to_slot[0]
        self.assertEqual(self.optimizer._slot_steps[slot], 9)

    def test_queue_full_encodes_inline_without_losing_state(self):
        self.optimizer.enable_state_extent(
            self.cache,
            quantization="int8",
            qtile_size=512,
            encode_queue_size=1,
            encode_backpressure="sync",
        )
        self.optimizer.set_resident_blocks([0])
        self._make_resident(0, step=4)

        # Stop the worker so the queue can stay full with no consumer, then
        # swap in a queue whose pending work is already accounted for.
        self.optimizer._stop_state_encode_worker()
        stalled = queue_module.Queue(maxsize=1)
        stalled.put(object())
        stalled.task_done()
        self.optimizer._state_encode_queue = stalled

        self.optimizer.set_resident_blocks([1])
        self.assertIn(0, self.cache.state_payloads)
        stats = self.optimizer.get_stats()
        self.assertEqual(stats["encode_sync_fallbacks"], 1)
        self.assertEqual(stats["encode_blocks"], 1)
        self.optimizer._state_encode_queue = None

    def test_failed_encode_is_kept_and_blocks_admission(self):
        from strategies.tide_engine import gpu_resident_optimizer as optimizer_module

        self.optimizer.enable_state_extent(
            self.cache, quantization="int8", qtile_size=512
        )
        self.optimizer.set_resident_blocks([0])
        self._make_resident(0, step=9)

        with mock.patch.object(
            optimizer_module, "encode_state", side_effect=RuntimeError("boom")
        ):
            self.optimizer.set_resident_blocks([1])
            with self.assertRaises(RuntimeError):
                self.optimizer.wait_for_state_encode([0])
            with self.assertRaises(RuntimeError):
                self.optimizer.set_resident_blocks([0])

        stats = self.optimizer.get_stats()
        self.assertEqual(stats["encode_errors"], 1)
        self.assertNotIn(0, self.cache.state_payloads)

    def test_sync_fallback_completes_waiting_threads(self):
        from strategies.tide_engine import gpu_resident_optimizer as optimizer_module

        self.optimizer.enable_state_extent(
            self.cache,
            quantization="int8",
            qtile_size=512,
            encode_queue_size=1,
            encode_backpressure="sync",
        )
        self.optimizer.set_resident_blocks([0])
        self._make_resident(0, step=3)
        self.optimizer._stop_state_encode_worker()
        stalled = queue_module.Queue(maxsize=1)
        stalled.put(object())
        stalled.task_done()
        self.optimizer._state_encode_queue = stalled

        original = optimizer_module.encode_state
        waiter_result = []
        waiter_holder = {}

        def waiting_encode(state, *, quantization, qtile_size):
            waiter = threading.Thread(
                target=lambda: waiter_result.append(
                    self.optimizer.wait_for_state_encode([0])
                )
            )
            waiter.daemon = True
            waiter.start()
            waiter_holder["thread"] = waiter
            time.sleep(0.05)
            # The inline encode has not finished, so the waiter must still be
            # blocked rather than returning on a job that never completes.
            self.assertEqual(waiter_result, [])
            return original(state, quantization=quantization, qtile_size=qtile_size)

        with mock.patch.object(
            optimizer_module, "encode_state", side_effect=waiting_encode
        ):
            self.optimizer.set_resident_blocks([1])

        waiter_holder["thread"].join(timeout=5.0)
        self.assertEqual(len(waiter_result), 1)
        self.assertIn(0, self.cache.state_payloads)
        self.optimizer._state_encode_queue = None

    def test_close_drains_pending_encodes(self):
        self.optimizer.enable_state_extent(
            self.cache, quantization="int8", qtile_size=512
        )
        self.optimizer.set_resident_blocks([0])
        self._make_resident(0, step=2)
        self.optimizer.set_resident_blocks([1])
        self.optimizer.close()
        self.assertIn(0, self.cache.state_payloads)


class ControlledBatchEncoder:
    """CPU fake with separately controlled device completion and bytes delivery."""

    class Pending:
        def __init__(self, owner, stagings, rows):
            self.owner = owner
            self.stagings = stagings
            self.rows = rows
            self.ready = threading.Event()
            self.waiting = threading.Event()
            self.polls = 0
            self.error = None

        def poll(self):
            self.polls += 1
            return self.ready.is_set()

        def finish(self):
            self.waiting.set()
            if not self.ready.wait(timeout=5):
                raise RuntimeError("test pending was never released")
            with self.owner.condition:
                self.owner.active -= 1
            if self.error:
                raise self.error
            return [
                encode_legacy_state(value.reshape(rows, 118), quantization="fp16")
                for value, rows in zip(self.stagings, self.rows)
            ]

    def __init__(self):
        self.condition = threading.Condition()
        self.batches = []
        self.active = 0
        self.max_active = 0
        self.release_all = False
        self.first_submit_gate = None

    def submit(self, stagings, rows, ready_events):
        with self.condition:
            pending = self.Pending(self, stagings, rows)
            if self.release_all:
                pending.ready.set()
            self.batches.append(pending)
            self.active += 1
            self.max_active = max(self.active, self.max_active)
            self.condition.notify_all()
            first = len(self.batches) == 1
        if first and self.first_submit_gate is not None:
            if not self.first_submit_gate.wait(timeout=3):
                raise RuntimeError("test first submit was never released")
        return pending

    # The trusted pooled path has the same dispatch contract as submit. Retain
    # this fake's independently controlled completion and byte delivery.
    _submit_leased = submit

    def wait_batches(self, count):
        with self.condition:
            if not self.condition.wait_for(lambda: len(self.batches) >= count, timeout=3):
                raise AssertionError(f"expected {count} batches, got {len(self.batches)}")
            return self.batches[count - 1]

    def release(self):
        with self.condition:
            self.release_all = True
            if self.first_submit_gate is not None:
                self.first_submit_gate.set()
            for batch in self.batches:
                batch.ready.set()


class BatchedBackgroundEncodeTest(unittest.TestCase):
    def setUp(self):
        self.optimizer = GPUResidentAdam(
            batch_size=2, block_size=4, capacity_blocks=4, device="cpu"
        )
        self.cache = FakeExtentCache()
        self.optimizer._state_extent_cache = self.cache
        self.encoder = ControlledBatchEncoder()
        self.optimizer._state_batch_encoder = self.encoder
        self.queue = queue_module.Queue(maxsize=32)
        self.optimizer._state_encode_queue = self.queue
        self.jobs = []
        self.attached = []
        original = self.cache.attach_block_state

        def attach(block_id, payload, **kwargs):
            self.attached.append((block_id, kwargs["step"]))
            original(block_id, payload, **kwargs)

        self.cache.attach_block_state = attach
        self.addCleanup(self._close)

    def _close(self):
        self.encoder.release()
        self.optimizer.close()

    def _put_job(self, index, *, block_id=None):
        job = _StateEncodeJob(
            block_id=index if block_id is None else block_id,
            row_count=2, step=index, version=index,
            staging=torch.full((2 * 118,), float(index)), layout="group_major",
        )
        self.optimizer._state_encode_jobs[job.block_id] = job
        self.jobs.append(job)
        self.queue.put_nowait(job)
        return job

    def _start(self):
        worker = threading.Thread(target=self.optimizer._state_encode_worker, daemon=True)
        self.optimizer._state_encode_thread = worker
        worker.start()

    def test_encode_backend_environment_cannot_disable_fixed_gpu_path(self):
        import storage.state_quantization_triton_batch as batch_backend

        self.optimizer._state_quantization = "int8"
        self.optimizer._state_quant_tile_size = 512
        with mock.patch.object(self.optimizer, "device", torch.device("cuda")):
            with mock.patch.dict("os.environ", {"TIDE_STATE_ENCODE_BACKEND": "torch"}):
                with mock.patch.object(batch_backend, "supports_batch", return_value=True):
                    self.assertTrue(self.optimizer._use_batch_state_encoding(4096))

    def test_batches_tail_two_inflight_and_duplicate_block_attach_order(self):
        for index in range(17):
            self._put_job(index, block_id=0 if index == 8 else index)
        self._start()
        second = self.encoder.wait_batches(2)
        self.assertEqual([len(batch.rows) for batch in self.encoder.batches], [8, 8])
        self.assertTrue(self.encoder.batches[0].waiting.wait(timeout=2))
        self.assertEqual(self.encoder.max_active, 2)
        self.assertGreater(second.polls, 0)
        second.ready.set()
        self.assertEqual(self.attached, [])
        self.assertFalse(any(job.done.is_set() for job in self.jobs))
        self.assertEqual(self.queue.unfinished_tasks, 17)

        self.encoder.batches[0].ready.set()
        tail = self.encoder.wait_batches(3)
        self.assertEqual(len(tail.rows), 1)
        self.assertFalse(self.jobs[-1].done.is_set())
        tail.ready.set()
        self.optimizer._drain_state_encode_queue()
        self.assertEqual(self.attached, [(job.block_id, job.step) for job in self.jobs])
        self.assertEqual(self.cache.state_payloads[0][1], 8)
        self.assertTrue(all(job.done.is_set() for job in self.jobs))
        self.assertEqual(self.queue.unfinished_tasks, 0)

    def test_partial_batch_immediately_finishes_without_waiting_to_fill(self):
        first = self._put_job(0)
        self._start()
        pending = self.encoder.wait_batches(1)
        self.assertTrue(pending.waiting.wait(timeout=2))
        self.assertFalse(first.done.is_set())
        self.assertEqual([len(batch.rows) for batch in self.encoder.batches], [1])
        pending.ready.set()
        self.optimizer._drain_state_encode_queue()

    def test_done_and_flush_barrier_wait_for_bytes_and_attach(self):
        job = self._put_job(0)
        attaching = threading.Event()
        attached = threading.Event()
        original = self.cache.attach_block_state

        def blocked_attach(*args, **kwargs):
            attaching.set()
            self.assertTrue(attached.wait(timeout=3))
            original(*args, **kwargs)

        self.cache.attach_block_state = blocked_attach
        self._start()
        pending = self.encoder.wait_batches(1)
        barrier_done = threading.Event()
        waiter = threading.Thread(
            target=lambda: (self.optimizer.flush_persistent_state(), barrier_done.set()),
            daemon=True,
        )
        waiter.start()
        self.assertFalse(barrier_done.wait(timeout=0.02))
        pending.ready.set()
        self.assertTrue(attaching.wait(timeout=2))
        self.assertFalse(job.done.is_set())
        self.assertTrue(self.optimizer.has_pending_state_encode(0))
        self.assertEqual(self.queue.unfinished_tasks, 1)
        self.assertFalse(barrier_done.is_set())
        attached.set()
        waiter.join(timeout=2)
        self.assertTrue(barrier_done.is_set())
        self.assertTrue(job.done.is_set())

    def test_failed_older_duplicate_remains_visible_to_wait_and_checkpoint(self):
        for index in range(9):
            self._put_job(index, block_id=0 if index == 8 else index)
        self._start()
        first = self.encoder.wait_batches(1)
        second = self.encoder.wait_batches(2)
        first.error = RuntimeError("batch failed")
        first.ready.set()
        second.ready.set()
        self.queue.join()
        self.assertTrue(all(job.done.is_set() for job in self.jobs))
        self.assertTrue(self.optimizer.has_pending_state_encode(0))
        with self.assertRaisesRegex(RuntimeError, "batch failed"):
            self.optimizer.wait_for_state_encode([0])
        with self.assertRaisesRegex(RuntimeError, "batch failed"):
            self.optimizer.export_persistent_state("unused-test-checkpoint")

    def test_barrier_rechecks_newer_same_block_job_submitted_while_waiting(self):
        first = self._put_job(0)
        waiting = threading.Event()
        original_wait = first.done.wait

        def observed_wait(*args, **kwargs):
            waiting.set()
            return original_wait(*args, **kwargs)

        first.done.wait = observed_wait
        self._start()
        pending = self.encoder.wait_batches(1)
        barrier_done = threading.Event()
        waiter = threading.Thread(
            target=lambda: (self.optimizer.wait_for_state_encode([0]), barrier_done.set()),
            daemon=True,
        )
        waiter.start()
        self.assertTrue(waiting.wait(timeout=2))
        self._put_job(1, block_id=0)
        pending.ready.set()
        second = self.encoder.wait_batches(2)
        self.assertFalse(barrier_done.wait(timeout=0.02))
        second.ready.set()
        waiter.join(timeout=2)
        self.assertTrue(barrier_done.is_set())
        self.assertEqual(self.attached, [(0, 0), (0, 1)])

    def test_submit_failure_keeps_pending_error_and_completes_queue_accounting(self):
        job = self._put_job(0)
        with mock.patch.object(self.encoder, "submit", side_effect=RuntimeError("submit failed")):
            self._start()
            self.queue.join()
        self.assertTrue(job.done.is_set())
        self.assertEqual(self.queue.unfinished_tasks, 0)
        self.assertTrue(self.optimizer.has_pending_state_encode(0))
        with self.assertRaisesRegex(RuntimeError, "submit failed"):
            self.optimizer.wait_for_state_encode([0])

    def test_attach_failure_keeps_pending_error_and_completes_queue_accounting(self):
        job = self._put_job(0)
        with mock.patch.object(self.cache, "attach_block_state", side_effect=RuntimeError("attach failed")):
            self._start()
            self.encoder.wait_batches(1).ready.set()
            self.queue.join()
        self.assertTrue(job.done.is_set())
        self.assertEqual(self.queue.unfinished_tasks, 0)
        self.assertEqual(self.optimizer.get_stats()["encode_errors"], 1)
        self.assertTrue(self.optimizer.has_pending_state_encode(0))
        with self.assertRaisesRegex(RuntimeError, "attach failed"):
            self.optimizer.flush_persistent_state()

    def test_snapshot_survives_immediate_resident_slot_reuse(self):
        self.optimizer._ensure_storage(1)
        self.optimizer._slot_row_counts[0] = 2
        self.optimizer._slot_steps[0] = 7
        for states in (self.optimizer._exp_avg, self.optimizer._exp_avg_sq):
            for value in states.values():
                value.fill_(3)
        original = self.optimizer._snapshot_slot_staging

        def flat_snapshot(*args):
            staging, ready = original(*args)
            return staging.flatten(), ready

        self._start()
        with mock.patch.object(self.optimizer, "_snapshot_slot_staging", flat_snapshot):
            self.optimizer._submit_state_encode(0, 0, 2)
        pending = self.encoder.wait_batches(1)
        self.optimizer._clear_slots([0])
        self.assertTrue(torch.equal(pending.stagings[0], torch.full((236,), 3.0)))
        pending.ready.set()
        self.optimizer.wait_for_state_encode([0])
        self.assertEqual(self.cache.state_payloads[0][1], 7)

    def test_readmission_waits_for_batch_then_repeated_eviction_restores_latest(self):
        self.optimizer.enable_state_extent(
            self.cache, quantization="int8", qtile_size=512
        )
        self.optimizer.set_resident_blocks([0])
        slot = self.optimizer._block_to_slot[0]
        self.optimizer._slot_row_counts[slot] = 2
        self.optimizer._slot_initialized[slot] = True
        self.optimizer._slot_steps[slot] = 9
        for states in (self.optimizer._exp_avg, self.optimizer._exp_avg_sq):
            for value in states.values():
                value.fill_(3)
        original = self.optimizer._snapshot_slot_staging

        def flat_snapshot(*args):
            staging, ready = original(*args)
            return staging.flatten(), ready

        errors = []
        admitted = threading.Event()

        def admit():
            try:
                self.optimizer.set_resident_blocks([0])
                admitted.set()
            except BaseException as error:
                errors.append(error)

        self._start()
        with mock.patch.object(self.optimizer, "_snapshot_slot_staging", flat_snapshot):
            self.optimizer.set_resident_blocks([1])
            pending = self.encoder.wait_batches(1)
            admission = threading.Thread(target=admit, daemon=True)
            admission.start()
            self.assertFalse(admitted.wait(timeout=0.02))
            pending.ready.set()
            admission.join(timeout=2)
            self.assertTrue(admitted.is_set())
            self.assertEqual(errors, [])
            slot = self.optimizer._block_to_slot[0]
            self.assertEqual(self.optimizer._slot_steps[slot], 9)
            self.optimizer._slot_steps[slot] = 13
            self.optimizer._exp_avg["xyz"].fill_(7)
            self.encoder.release()
            self.optimizer.set_resident_blocks([1])
            self.optimizer.set_resident_blocks([0])
        slot = self.optimizer._block_to_slot[0]
        self.assertEqual(self.optimizer._slot_steps[slot], 13)
        restored = self.optimizer._exp_avg["xyz"].view(
            self.optimizer._allocated_slots, self.optimizer.block_size, 3
        )[slot, :2]
        self.assertTrue(torch.equal(restored, torch.full_like(restored, 7)))

    def _check_full_queue_backpressure(self, mode):
        self.queue = queue_module.Queue(maxsize=1)
        self.optimizer._state_encode_queue = self.queue
        self.optimizer._state_encode_backpressure = mode
        self.optimizer._ensure_storage(1)
        self.optimizer._slot_steps[0] = 3
        self.encoder.first_submit_gate = threading.Event()
        self._put_job(0)
        self._start()
        self.encoder.wait_batches(1)
        self._put_job(1)
        self.encoder.first_submit_gate.set()
        self.encoder.wait_batches(2)
        self.assertTrue(self.encoder.batches[0].waiting.wait(timeout=2))
        self._put_job(2)
        snapshot_taken = threading.Event()

        def snapshot(*args):
            snapshot_taken.set()
            return torch.ones(236), None

        errors = []

        def submit():
            try:
                self.optimizer._submit_state_encode(3, 0, 2)
            except BaseException as error:
                errors.append(error)

        with mock.patch.object(self.optimizer, "_snapshot_slot_staging", snapshot):
            submitter = threading.Thread(target=submit, daemon=True)
            submitter.start()
            self.assertTrue(snapshot_taken.wait(timeout=2))
            self.assertTrue(submitter.is_alive())
            self.assertEqual(self.attached, [])
            self.assertEqual(len(self.encoder.batches), 2)
            self.encoder.release()
            submitter.join(timeout=3)
        self.assertFalse(submitter.is_alive())
        self.assertEqual(errors, [])
        self.optimizer._drain_state_encode_queue()
        self.assertEqual(self.attached, [(index, index) for index in range(4)])
        self.assertEqual(self.encoder.max_active, 2)
        self.assertEqual(
            self.optimizer.get_stats()["encode_sync_fallbacks"], int(mode == "sync")
        )

    def test_full_queue_block_preserves_pending_work(self):
        self._check_full_queue_backpressure("block")

    def test_full_queue_sync_waits_for_older_batches_before_inline_encode(self):
        self._check_full_queue_backpressure("sync")


if __name__ == "__main__":
    unittest.main()
