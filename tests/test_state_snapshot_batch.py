import os
import threading
import unittest
from dataclasses import FrozenInstanceError, replace
from types import SimpleNamespace
from unittest import mock

import torch

from storage import state_quantization_triton_batch as backend
from storage.state_quantization import _WIDTHS, encode_state, decode_state
from storage.state_staging_pool import StateStagingPool
from strategies.tide_engine.gpu_resident_optimizer import GPUResidentAdam
from tests.test_state_extent_optimizer import FakeExtentCache, ControlledBatchEncoder


def cpu_snapshot(buffers, slots, rows, block_size, *, outputs=None, control=None):
    values = [torch.cat([b.view(-1, block_size, w)[s, :r].reshape(-1)
                         for b, w in zip(buffers, _WIDTHS * 2)]) for s, r in zip(slots, rows)]
    if outputs is not None:
        for out, value in zip(outputs, values):
            out.copy_(value)
        values = outputs
    return SimpleNamespace(outputs=values, ready=None, control=control or object())


def cpu_resident_descriptor(component_buffers, block_size, *,
                            verify_non_overlap=False, owner_id=0, storage_version=0):
    """Adapt known CPU fixtures to the CUDA descriptor construction boundary.

    Layout validation belongs to the production descriptor's GPU tests; the
    real descriptor cache and trusted staging checks remain active here.
    """
    buffers = tuple(component_buffers)
    total_rows = buffers[0].shape[0]
    return backend.ResidentStateDescriptor(
        buffers=buffers, block_size=block_size, total_rows=total_rows,
        capacity_slots=total_rows // block_size, device=buffers[0].device,
        storage_ptrs=frozenset(b.untyped_storage().data_ptr() for b in buffers),
        non_overlapping_verified=verify_non_overlap,
        owner_id=owner_id, storage_version=storage_version)


def cpu_snapshot_launch(buffers, slots, rows, block_size, outputs, control):
    """Route the launch boundary through each test's CPU copy/fault injection."""
    return backend.snapshot_group_major_batch(
        buffers, slots, rows, block_size, outputs=outputs, control=control)


class SnapshotBatchCPUIntegrationTest(unittest.TestCase):
    def setUp(self):
        for target, implementation in (
            ("build_resident_state_descriptor", cpu_resident_descriptor),
            ("_launch_snapshot_batch_kernel", cpu_snapshot_launch),
        ):
            patcher = mock.patch.object(backend, target, side_effect=implementation)
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_default_and_validation(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            optimizer = GPUResidentAdam(device="cpu")
            self.assertEqual(optimizer._state_snapshot_backend, "pooled")
            optimizer.close()
        with mock.patch.dict(os.environ, {"TIDE_STATE_SNAPSHOT_BACKEND": "invalid"}):
            optimizer = GPUResidentAdam(device="cpu")
            self.assertEqual(optimizer._state_snapshot_backend, "pooled")
            optimizer.close()

    def test_cpu_environment_keeps_legacy_compatibility(self):
        with mock.patch.dict(os.environ, {"TIDE_STATE_SNAPSHOT_BACKEND": "batch"}):
            optimizer = GPUResidentAdam(device="cpu", block_size=4)
        self.assertFalse(optimizer._use_batch_state_encoding(4))
        optimizer.close()

    def _pooled_optimizer(self, *, backpressure="block", queue_capacity=32):
        with mock.patch.dict(os.environ, {"TIDE_STATE_SNAPSHOT_BACKEND": "pooled"}):
            optimizer = GPUResidentAdam(device="cpu", block_size=4, capacity_blocks=8)
        cache, encoder = FakeExtentCache(), ControlledBatchEncoder()
        optimizer._get_state_batch_encoder = lambda: encoder
        optimizer.enable_state_extent(cache, quantization="int8",
            encode_queue_size=queue_capacity, encode_backpressure=backpressure)
        optimizer._ensure_storage(8)
        for slot in range(8):
            optimizer._slot_steps[slot] = slot + 3
            for name, _, width, _ in optimizer.COMPONENT_SPECS:
                optimizer._exp_avg[name].view(-1, 4, width)[slot].fill_(slot + 1)
                optimizer._exp_avg_sq[name].view(-1, 4, width)[slot].fill_(slot + 1)
        return optimizer, cache, encoder

    def test_pooled_full_queue_block_and_sync_keep_leases_until_bytes_ready(self):
        for mode in ("block", "sync"):
            with self.subTest(mode=mode):
                optimizer, cache, encoder = self._pooled_optimizer(backpressure=mode, queue_capacity=1)
                done, errors = threading.Event(), []

                def submit():
                    try:
                        optimizer._submit_state_encode_batch([(i, i, 4) for i in range(8)])
                    except BaseException as error:
                        errors.append(error)
                    finally:
                        done.set()

                try:
                    with mock.patch.object(backend, "snapshot_group_major_batch", side_effect=cpu_snapshot):
                        thread = threading.Thread(target=submit)
                        thread.start()
                        pending = encoder.wait_batches(1)
                        self.assertTrue(pending.waiting.wait(1))
                        self.assertFalse(done.wait(.03))
                        self.assertEqual(optimizer._state_staging_pool.stats_snapshot()["staging_live_blocks"], 8)
                        self.assertFalse(any(j.done.is_set() for j in optimizer._state_encode_jobs.values()))
                        # Reusing the source slots cannot modify independent leases.
                        for states in (optimizer._exp_avg, optimizer._exp_avg_sq):
                            for value in states.values():
                                value.zero_()
                        encoder.release()
                        self.assertTrue(done.wait(3))
                        thread.join()
                    self.assertEqual(errors, [])
                    optimizer.wait_for_state_encode(range(8))
                    self.assertEqual(list(cache.state_payloads), list(range(8)))
                    for block in range(8):
                        self.assertTrue(torch.all(decode_state(cache.state_payloads[block][0]) == block + 1))
                    stats = optimizer._state_staging_pool.stats_snapshot()
                    self.assertEqual(stats["staging_live_blocks"], 0)
                    self.assertEqual(stats["staging_quarantined_blocks"], 0)
                    self.assertEqual(stats["staging_capacity_blocks"], 33)
                finally:
                    encoder.release()
                    optimizer.close()

    def test_pooled_attach_failure_returns_completed_lease_and_keeps_failure(self):
        optimizer, cache, encoder = self._pooled_optimizer()
        encoder.release()
        try:
            with mock.patch.object(backend, "snapshot_group_major_batch", side_effect=cpu_snapshot), \
                    mock.patch.object(cache, "attach_block_state", side_effect=RuntimeError("attach failed")):
                optimizer._submit_state_encode_batch([(1, 0, 4)])
                with self.assertRaisesRegex(RuntimeError, "attach failed"):
                    optimizer.wait_for_state_encode([1])
            stats = optimizer._state_staging_pool.stats_snapshot()
            self.assertEqual(stats["staging_live_blocks"], 0)
            self.assertEqual(stats["staging_quarantined_blocks"], 0)
        finally:
            encoder.release()
            optimizer.close()

    def test_pooled_unknown_gpu_failure_quarantines_and_rejects_reuse(self):
        optimizer, cache, encoder = self._pooled_optimizer()
        try:
            with mock.patch.object(backend, "snapshot_group_major_batch", side_effect=cpu_snapshot):
                optimizer._submit_state_encode_batch([(1, 0, 4)])
                pending = encoder.wait_batches(1)
                pending.error = RuntimeError("unknown GPU completion")
                encoder.release()
                with self.assertRaisesRegex(RuntimeError, "unknown GPU completion"):
                    optimizer.wait_for_state_encode([1])
                with self.assertRaises(RuntimeError):
                    optimizer._submit_state_encode_batch([(2, 1, 4)])
            stats = optimizer._state_staging_pool.stats_snapshot()
            self.assertEqual(stats["staging_live_blocks"], 1)
            self.assertEqual(stats["staging_quarantined_blocks"], 1)
            self.assertEqual(str(optimizer._state_encode_last_error), "unknown GPU completion")
        finally:
            encoder.release()
            optimizer.close()

    def test_pooled_duplicate_block_attaches_fifo_and_keeps_latest_step(self):
        optimizer, cache, encoder = self._pooled_optimizer()
        original_attach, attached = cache.attach_block_state, []

        def attach(block, payload, **metadata):
            attached.append((metadata["step"], float(decode_state(payload)[0, 0])))
            original_attach(block, payload, **metadata)

        try:
            with mock.patch.object(backend, "snapshot_group_major_batch", side_effect=cpu_snapshot), \
                    mock.patch.object(cache, "attach_block_state", side_effect=attach):
                optimizer._submit_state_encode_batch([(4, 0, 4)])
                self.assertTrue(encoder.wait_batches(1).waiting.wait(1))
                optimizer._slot_steps[0] = 9
                for states in (optimizer._exp_avg, optimizer._exp_avg_sq):
                    for value in states.values():
                        value[:4].fill_(9)
                optimizer._submit_state_encode_batch([(4, 0, 4)])
                encoder.release()
                optimizer.wait_for_state_encode([4])
            self.assertEqual(attached, [(3, 1.0), (9, 9.0)])
            self.assertEqual(cache.state_payloads[4][1], 9)
            self.assertEqual(optimizer._state_staging_pool.stats_snapshot()["staging_live_blocks"], 0)
        finally:
            encoder.release()
            optimizer.close()

    def test_pooled_checkpoint_barrier_can_hold_state_lock_while_worker_retires(self):
        optimizer, cache, encoder = self._pooled_optimizer()
        done = threading.Event()
        try:
            with mock.patch.object(backend, "snapshot_group_major_batch", side_effect=cpu_snapshot):
                optimizer._submit_state_encode_batch([(1, 0, 4)])
                self.assertTrue(encoder.wait_batches(1).waiting.wait(1))
                thread = threading.Thread(target=lambda: (optimizer.flush_persistent_state(), done.set()))
                thread.start()
                self.assertFalse(done.wait(.03))
                encoder.release()
                self.assertTrue(done.wait(2))
                thread.join()
            self.assertEqual(optimizer._state_staging_pool.stats_snapshot()["staging_live_blocks"], 0)
        finally:
            encoder.release()
            optimizer.close()

    def _ambiguous_put_failure(self, *, inserted):
        optimizer, cache, encoder = self._pooled_optimizer(queue_capacity=1)
        queue = optimizer._state_encode_queue
        original_put, original_claim = queue.put_nowait, optimizer._claim_state_encode_job
        retrieved, allow_claim = threading.Event(), threading.Event()

        def claim(job):
            retrieved.set()
            if not allow_claim.wait(2):
                raise RuntimeError("test claim gate not released")
            return original_claim(job)

        def put(job):
            if inserted:
                original_put(job)
                self.assertTrue(retrieved.wait(1))
            raise RuntimeError("put failed after insertion" if inserted else "put failed before insertion")

        try:
            with mock.patch.object(backend, "snapshot_group_major_batch", side_effect=cpu_snapshot), \
                    mock.patch.object(optimizer, "_claim_state_encode_job", side_effect=claim), \
                    mock.patch.object(queue, "put_nowait", side_effect=put):
                with self.assertRaisesRegex(RuntimeError, "put failed"):
                    optimizer._submit_state_encode_batch([(i, i, 4) for i in range(3)])
                first = optimizer._state_encode_jobs[0]
                self.assertTrue(first._batch_gate.is_set())
                self.assertEqual(first.ownership, "unknown")
                self.assertIsNotNone(first.staging)
                self.assertIsNotNone(first.error)
                self.assertTrue(first.done.is_set())  # Terminal failure, never success.
                self.assertEqual(optimizer._state_staging_pool.stats_snapshot()["staging_quarantined_blocks"], 1)
                self.assertEqual(optimizer._state_staging_pool.stats_snapshot()["staging_live_blocks"], 1)
                for block in (1, 2):
                    self.assertEqual(optimizer._state_encode_jobs[block].ownership, "aborted")
                    self.assertTrue(optimizer._state_encode_jobs[block].done.is_set())
                allow_claim.set()
                if inserted:
                    acknowledged = threading.Event()
                    waiter = threading.Thread(target=lambda: (queue.join(), acknowledged.set()))
                    waiter.start()
                    self.assertTrue(acknowledged.wait(1))
                    waiter.join()
                self.assertEqual(encoder.batches, [])
                self.assertEqual(cache.state_payloads, {})
            # A put that never inserted cannot leave close waiting for a job.
            closed = threading.Event()
            closer = threading.Thread(target=lambda: (optimizer.close(), closed.set()))
            closer.start()
            self.assertTrue(closed.wait(2))
            closer.join()
        finally:
            allow_claim.set()
            encoder.release()
            optimizer.close()

    def test_put_exception_after_insertion_quarantines_without_early_reuse(self):
        self._ambiguous_put_failure(inserted=True)

    def test_put_exception_before_insertion_does_not_hang_close(self):
        self._ambiguous_put_failure(inserted=False)

    def test_qsize_failure_after_confirmed_put_leaves_retirement_to_worker(self):
        optimizer, cache, encoder = self._pooled_optimizer(queue_capacity=1)
        queue = optimizer._state_encode_queue
        original_qsize, calls = queue.qsize, []

        def qsize():
            if not calls:
                calls.append(True)
                self.assertTrue(encoder.wait_batches(1).waiting.wait(1))
                raise RuntimeError("qsize telemetry failed")
            return original_qsize()

        try:
            with mock.patch.object(backend, "snapshot_group_major_batch", side_effect=cpu_snapshot), \
                    mock.patch.object(queue, "qsize", side_effect=qsize):
                with self.assertRaisesRegex(RuntimeError, "qsize telemetry failed"):
                    optimizer._submit_state_encode_batch([(i, i, 4) for i in range(3)])
                first = optimizer._state_encode_jobs[0]
                self.assertTrue(first._batch_gate.is_set())
                self.assertEqual(first.ownership, "worker")
                self.assertFalse(first.done.is_set())
                self.assertIsNone(first.error)
                self.assertIsNotNone(first.staging)
                self.assertEqual(optimizer._state_staging_pool.stats_snapshot()["staging_live_blocks"], 1)
                self.assertEqual(optimizer._state_staging_pool.stats_snapshot()["staging_quarantined_blocks"], 0)
                encoder.release()
                queue.join()
            self.assertTrue(first.done.is_set())
            self.assertEqual(first.ownership, "completed")
            self.assertIn(0, cache.state_payloads)
            self.assertEqual(optimizer._state_staging_pool.stats_snapshot()["staging_live_blocks"], 0)
            self.assertEqual(str(optimizer._state_encode_last_error), "qsize telemetry failed")
        finally:
            encoder.release()
            optimizer.close()

    def test_inline_interruption_before_worker_claim_is_bounded_and_quarantined(self):
        with mock.patch.dict(os.environ, {"TIDE_STATE_SNAPSHOT_BACKEND": "pooled"}):
            optimizer = GPUResidentAdam(device="cpu", block_size=4)
        optimizer._state_extent_cache = FakeExtentCache()
        optimizer._ensure_storage(1)
        try:
            with mock.patch.object(backend, "snapshot_group_major_batch", side_effect=cpu_snapshot), \
                    mock.patch.object(optimizer, "_run_encode_job", side_effect=KeyboardInterrupt("inline interrupted")):
                with self.assertRaises(KeyboardInterrupt):
                    optimizer._submit_state_encode_batch([(1, 0, 4)])
            job = optimizer._state_encode_jobs[1]
            self.assertEqual(job.ownership, "unknown")
            self.assertIsNotNone(job.staging)
            self.assertTrue(job.done.is_set())
            self.assertIsInstance(job.error, KeyboardInterrupt)
            self.assertEqual(optimizer._state_staging_pool.stats_snapshot()["staging_quarantined_blocks"], 1)
        finally:
            optimizer.close()

    def _check_evictions(self, *, interleaved=False):
        batch_blocks = 16
        count = 2 * batch_blocks + 1 if interleaved else batch_blocks + 1
        initialized = list(range(0, count, 2)) if interleaved else list(range(count))
        optimizer = GPUResidentAdam(device="cpu", block_size=4, capacity_blocks=count)
        cache, encoder = FakeExtentCache(), ControlledBatchEncoder()
        encoder.release()
        optimizer._get_state_batch_encoder = lambda: encoder
        optimizer.enable_state_extent(cache, quantization="int8")
        calls = []

        def snapshot(buffers, slots, rows, block_size, **kwargs):
            calls.append((list(slots), list(rows)))
            return cpu_snapshot(buffers, slots, rows, block_size, **kwargs)

        original_restore = optimizer._restore_extent_incoming

        def restore(*args, **kwargs):
            with mock.patch.object(optimizer, "device", torch.device("cpu")):
                return original_restore(*args, **kwargs)

        try:
            optimizer.set_resident_blocks(list(range(count)))
            for block, slot in optimizer._block_to_slot.items():
                if block not in initialized:
                    continue
                optimizer._slot_initialized[slot] = True
                optimizer._slot_row_counts[slot] = 1 + block % 4
                optimizer._slot_steps[slot] = block + 2
                for name, _, width, _ in optimizer.COMPONENT_SPECS:
                    optimizer._exp_avg[name].view(-1, 4, width)[slot].fill_(block + 1)
                    optimizer._exp_avg_sq[name].view(-1, 4, width)[slot].fill_(block + 20)
            optimizer._get_state_staging_pool()
            with mock.patch.object(optimizer, "device", SimpleNamespace(type="cuda")), \
                    mock.patch.object(optimizer, "_restore_extent_incoming", side_effect=restore), \
                    mock.patch.object(backend, "snapshot_group_major_batch", side_effect=snapshot):
                optimizer.set_resident_blocks(list(range(count, 2 * count)), target_iteration=64)
            optimizer.wait_for_state_encode(initialized)
            self.assertEqual([len(c[0]) for c in calls], [batch_blocks, 1])
            self.assertEqual(set(cache.state_payloads), set(initialized))
            self.assertEqual([cache.state_payloads[b][1] for b in initialized], [b + 2 for b in initialized])
            self.assertEqual(sum(len(p.rows) for p in encoder.batches), batch_blocks + 1)
            self.assertTrue(all(len(p.rows) <= 8 for p in encoder.batches))
            stats = optimizer.state_prefetch_runtime_status()
            self.assertEqual(stats["staging_capacity_blocks"], 48 + batch_blocks)
            self.assertEqual(stats["staging_live_blocks"], 0)
            self.assertLessEqual(stats["staging_peak_blocks"], 48 + batch_blocks)
            # The independent snapshots retain the pre-clear values.
            for pending in encoder.batches:
                for staging in pending.stagings:
                    self.assertTrue(torch.all(staging != 0))
        finally:
            encoder.release()
            optimizer.close()

    def test_seventeen_evictions_snapshot_in_sixteen_plus_one_before_slot_reuse(self):
        self._check_evictions()

    def test_interleaved_uninitialized_evictions_still_form_sixteen_plus_one(self):
        self._check_evictions(interleaved=True)

    def test_batch_gate_fills_eight_jobs_with_concurrent_producers(self):
        optimizer, cache, encoder = self._pooled_optimizer()
        encoder.release()
        queue = optimizer._state_encode_queue
        original_put = queue.put_nowait
        gates, errors = [], []
        first_claimed = threading.Event()
        original_claim = optimizer._claim_state_encode_job

        def claim(job):
            result = original_claim(job)
            first_claimed.set()
            return result

        def put(job):
            gates.append(job._batch_gate)
            original_put(job)
            if job.block_id % 8 == 0:
                self.assertTrue(first_claimed.wait(1))

        def submit(offset):
            try:
                optimizer._submit_state_encode_batch([(offset + i, i, 4) for i in range(8)])
            except BaseException as error:
                errors.append(error)

        try:
            with mock.patch.object(backend, "snapshot_group_major_batch", side_effect=cpu_snapshot), \
                    mock.patch.object(optimizer, "_claim_state_encode_job", side_effect=claim), \
                    mock.patch.object(queue, "put_nowait", side_effect=put):
                threads = [threading.Thread(target=submit, args=(offset,)) for offset in (0, 8)]
                for thread in threads:
                    thread.start()
                for thread in threads:
                    thread.join(3)
                    self.assertFalse(thread.is_alive())
                self.assertEqual(errors, [])
                optimizer.wait_for_state_encode(range(16))
            self.assertEqual([len(batch.rows) for batch in encoder.batches], [8, 8])
            self.assertEqual(len(cache.state_payloads), 16)
            self.assertEqual(len({id(gate) for gate in gates}), 2)
            self.assertTrue(all(gate.is_set() for gate in gates))
            self.assertEqual(optimizer._state_staging_pool.stats_snapshot()["staging_live_blocks"], 0)
        finally:
            encoder.release()
            optimizer.close()

    def test_batch_snapshot_all_jobs_are_ready_before_fifo_enqueue(self):
        optimizer = GPUResidentAdam(device="cpu", block_size=4, capacity_blocks=8)
        optimizer._ensure_storage(8)
        optimizer._slot_steps[:] = list(range(8))
        version_lock = mock.MagicMock()
        optimizer._state_extent_cache = SimpleNamespace(
            block_versions={b: b * 3 for b in range(10, 18)}, state_payloads_lock=version_lock)
        log = []

        def snapshot(*args, **kwargs):
            log.append("snapshot")
            return cpu_snapshot(*args, **kwargs)

        def enqueue(job):
            self.assertEqual(job.layout, "group_major")
            self.assertEqual(job.version, job.block_id * 3)
            self.assertIsNotNone(job.staging)
            self.assertIsNotNone(job.snapshot_control)
            log.append(job.block_id)
            # The fake enqueue has no worker; retire its completed CPU lease
            # just as the real encoder would after consuming the snapshot.
            job.staging_lease.pool.retire(job.staging_lease, known_complete=True)
            return 0

        with mock.patch.object(backend, "snapshot_group_major_batch", side_effect=snapshot), \
                mock.patch.object(optimizer, "_enqueue_state_encode_job", side_effect=enqueue):
            optimizer._submit_state_encode_batch([(i + 10, i, 1 + i % 4) for i in range(8)])
        self.assertEqual(log, ["snapshot", *range(10, 18)])
        version_lock.__enter__.assert_called_once()
        version_lock.__exit__.assert_called_once()
        optimizer.close()




@unittest.skipUnless(torch.cuda.is_available() and backend.triton is not None, "requires CUDA and Triton")
class SnapshotBatchGPUTest(unittest.TestCase):
    def test_trusted_snapshot_is_bitwise_identical_with_duplicate_source_slots(self):
        block_size, rows, slots = 32, (1, 32, 7), (1, 0, 1)
        bits = torch.tensor([0, -2147483648, 2143289345, 2139095040, -8388608, 1],
                            dtype=torch.int32, device="cuda")
        buffers = tuple(bits.repeat((64 * w + 5) // 6)[:64 * w].view(torch.float32)
                        .reshape(64, w) for w in _WIDTHS * 2)
        descriptor = backend.build_resident_state_descriptor(buffers, block_size,
            verify_non_overlap=True, owner_id=17, storage_version=3)
        self.assertEqual((descriptor.capacity_slots, descriptor.owner_id, descriptor.storage_version),
                         (2, 17, 3))
        self.assertTrue(descriptor.non_overlapping_verified)
        with self.assertRaises(FrozenInstanceError):
            descriptor.block_size = 1
        pool = StateStagingPool("cuda", block_size)
        leases = pool.acquire_many(3)
        try:
            batch = pool.validate_leased_batch(leases, rows)
            self.assertEqual(len(batch.storage_ptrs), 1)
            public = backend.snapshot_group_major_batch(buffers, slots, rows, block_size)
            trusted = backend._snapshot_leased_batch(descriptor, batch, slots)
            trusted.ready.synchronize()
            public.ready.synchronize()
            for actual, expected in zip(trusted.outputs, public.outputs):
                self.assertTrue(torch.equal(actual.view(torch.int32), expected.view(torch.int32)))
            for bad in ((-1, 0, 1), (2, 0, 1), (0,)):
                with self.assertRaises(ValueError):
                    backend._snapshot_leased_batch(descriptor, batch, bad)
            with self.assertRaisesRegex(ValueError, "aliases"):
                backend._snapshot_leased_batch(
                    replace(descriptor, storage_ptrs=batch.storage_ptrs), batch, slots)
            with self.assertRaises(ValueError):
                backend._snapshot_leased_batch(replace(descriptor, block_size=1), batch, slots)
            with self.assertRaises(ValueError):
                backend._snapshot_leased_batch(replace(descriptor, device=torch.device("cpu")), batch, slots)
            for desc, staging in ((object(), batch), (descriptor, object())):
                with self.assertRaises(ValueError):
                    backend._snapshot_leased_batch(desc, staging, slots)
        finally:
            torch.cuda.synchronize(pool.device)
            for lease in leases:
                pool.retire(lease, known_complete=True)
            pool.close()

    def test_public_snapshot_still_rejects_overlap_and_resident_aliasing(self):
        buffers = [torch.zeros((64, w), device="cuda") for w in _WIDTHS * 2]
        overlapping = torch.empty(118, device="cuda")
        with self.assertRaisesRegex(ValueError, "overlap"):
            backend.snapshot_group_major_batch(buffers, [0, 0], [1, 1], 32,
                                              outputs=[overlapping, overlapping])
        with self.assertRaisesRegex(ValueError, "aliases"):
            backend.snapshot_group_major_batch(buffers, [0], [1], 32,
                                              outputs=[buffers[0].view(-1)[:118]])
        # Even a disjoint view of the same allocation is conservatively rejected.
        base = torch.zeros(64 * 3 + 118, device="cuda")
        buffers[0] = base[:64 * 3].view(64, 3)
        with self.assertRaisesRegex(ValueError, "aliases"):
            backend.snapshot_group_major_batch(buffers, [0], [1], 32, outputs=[base[-118:]])
        descriptor = backend.build_resident_state_descriptor(buffers, 32)
        # Bind an actual pool-owned resident allocation to exercise set-based alias rejection.
        pool = StateStagingPool("cuda", 1, allocator=lambda shape: base[-118:].view(shape))
        lease = pool.acquire_many(1)[0]
        try:
            with self.assertRaisesRegex(ValueError, "aliases"):
                backend._snapshot_leased_batch(descriptor, pool.validate_leased_batch([lease], [1]), [0])
        finally:
            pool.retire(lease, known_complete=True)
            pool.close()

    def test_descriptor_validates_layout_and_optional_non_overlap(self):
        buffers = [torch.zeros((64, w), device="cuda") for w in _WIDTHS * 2]
        for block_size in (0, -1, 2**31, 3):
            with self.assertRaises(ValueError):
                backend.build_resident_state_descriptor(buffers, block_size)
        invalid = [buffers[:-1], [buffers[0].cpu(), *buffers[1:]],
                   [buffers[0].double(), *buffers[1:]],
                   [buffers[0].t(), *buffers[1:]],
                   [buffers[0][:32], *buffers[1:]]]
        for values in invalid:
            with self.assertRaises(ValueError):
                backend.build_resident_state_descriptor(values, 32)
        buffers[6] = buffers[0]
        self.assertFalse(backend.build_resident_state_descriptor(buffers, 32).non_overlapping_verified)
        with self.assertRaisesRegex(ValueError, "overlap"):
            backend.build_resident_state_descriptor(buffers, 32, verify_non_overlap=True)
        # Separate segments within one storage are valid resident components.
        slab = torch.zeros(64 * 118, device="cuda")
        buffers, offset = [], 0
        for width in _WIDTHS * 2:
            buffers.append(slab[offset:offset + 64 * width].view(64, width))
            offset += 64 * width
        descriptor = backend.build_resident_state_descriptor(buffers, 32, verify_non_overlap=True)
        self.assertEqual(len(descriptor.storage_ptrs), 1)

    def check_case(self, count, *, device="cuda", bitpatterns=False):
        rows = ([1, 7, 31, 4096, 2, 511, 4095, 64] * 2)[:count]
        block_size = 4096
        buffers = []
        for g, width in enumerate(_WIDTHS * 2):
            if bitpatterns:
                bits = torch.tensor([0, -2147483648, 2143289345, 2139095040, -8388608, 1], dtype=torch.int32)
                value = bits.repeat((count * block_size * width + 5) // 6)[:count * block_size * width]
                buffer = value.view(torch.float32).reshape(-1, width).to(device)
            else:
                buffer = torch.full((count * block_size, width), g + .25, device=device)
            buffers.append(buffer)
        expected = [torch.cat([b[s * block_size:s * block_size + r].reshape(-1)
                               for b in buffers]).clone() for s, r in enumerate(rows)]
        result = backend.snapshot_group_major_batch(buffers, range(count), rows, block_size)
        # Reuse the original slots immediately on the same training stream.
        for buffer in buffers:
            buffer.zero_()
        result.ready.synchronize()
        for actual, wanted in zip(result.outputs, expected):
            self.assertTrue(torch.equal(actual.view(torch.int32), wanted.view(torch.int32)))
        encoder = backend.BatchStateEncoder(device)
        if bitpatterns:
            # Snapshot is a bitwise copy, including NaN/Inf and signed zero.
            # Those values are deliberately outside the pure INT8 state domain.
            with self.assertRaisesRegex(ValueError, "finite values and non-negative V"):
                encoder.submit(result.outputs, rows, [result.ready] * count).finish()
            return
        payloads = []
        for i in range(0, count, 8):
            chunk = result.outputs[i:i+8]
            payloads.extend(encoder.submit(chunk, rows[i:i+8], [result.ready] * len(chunk)).finish())
        for expected_flat, row_count, payload in zip(expected, rows, payloads):
            # Compare through the pre-existing single-block group-major encoder.
            reference = backend.BatchStateEncoder(device, max_batch_size=1).submit([expected_flat], [row_count]).finish()[0]
            self.assertEqual(payload.payload, reference.payload)

    def test_sixteen_snapshot_outputs_match_individually_encoded_blocks(self):
        self.check_case(16)

    def test_one_and_eight_blocks_partial_rows_and_bitpatterns(self):
        for count in (1, 8):
            with self.subTest(count=count, bitpatterns=False):
                self.check_case(count)
            with self.subTest(count=count, bitpatterns=True):
                self.check_case(count, bitpatterns=True)

    def test_nine_blocks_are_two_independent_chunks(self):
        self.check_case(8)
        self.check_case(1)

    def test_other_current_device_is_preserved(self):
        if torch.cuda.device_count() < 2:
            self.skipTest("requires two CUDA devices")
        with torch.cuda.device(0):
            self.check_case(1, device="cuda:1")
            self.assertEqual(torch.cuda.current_device(), 0)


if __name__ == "__main__":
    unittest.main()
