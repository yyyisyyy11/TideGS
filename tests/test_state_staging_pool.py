import threading
import unittest
from dataclasses import FrozenInstanceError, replace
from unittest import mock

import torch

from storage.state_staging_pool import StateStagingPool, StateStagingPoolError
from storage.state_quantization_triton_batch import make_snapshot_control


class Event:
    def __init__(self):
        self.ready = threading.Event()
        self.error = None

    def query(self):
        if self.error:
            raise self.error
        return self.ready.is_set()

    def synchronize(self):
        if self.error:
            raise self.error
        if not self.ready.wait(3):
            raise RuntimeError("test event was not completed")


class StateStagingPoolTest(unittest.TestCase):
    def make_pool(self, **kwargs):
        return StateStagingPool("cpu", kwargs.pop("max_rows", 4),
            control_factory=kwargs.pop("control_factory", lambda: make_snapshot_control("cpu")), **kwargs)

    def test_trusted_batch_accepts_shared_slab_and_is_immutable(self):
        pool = self.make_pool()
        leases = pool.acquire_many(3)
        batch = pool.validate_leased_batch(leases, [1, 4, 2])
        self.assertEqual(len(batch.storage_ptrs), 1)
        self.assertEqual(batch.pool_id, id(pool))
        self.assertEqual(batch.row_counts, (1, 4, 2))
        self.assertEqual([o.numel() for o in batch.outputs], [118, 472, 236])
        self.assertIs(batch.control, leases[0].control)
        with self.assertRaises(FrozenInstanceError):
            batch.max_rows = 10
        for lease in leases:
            pool.retire(lease, known_complete=True)
        pool.close()

    def test_trusted_batch_rejects_invalid_ownership_lifecycle_and_rows(self):
        pool, other = self.make_pool(), self.make_pool()
        leases, foreign = pool.acquire_many(2), other.acquire_many(1)
        separate = pool.acquire_many(1)
        cases = [([], []), (leases, [1]), (foreign, [1]),
                 ([leases[0], leases[0]], [1, 1]), ([replace(leases[0])], [1]),
                 ([replace(leases[0], index=-1)], [1]),
                 ([leases[0], separate[0]], [1, 1])]
        cases += [(leases, [1, r]) for r in (0, -1, 5)]
        for selected, rows in cases:
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                pool.validate_leased_batch(selected, rows)
        with mock.patch.object(leases[0], "generation", leases[0].generation + 1):
            with self.assertRaises(ValueError):
                pool.validate_leased_batch(leases, [1, 1])
        pool.retire(leases[0], known_complete=True)
        replacement = pool.acquire_many(1)
        with self.assertRaises(ValueError):
            pool.validate_leased_batch([leases[0]], [1])
        for lease in leases[1:] + separate + replacement:
            pool.retire(lease, known_complete=True)
        other.retire(foreign[0], known_complete=True)
        pool.close()
        other.close()

    def test_invalid_fresh_controls_roll_back_and_are_never_cached(self):
        invalid = [object()]
        for field, value in (("host", torch.empty((7, 2), dtype=torch.int32)),
                             ("host", torch.empty((8, 2))),
                             ("gpu", torch.empty((8, 2))),
                             ("gpu", torch.empty((2, 8), dtype=torch.int32).t())):
            control = make_snapshot_control("cpu")
            setattr(control, field, value)
            invalid.append(control)
        for control in invalid:
            factory = mock.Mock(side_effect=[control, make_snapshot_control("cpu")])
            pool = self.make_pool(control_factory=factory)
            with self.assertRaises(ValueError):
                pool.acquire_many(1)
            self.assertEqual(pool.stats_snapshot()["staging_live_blocks"], 0)
            lease = pool.acquire_many(1)[0]
            pool.retire(lease, known_complete=True)
            with mock.patch.object(lease.group.control, "host", None):
                reused = pool.acquire_many(1)[0]  # Already validated: no layout recheck.
            self.assertEqual(factory.call_count, 2)
            pool.retire(reused, known_complete=True)
            pool.close()

    def test_bounds_lazy_allocation_and_default_memory_formula(self):
        pool = self.make_pool(max_rows=4096)
        stats = pool.stats_snapshot()
        self.assertEqual(stats["staging_capacity_blocks"], 56)
        self.assertEqual(stats["staging_capacity_bytes"], int(103.25 * 1024**2))
        self.assertEqual(stats["staging_allocated_bytes"], 0)
        self.assertEqual(stats["staging_control_allocations"], 0)
        pool.close()

    def test_shared_control_generation_and_idempotent_retirement(self):
        pool = self.make_pool()
        leases = pool.acquire_many(8)
        self.assertEqual(pool.stats_snapshot()["staging_slab_allocations"], 1)
        self.assertEqual(pool.stats_snapshot()["staging_allocated_blocks"], 8)
        self.assertTrue(all(l.control is leases[0].control for l in leases))
        first, control = leases[0], leases[0].control
        pointer = first.view(2).data_ptr()
        pool.retire(first, known_complete=True)
        replacement = pool.acquire_many(1)[0]
        self.assertEqual(replacement.view(2).data_ptr(), pointer)
        self.assertNotEqual(first.generation, replacement.generation)
        self.assertIsNot(control, replacement.control)
        pool.retire(first, known_complete=True)
        self.assertEqual(pool.stats_snapshot()["staging_live_blocks"], 8)
        with self.assertRaises(ValueError):
            first.view(2)
        with self.assertRaises(ValueError):
            _ = first.control
        for lease in leases[1:] + [replacement]:
            pool.retire(lease, known_complete=True)
        self.assertEqual(pool.stats_snapshot()["staging_live_blocks"], 0)
        pool.close()
        self.assertEqual(pool.stats_snapshot()["staging_allocated_bytes"], 0)

    def test_unfinished_event_prevents_reuse_and_wakes_atomic_acquire(self):
        pool = self.make_pool(queue_capacity=0, batch_size=1, max_inflight=1)
        first, second = pool.acquire_many(1)[0], pool.acquire_many(1)[0]
        event = Event()
        pool.retire(first, completion_event=event)
        obtained, done = [], threading.Event()
        worker = threading.Thread(target=lambda: (obtained.extend(pool.acquire_many(1)), done.set()))
        worker.start()
        self.assertFalse(done.wait(.03))
        pool.collect()
        self.assertEqual(pool.stats_snapshot()["staging_pending_retirements"], 1)
        event.ready.set()
        # acquire_many must drive a completed deferred retirement by itself.
        self.assertTrue(done.wait(1))
        worker.join()
        self.assertEqual(obtained[0].index, first.index)
        for lease in [second, obtained[0]]:
            pool.retire(lease, known_complete=True)
        pool.close()

    def test_failed_event_quarantines_and_poison_never_reuses(self):
        pool = self.make_pool()
        lease = pool.acquire_many(1)[0]
        event = Event()
        pool.retire(lease, completion_event=event)
        event.error = RuntimeError("GPU completion unknown")
        with self.assertRaises(StateStagingPoolError):
            pool.collect()
        stats = pool.stats_snapshot()
        self.assertEqual(stats["staging_quarantined_blocks"], 1)
        self.assertEqual(stats["staging_live_blocks"], 1)
        with self.assertRaises(StateStagingPoolError):
            pool.acquire_many(1)
        with self.assertRaises(StateStagingPoolError):
            pool.close()
        self.assertTrue(pool.stats_snapshot()["staging_closed"])
        self.assertGreater(pool.stats_snapshot()["staging_allocated_bytes"], 0)
        self.assertIs(pool._quarantine_leases[lease.index], lease)

    def test_allocation_occurs_outside_condition_and_failure_rolls_back(self):
        calls, pool = [], None

        def allocate(shape):
            done = threading.Event()
            thread = threading.Thread(target=lambda: (pool.stats_snapshot(), done.set()))
            thread.start()
            self.assertTrue(done.wait(1), "allocator must not hold pool condition")
            thread.join()
            calls.append(shape)
            if len(calls) == 1:
                raise RuntimeError("allocation failed")
            return torch.empty(shape)

        pool = self.make_pool(allocator=allocate)
        with self.assertRaisesRegex(RuntimeError, "allocation failed"):
            pool.acquire_many(8)
        self.assertEqual(pool.stats_snapshot()["staging_live_blocks"], 0)
        self.assertEqual(pool.stats_snapshot()["staging_allocated_bytes"], 0)
        leases = pool.acquire_many(8)
        for lease in leases:
            pool.retire(lease, known_complete=True)
        pool.close()

    def test_hard_capacity_includes_producer_and_inflight_reservations(self):
        pool = self.make_pool(queue_capacity=2)
        groups = [pool.acquire_many(n) for n in (8, 8, 8, 2)]
        obtained, done = [], threading.Event()
        worker = threading.Thread(target=lambda: (obtained.extend(pool.acquire_many(1)), done.set()))
        worker.start()
        self.assertFalse(done.wait(.03))
        self.assertEqual(pool.stats_snapshot()["staging_live_blocks"], 26)
        for lease in groups.pop(0):
            pool.retire(lease, known_complete=True)
        self.assertTrue(done.wait(1))
        worker.join()
        for lease in [l for group in groups for l in group] + obtained:
            pool.retire(lease, known_complete=True)
        self.assertEqual(pool.stats_snapshot()["staging_peak_blocks"], 26)
        self.assertEqual(pool.stats_snapshot()["staging_allocated_blocks"], 26)
        pool.close()

    def test_close_waits_for_worker_retirement_without_holding_condition(self):
        pool = self.make_pool()
        lease = pool.acquire_many(1)[0]
        done = threading.Event()
        thread = threading.Thread(target=lambda: (pool.close(), done.set()))
        thread.start()
        self.assertFalse(done.wait(.03))
        pool.retire(lease, known_complete=True)
        self.assertTrue(done.wait(1))
        thread.join()
        self.assertTrue(pool.stats_snapshot()["staging_closed"])
        self.assertEqual(pool.stats_snapshot()["staging_live_bytes"], 0)

    def test_retirement_without_proof_is_rejected(self):
        pool = self.make_pool()
        lease = pool.acquire_many(1)[0]
        with self.assertRaises(ValueError):
            pool.retire(lease)
        self.assertEqual(pool.stats_snapshot()["staging_live_blocks"], 1)
        pool.retire(lease, known_complete=True)
        pool.close()


if __name__ == "__main__":
    unittest.main()
