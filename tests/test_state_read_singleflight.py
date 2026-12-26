"""Paired State I/O sharing. Only GPU staging is simulated, both codecs use real files."""

import tempfile
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from unittest.mock import patch

import torch

from storage import log_storage_manager as log
from storage.state_quantization import decode_state, encode_state
from storage.tiered_cache_manager import TieredCacheManager
from strategies.tide_engine.gpu_resident_optimizer import GPUResidentAdam
from tests.test_state_prefetch import FakeDecoder, FakeUpload


class StateReadTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.store = log.LogStorageManager(tmp.name, 4, 8, point_dim=3, verbose=False)
        self.addCleanup(self.store.close)
        self.cache = TieredCacheManager(self.store, block_size=4, point_dim=3, verbose=False)
        self.addCleanup(self.cache.shutdown)
        self.pool = ThreadPoolExecutor(8)
        self.addCleanup(self.pool.shutdown)
        self.fp32 = self.write(1, 1)
        self.int8 = self.write(2, 1, "int8")
        self.write(3, 1)

    def write(self, block, version, codec="off"):
        tensor = torch.full((4, 118), 1e-7 * (block + version))
        tensor[:, 59:] = 1e-14 * version
        payload = encode_state(tensor, quantization=codec)
        self.store.write_blocks({block: torch.ones(4, 3)}, block_versions={block: version},
                                block_states={block: (payload, 10 + version)})
        return payload

    def optimizer(self, decoder=None):
        opt = GPUResidentAdam(batch_size=2, block_size=4, capacity_blocks=4, device="cpu")
        self.addCleanup(opt.close)
        with patch.object(opt, "_use_batch_state_decoding", return_value=decoder is not None):
            opt.enable_state_extent(self.cache, quantization="int8" if decoder else "off")
        opt._state_batch_decoder = decoder
        opt._ensure_storage(4)
        return opt

    @staticmethod
    def wait_until(predicate):
        end = time.monotonic() + 4
        while not predicate():
            if time.monotonic() > end:
                raise AssertionError("timed out waiting for test rendezvous")
            threading.Event().wait(0.001)

    def wait_join(self, count=1):
        self.wait_until(lambda: self.cache.stats["state_read_joined_blocks"] >= count)

    @contextmanager
    def pause_first(self, obj, name, *, fail=False):
        """Stop after the first actual read, without blocking subsequent calls."""
        original = getattr(obj, name)
        entered, release = threading.Event(), threading.Event()
        calls = []

        def read(*args):
            calls.append(args)
            first = len(calls) == 1
            result = original(*args)
            if first:
                entered.set()
                if not release.wait(6):
                    raise TimeoutError("test did not release file read")
                if fail:
                    raise OSError("failed speculative read")
            return result

        with patch.object(obj, name, read):
            try:
                yield entered, release, calls
            finally:
                release.set()

    def test_real_fp32_and_int8_reads_coalesced_without_lru(self):
        self.cache.max_clean_state_cache_bytes = 0
        with self.pause_first(log, "pread_all") as (started, release, calls):
            owner = self.pool.submit(self.cache.state_prefetch, [1, 2, 2])
            self.assertTrue(started.wait(3))
            others = [self.pool.submit(self.cache.state_prefetch, [2, 1]) for _ in range(6)]
            self.wait_join(12)
            self.assertEqual(self.cache.state_prefetch([1, 2], allow_storage=False), {})
            release.set()
            original = owner.result(3)
            self.assertEqual(len(calls), 2)
            for future in others:
                result = future.result(3)
                for block, expected in ((1, self.fp32), (2, self.int8)):
                    self.assertEqual(result[block]["payload"].payload, expected.payload)
                    self.assertIs(result[block]["payload"], original[block]["payload"])
                    self.assertIsNot(result[block], original[block])
            self.assertEqual(len(calls), 2)
        self.assertEqual(self.cache._state_reads, {})
        self.assertEqual(self.cache._clean_state_cache_bytes, 0)

    def test_unrelated_change_preserves_batch_and_same_block_update_wins(self):
        with self.pause_first(log, "pread_all") as (started, release, calls):
            owner = self.pool.submit(self.cache.state_prefetch, [1, 2, 3])
            self.assertTrue(started.wait(3))
            follower = self.pool.submit(self.cache.state_prefetch, [1])
            self.wait_join()
            self.cache.attach_block_state(4, self.fp32, step=14, state_version=4)
            self.cache.attach_block_state(1, self.int8, step=15, state_version=5)
            self.assertEqual(follower.result(2)[1]["step"], 15)
            release.set()
            self.assertIs(owner.result(3)[1]["payload"], self.int8)
            self.assertEqual(set(self.cache._clean_state_read_cache), {2, 3})
            self.assertEqual(self.cache.state_prefetch([1, 2, 3])[1]["version"], 5)
            self.assertEqual(len(calls), 3)
        self.assertEqual(self.cache._state_reads, {})

    def test_unrelated_attachment_does_not_force_a_second_file_read(self):
        with self.pause_first(log, "pread_all") as (started, release, calls):
            owner = self.pool.submit(self.cache.state_prefetch, [1, 2])
            self.assertTrue(started.wait(3))
            self.cache.attach_block_state(3, self.int8, step=20, state_version=10)
            release.set()
            owner.result(3)
            self.assertEqual(len(self.cache.state_prefetch([1, 2])), 2)
            self.assertEqual(len(calls), 2)
            self.assertEqual(self.cache.stats["state_read_cache_hits"], 2)

    def test_intersecting_batches_publish_disjoint_work_before_waiting(self):
        with self.pause_first(self.store, "read_block_states") as (started, release, calls):
            owner = self.pool.submit(self.cache.state_prefetch, [1, 2])
            self.assertTrue(started.wait(3))
            follower = self.pool.submit(self.cache.state_prefetch, [2, 3, 2])
            self.wait_join()
            self.wait_until(lambda: 3 in self.cache._clean_state_read_cache)
            self.assertFalse(follower.done())
            self.assertEqual(calls, [([1, 2],), ([3],)])
            self.assertEqual(set(self.cache.state_prefetch([3])), {3})
            release.set()
            self.assertEqual(set(owner.result(3)), {1, 2})
            self.assertEqual(set(follower.result(3)), {2, 3})
        self.assertFalse(self.cache._state_reads)

    def test_committed_version_change_detaches_old_read_and_clean_hit(self):
        with self.pause_first(self.store, "read_block_states") as (started, release, calls):
            owner = self.pool.submit(self.cache.state_prefetch, [1])
            self.assertTrue(started.wait(3))
            self.write(1, 2)
            second = self.pool.submit(self.cache.state_prefetch, [1])
            self.assertEqual(second.result(2)[1]["version"], 2)
            release.set()
            self.assertEqual(owner.result(3)[1]["version"], 2)
            self.assertEqual(len(calls), 2)
            self.write(1, 3)
            self.assertEqual(self.cache.state_prefetch([1], allow_storage=False), {})
            self.assertEqual(self.cache.state_prefetch([1])[1]["version"], 3)
            self.assertEqual(len(calls), 3)

    def test_attachment_and_removal_never_resurrect_an_old_generation(self):
        with self.pause_first(self.store, "read_block_states") as (started, release, calls):
            owner = self.pool.submit(self.cache.state_prefetch, [1])
            self.assertTrue(started.wait(3))
            self.cache.attach_block_state(1, self.int8, step=12, state_version=2)
            self.cache.take_block_state(1)
            self.write(1, 2, "int8")
            release.set()
            self.assertEqual(owner.result(3)[1]["version"], 2)
            self.assertEqual(self.cache.state_prefetch([1])[1]["version"], 2)
            self.assertEqual(len(calls), 2)

    def test_invalidation_without_version_change_does_not_republish(self):
        with self.pause_first(log, "pread_all") as (started, release, calls):
            owner = self.pool.submit(self.cache.state_prefetch, [1, 2])
            self.assertTrue(started.wait(3))
            self.cache.take_block_state(1)
            release.set()
            self.assertEqual(set(owner.result(3)), {1, 2})
            self.assertEqual(len(calls), 2)
            self.assertEqual(set(self.cache.state_prefetch([1, 2], allow_storage=False)), {2})

    def test_version_changes_just_before_physical_read(self):
        disk_read = self.store.read_block_states

        def commit_then_read(blocks):
            self.write(1, 2, "int8")
            return disk_read(blocks)

        with patch.object(self.store, "read_block_states", side_effect=commit_then_read) as reads:
            self.assertEqual(self.cache.state_prefetch([1])[1]["version"], 2)
            self.assertEqual(self.cache.state_prefetch([1])[1]["version"], 2)
            self.assertEqual(reads.call_count, 1)

    def test_stale_request_snapshot_never_cancels_a_newer_read(self):
        with self.pause_first(self.store, "get_block_versions") as (started, release, _), \
                patch.object(log, "pread_all", wraps=log.pread_all) as reads:
            early = self.pool.submit(self.cache.state_prefetch, [1])
            self.assertTrue(started.wait(3))
            self.write(1, 2)
            self.assertEqual(self.cache.state_prefetch([1])[1]["version"], 2)
            release.set()
            self.assertEqual(early.result(3)[1]["version"], 2)
            self.assertEqual(reads.call_count, 1)

    def test_failed_owner_wakes_followers_for_one_retry(self):
        with self.pause_first(self.store, "read_block_states", fail=True) as (started, release, calls):
            owner = self.pool.submit(self.cache.state_prefetch, [1, 2])
            self.assertTrue(started.wait(3))
            other = self.pool.submit(self.cache.state_prefetch, [2, 1])
            self.wait_join(2)
            release.set()
            with self.assertRaisesRegex(OSError, "failed speculative"):
                owner.result(3)
            self.assertEqual(set(other.result(3)), {1, 2})
            self.assertEqual(len(calls), 2)
            self.assertEqual(self.cache.stats["state_read_retry_blocks"], 2)
        self.assertFalse(self.cache._state_reads)

    def test_no_extent_shared_only_for_current_waiters(self):
        with self.pause_first(self.store, "read_block_states") as (started, release, calls):
            owner = self.pool.submit(self.cache.state_prefetch, [6])
            self.assertTrue(started.wait(3))
            other = self.pool.submit(self.cache.state_prefetch, [6])
            self.wait_join()
            release.set()
            self.assertEqual(owner.result(3), {})
            self.assertEqual(other.result(3), {})
            self.assertEqual(len(calls), 1)
            self.write(6, 1)
            self.assertIn(6, self.cache.state_prefetch([6]))
            self.assertEqual(len(calls), 2)

    def test_publish_failure_frees_owners_and_waiters(self):
        with self.pause_first(self.store, "read_block_states") as (started, release, _):
            owner = self.pool.submit(self.cache.state_prefetch, [1, 2])
            self.assertTrue(started.wait(3))
            other = self.pool.submit(self.cache.state_prefetch, [2])
            self.wait_join()
            with patch.object(self.cache, "_cache_clean_state_locked", side_effect=ValueError("bad state")):
                release.set()
                for future in (owner, other):
                    with self.assertRaisesRegex(ValueError, "bad state"):
                        future.result(3)
        self.assertFalse(self.cache._state_reads)

    def test_no_locks_while_admission_joins_and_checkpoint_stays_serialized(self):
        opt = self.optimizer()
        with self.pause_first(log, "pread_all") as (started, release, calls):
            owner = self.pool.submit(self.cache.state_prefetch, [1])
            self.assertTrue(started.wait(3))
            demand = self.pool.submit(opt.set_resident_blocks, [1], target_iteration=3)
            self.wait_join()
            for lock in (self.cache.cache_lock, self.cache.state_payloads_lock, opt._state_lock):
                self.assertTrue(lock.acquire(timeout=1))
                lock.release()
            self.assertFalse(opt._admission_lock.acquire(blocking=False))
            checkpoint = self.pool.submit(opt.flush_persistent_state)
            self.assertFalse(checkpoint.done())
            release.set()
            owner.result(3)
            demand.result(3)
            checkpoint.result(3)
            self.assertEqual(len(calls), 1)
            self.assertEqual(opt._slot_steps[opt._block_to_slot[1]], 11)
            self.assertEqual(opt._resident_blocks, {1})
            self.assertFalse(self.cache._state_reads)

    def test_queue_not_started_is_taken_over_by_demand(self):
        opt = self.optimizer(FakeDecoder())
        opt.request_state_prefetch(3, [2], [], current_iteration=1)
        with patch.object(log, "pread_all", wraps=log.pread_all) as reads:
            opt.set_resident_blocks([2], target_iteration=3)
            opt.state_prefetch_admission_ready(1)
            opt.drain_state_prefetch()
            self.assertEqual(reads.call_count, 1)
        self.assertEqual(opt._slot_steps[opt._block_to_slot[2]], 11)

    def test_upload_finishes_after_claim_before_fetch_with_no_lru(self):
        self.cache.max_clean_state_cache_bytes = 0
        with patch.object(log, "pread_all", wraps=log.pread_all) as reads:
            with self.cache.hold_state_reads([2]):
                record = self.cache.state_prefetch([2])[2]
                handoff = self.cache.hold_state_reads()
                handoff.__enter__()
            try:
                self.assertIs(record["payload"], self.cache.state_prefetch([2])[2]["payload"])
                self.assertEqual(reads.call_count, 1)
            finally:
                handoff.__exit__(None, None, None)
        self.assertFalse(self.cache._state_reads)
        self.assertFalse(self.cache._state_read_holds)

    def test_upload_handoff_never_reuses_consumed_or_replaced_bytes(self):
        self.cache.max_clean_state_cache_bytes = 0
        with self.cache.hold_state_reads([2]):
            self.cache.state_prefetch([2])
            self.cache.attach_block_state(2, self.fp32, step=12, state_version=2)
            self.assertIs(self.cache.state_prefetch([2])[2]["payload"], self.fp32)
            self.cache.take_block_state(2)
            self.write(2, 2)
            self.assertEqual(self.cache.state_prefetch([2])[2]["version"], 2)
        self.assertFalse(self.cache._state_reads)
        self.assertFalse(self.cache._state_read_holds)

    def test_in_progress_upload_hands_off_cpu_bytes_without_wait_or_lru(self):
        self.cache.max_clean_state_cache_bytes = 0
        opt = self.optimizer(FakeDecoder())
        entered, release = threading.Event(), threading.Event()

        def stall(upload):
            entered.set()
            if not release.wait(6):
                raise TimeoutError("GPU test did not release")

        with patch.object(log, "pread_all", wraps=log.pread_all) as reads, \
                patch.object(FakeUpload, "wait_ready", stall):
            try:
                opt.request_state_prefetch(3, [2], [], current_iteration=1)
                opt.state_prefetch_admission_ready(1)
                self.assertTrue(entered.wait(3))
                self.pool.submit(opt.set_resident_blocks, [2], target_iteration=3).result(3)
                self.assertEqual(reads.call_count, 1)
                restored, step = opt._snapshot_slot_flat(2, opt._block_to_slot[2])
                self.assertEqual(step, 11)
                torch.testing.assert_close(restored, decode_state(self.int8), rtol=0, atol=0)
            finally:
                release.set()
            opt.drain_state_prefetch()
        self.assertFalse(self.cache._state_read_holds)
        self.assertFalse(self.cache._state_reads)
        self.assertFalse(self.cache._clean_state_read_cache)

    def test_failed_speculative_io_allows_demand_and_invalid_payload_still_fails(self):
        opt = self.optimizer(FakeDecoder())
        manager = opt._state_prefetch_manager
        with patch.object(self.store, "read_block_states", side_effect=OSError("IO error")):
            opt.request_state_prefetch(3, [2], [], current_iteration=1)
            opt.state_prefetch_admission_ready(1)
            self.wait_until(lambda: manager.snapshot(3)["state_prefetch_dropped"] == 1)
        opt.set_resident_blocks([2], target_iteration=3)
        self.assertEqual(opt._slot_steps[opt._block_to_slot[2]], 11)
        with patch.object(self.store, "read_block_states", side_effect=ValueError("invalid payload")):
            opt.request_state_prefetch(5, [3], [2], current_iteration=3)
            opt.state_prefetch_admission_ready(3)
            self.wait_until(lambda: manager.requests[5].error is not None)
        with self.assertRaisesRegex(RuntimeError, "state prefetch failed"):
            opt.set_resident_blocks([3], target_iteration=5)
        self.assertTrue(opt._residency_corrupted)
        self.assertFalse(self.cache._state_reads)

    def test_ready_ticket_rechecked_against_new_committed_version(self):
        opt = self.optimizer(FakeDecoder())
        opt.request_state_prefetch(3, [2], [], current_iteration=1)
        opt.state_prefetch_admission_ready(1)
        self.wait_until(lambda: (3, 2) in opt._state_prefetch_manager.tickets)
        self.write(2, 2, "int8")
        opt.set_resident_blocks([2], target_iteration=3)
        self.assertEqual(opt._slot_steps[opt._block_to_slot[2]], 12)
        self.assertEqual(opt.take_state_prefetch_metrics(3)["state_prefetch_stale"], 1)

    def test_shutdown_wakes_waiters_and_prevents_republication(self):
        with self.pause_first(self.store, "read_block_states") as (started, release, _):
            owner = self.pool.submit(self.cache.state_prefetch, [1])
            self.assertTrue(started.wait(3))
            follower = self.pool.submit(self.cache.state_prefetch, [1])
            self.wait_join()
            self.cache.shutdown()
            with self.assertRaisesRegex(RuntimeError, "shut down"):
                follower.result(3)
            release.set()
            with self.assertRaisesRegex(RuntimeError, "shut down"):
                owner.result(3)
        self.assertFalse(self.cache._state_reads)
        self.assertFalse(self.cache._clean_state_read_cache)


if __name__ == "__main__":
    unittest.main()
