import threading
from contextlib import nullcontext
import time
import unittest
from unittest.mock import patch
import importlib.util
import sys
import types
from collections import Counter
from pathlib import Path

try:
    import torch
    TORCH_AVAILABLE = True
except ModuleNotFoundError:
    TORCH_AVAILABLE = False

    class _FakeTensor:
        def __init__(self, shape, value):
            self.shape = tuple(shape)
            self.value = float(value)

        def clone(self):
            return _FakeTensor(self.shape, self.value)

        def numel(self):
            total = 1
            for dim in self.shape:
                total *= dim
            return total

        def element_size(self):
            return 4

        def dim(self):
            return len(self.shape)

    torch = types.SimpleNamespace(
        Tensor=_FakeTensor,
        full=lambda shape, value: _FakeTensor(shape, value),
        equal=lambda left, right: (
            isinstance(left, _FakeTensor)
            and isinstance(right, _FakeTensor)
            and left.shape == right.shape
            and left.value == right.value
        ),
        is_tensor=lambda value: isinstance(value, _FakeTensor),
    )
    sys.modules["torch"] = torch

try:
    import psutil
except ModuleNotFoundError:
    sys.modules.setdefault("psutil", types.SimpleNamespace())

_MODULE_PATH = Path(__file__).resolve().parents[1] / "storage" / "tiered_cache_manager.py"
_SPEC = importlib.util.spec_from_file_location("tiered_cache_manager_under_test", _MODULE_PATH)
_MODULE = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = _MODULE
_SPEC.loader.exec_module(_MODULE)
TieredCacheManager = _MODULE.TieredCacheManager

# This private test module also runs alone on CPU-only PyTorch builds.
if not TORCH_AVAILABLE or torch.version.cuda is None:
    _MODULE.tide_range = nullcontext


class FakeStorage:
    def __init__(self, block_size=2, point_dim=3):
        self.block_size = block_size
        self.point_dim = point_dim
        self.data = {
            block_id: torch.full((block_size, point_dim), float(block_id))
            for block_id in range(32)
        }
        self.read_counts = Counter()
        self.call_count = 0
        self.lock = threading.Lock()
        self.block_first_read = False
        self.fail_first_read = False
        self.read_started = threading.Event()
        self.release_read = threading.Event()

    def read_blocks(self, block_ids):
        block_ids = [int(block_id) for block_id in block_ids]
        with self.lock:
            self.call_count += 1
            call_index = self.call_count
            for block_id in block_ids:
                self.read_counts[block_id] += 1

        if self.block_first_read and call_index == 1:
            self.read_started.set()
            if not self.release_read.wait(timeout=2.0):
                raise TimeoutError("test timed out waiting to release first read")

        if self.fail_first_read and call_index == 1:
            raise RuntimeError("injected read failure")

        return {block_id: self.data[block_id].clone() for block_id in block_ids}

    def write_patch(self, dirty_blocks, block_versions=None):
        return None


class VersionedBlockingStorage(FakeStorage):
    def __init__(self, block_size=2, point_dim=3):
        super().__init__(block_size=block_size, point_dim=point_dim)
        self.versions = {block_id: 1 for block_id in self.data}
        self.block_first_read = True

    def read_blocks_with_versions(self, block_ids):
        block_ids = [int(block_id) for block_id in block_ids]
        with self.lock:
            self.call_count += 1
            call_index = self.call_count
            for block_id in block_ids:
                self.read_counts[block_id] += 1
            blocks = {
                block_id: self.data[block_id].clone()
                for block_id in block_ids
            }
            versions = {
                block_id: int(self.versions[block_id])
                for block_id in block_ids
            }

        if call_index == 1:
            self.read_started.set()
            if not self.release_read.wait(timeout=2.0):
                raise TimeoutError("test timed out waiting to release first read")
        return blocks, versions

    def get_block_versions(self, block_ids):
        with self.lock:
            return {
                int(block_id): int(self.versions[int(block_id)])
                for block_id in block_ids
            }


class TieredCacheSingleFlightTest(unittest.TestCase):
    def make_cache(self, storage):
        cache = TieredCacheManager(
            storage,
            max_ram_gb=1.0,
            block_size=storage.block_size,
            point_dim=storage.point_dim,
            verbose=False,
        )
        self.addCleanup(cache.shutdown)
        return cache

    def run_prefetch_in_thread(self, cache, block_ids):
        result = {}
        errors = []

        def target():
            try:
                result.update(cache.prefetch(block_ids))
            except Exception as exc:  # pragma: no cover - asserted by tests
                errors.append(exc)

        thread = threading.Thread(target=target)
        thread.start()
        return thread, result, errors

    @unittest.skipUnless(TORCH_AVAILABLE, "torch is required")
    def test_dirty_batch_uses_independently_owned_blocks(self):
        storage = FakeStorage(block_size=2, point_dim=3)
        cache = self.make_cache(storage)
        source = torch.arange(12, dtype=torch.float32).reshape(4, 3)
        expected = source.clone()

        self.assertEqual(
            cache.upsert_dirty_block_batch({5: source[:2], 6: source[2:]}),
            2,
        )
        source.add_(100.0)

        self.assertTrue(torch.equal(cache.cache_data[5], expected[:2]))
        self.assertTrue(torch.equal(cache.cache_data[6], expected[2:]))
        self.assertNotEqual(
            cache.cache_data[5].untyped_storage().data_ptr(),
            cache.cache_data[6].untyped_storage().data_ptr(),
        )
        self.assertEqual(cache.dirty_set, {5, 6})
        self.assertEqual(cache._get_ram_usage(), expected.numel() * expected.element_size())

    @unittest.skipUnless(TORCH_AVAILABLE, "torch is required")
    def test_ram_usage_tracks_partial_blocks_and_lru_eviction(self):
        storage = FakeStorage(block_size=4, point_dim=3)
        cache = self.make_cache(storage)
        full = torch.ones((4, 3), dtype=torch.float32)
        partial = torch.ones((2, 3), dtype=torch.float32)
        cache.upsert_dirty_block_batch({5: full, 6: partial})
        expected_bytes = (full.numel() + partial.numel()) * full.element_size()
        self.assertEqual(cache._get_ram_usage(), expected_bytes)

        cache.dirty_set.clear()
        cache.evict_and_flush(
            target_ram_bytes=partial.numel() * partial.element_size()
        )
        self.assertEqual(
            cache._get_ram_usage(),
            partial.numel() * partial.element_size(),
        )

    def test_automatic_eviction_reclaims_twenty_percent_after_small_overshoot(self):
        storage = FakeStorage(block_size=2, point_dim=3)
        cache = self.make_cache(storage)
        cache.upsert_dirty_block_batch({i: storage.data[i] for i in range(10)})
        cache.dirty_set.clear()
        original_bytes = cache._get_ram_usage()
        cache.max_ram_bytes = original_bytes * 5 // 4 - 1

        cache._maybe_evict()

        self.assertEqual(list(cache.cache_data), list(range(2, 10)))
        self.assertEqual(cache._get_ram_usage(), original_bytes * 8 // 10)
        cache._maybe_evict()
        self.assertEqual(len(cache.cache_data), 8)

    def test_automatic_eviction_does_not_run_at_threshold(self):
        storage = FakeStorage(block_size=2, point_dim=3)
        cache = self.make_cache(storage)
        cache.upsert_dirty_block_batch({i: storage.data[i] for i in range(10)})
        cache.dirty_set.clear()
        cache.max_ram_bytes = cache._get_ram_usage() * 5 // 4

        cache._maybe_evict()

        self.assertEqual(list(cache.cache_data), list(range(10)))

    @unittest.skipUnless(TORCH_AVAILABLE, "torch is required")
    def test_managed_ram_deduplicates_cache_and_flushing_storage(self):
        storage = FakeStorage(block_size=2, point_dim=3)
        cache = self.make_cache(storage)
        source = torch.ones((2, 3), dtype=torch.float32)
        cache.upsert_dirty_block_batch({5: source})
        cached = cache.cache_data[5]
        with cache.flushing_lock:
            cache.flushing_buffer[5] = (cached, time.time(), 1)

        expected_bytes = cached.numel() * cached.element_size()
        self.assertEqual(cache._get_ram_usage(), expected_bytes)
        self.assertEqual(cache._get_flushing_ram_usage(), expected_bytes)
        self.assertEqual(cache._get_managed_ram_usage(), expected_bytes)

    def test_stale_cache_commit_cannot_overwrite_newer_version(self):
        storage = FakeStorage(block_size=2, point_dim=3)
        cache = self.make_cache(storage)
        newer = torch.full((2, 3), 20.0)
        stale = torch.full((2, 3), 10.0)

        self.assertEqual(
            cache.upsert_dirty_block_batch(
                {5: newer},
                block_versions={5: 2},
                origin_iteration=33,
            ),
            1,
        )
        self.assertEqual(
            cache.upsert_dirty_block_batch(
                {5: stale},
                block_versions={5: 1},
                origin_iteration=1,
            ),
            0,
        )
        self.assertTrue(torch.equal(cache.cache_data[5], newer))
        self.assertEqual(cache.get_block_versions([5]), {5: 2})
        self.assertEqual(cache.block_origin_iterations[5], 33)
        self.assertEqual(
            cache._get_ram_usage(),
            newer.numel() * newer.element_size(),
        )

    def test_future_read_serves_urgent_without_second_ssd_read(self):
        storage = FakeStorage()
        storage.block_first_read = True
        cache = self.make_cache(storage)
        cache.set_timeline_enabled(True)

        self.assertEqual(cache.prefetch_future([7]), 1)
        self.assertTrue(storage.read_started.wait(timeout=2.0))

        thread, result, errors = self.run_prefetch_in_thread(cache, [7])
        time.sleep(0.05)
        self.assertTrue(thread.is_alive())

        storage.release_read.set()
        thread.join(timeout=2.0)

        self.assertFalse(thread.is_alive())
        self.assertEqual(errors, [])
        self.assertTrue(torch.equal(result[7], storage.data[7]))
        self.assertEqual(storage.read_counts[7], 1)

        stats = cache.get_stats()
        self.assertEqual(stats["urgent_prefetch_blocks"], 0)
        self.assertEqual(stats["future_prefetch_reserved"], 1)
        self.assertGreaterEqual(stats["inflight_wait_blocks"], 1)
        events = cache.drain_io_events()
        service_events = [
            event["operation"]
            for event in events
            if event["operation"] in {
                "ssd_read_future",
                "cpu_materialize_future",
            }
        ]
        self.assertEqual(
            service_events,
            ["ssd_read_future", "cpu_materialize_future"],
        )
        timeline_events = [
            event
            for event in events
            if event.get("start_ns") is not None
        ]
        self.assertEqual(
            [event["operation"] for event in timeline_events],
            [
                "prefetch_hint_enqueue",
                "prefetch_queue_wait",
                "ssd_read_future",
                "prefetch_end_to_end",
            ],
        )
        self.assertTrue(
            all(
                int(event["end_ns"]) >= int(event["start_ns"])
                for event in timeline_events
            )
        )

    def test_future_hint_skips_block_already_claimed_by_urgent(self):
        storage = FakeStorage()
        storage.block_first_read = True
        cache = self.make_cache(storage)

        thread, result, errors = self.run_prefetch_in_thread(cache, [3])
        self.assertTrue(storage.read_started.wait(timeout=2.0))

        self.assertEqual(cache.prefetch_future([3]), 0)

        storage.release_read.set()
        thread.join(timeout=2.0)

        self.assertFalse(thread.is_alive())
        self.assertEqual(errors, [])
        self.assertTrue(torch.equal(result[3], storage.data[3]))
        self.assertEqual(storage.read_counts[3], 1)
        self.assertGreaterEqual(cache.get_stats()["future_prefetch_skipped"], 1)

    def test_two_urgent_prefetches_share_one_ssd_read(self):
        storage = FakeStorage()
        storage.block_first_read = True
        cache = self.make_cache(storage)

        thread_a, result_a, errors_a = self.run_prefetch_in_thread(cache, [5])
        self.assertTrue(storage.read_started.wait(timeout=2.0))

        thread_b, result_b, errors_b = self.run_prefetch_in_thread(cache, [5])
        time.sleep(0.05)
        self.assertTrue(thread_b.is_alive())

        storage.release_read.set()
        thread_a.join(timeout=2.0)
        thread_b.join(timeout=2.0)

        self.assertFalse(thread_a.is_alive())
        self.assertFalse(thread_b.is_alive())
        self.assertEqual(errors_a, [])
        self.assertEqual(errors_b, [])
        self.assertTrue(torch.equal(result_a[5], storage.data[5]))
        self.assertTrue(torch.equal(result_b[5], storage.data[5]))
        self.assertEqual(storage.read_counts[5], 1)
        self.assertEqual(cache.get_stats()["urgent_prefetch_blocks"], 1)

    def test_flushing_buffer_hit_does_not_touch_ssd_or_inflight(self):
        storage = FakeStorage()
        cache = self.make_cache(storage)
        tensor = torch.full((storage.block_size, storage.point_dim), 9.0)

        with cache.flushing_lock:
            cache.flushing_buffer[9] = (tensor, time.time(), 0)
        try:
            result = cache.prefetch([9])
            self.assertTrue(torch.equal(result[9], tensor))
            self.assertEqual(storage.read_counts[9], 0)
            self.assertEqual(cache.get_stats()["inflight_read_blocks"], 0)
        finally:
            with cache.flushing_lock:
                cache.flushing_buffer.pop(9, None)

    def test_dirty_eviction_publishes_flushing_before_releasing_cache_lock(self):
        storage = FakeStorage()
        cache = self.make_cache(storage)
        expected = torch.full(
            (storage.block_size, storage.point_dim),
            5.0,
        )
        cache.upsert_dirty_block_batch(
            {5: expected},
            block_versions={5: 2},
            origin_iteration=33,
        )
        popped = threading.Event()
        original_pop = cache._pop_lru_cache_block_locked

        def observed_pop():
            value = original_pop()
            popped.set()
            return value

        cache._pop_lru_cache_block_locked = observed_pop
        cache._enqueue_dirty_flush = lambda *args, **kwargs: True
        cache.flushing_lock.acquire()
        thread = threading.Thread(target=lambda: cache.evict_and_flush(num_blocks=1))
        thread.start()
        self.assertTrue(popped.wait(timeout=2.0))

        acquired = cache.cache_lock.acquire(blocking=False)
        if acquired:
            cache.cache_lock.release()
        self.assertFalse(acquired)

        cache.flushing_lock.release()
        thread.join(timeout=2.0)
        self.assertFalse(thread.is_alive())
        tensor, source = cache._lookup_cached_or_flushing(5)
        self.assertEqual(source, "flushing")
        self.assertTrue(torch.equal(tensor, expected))

        with cache.cache_lock:
            cache.dirty_set.discard(5)
        with cache.flushing_lock:
            cache.flushing_buffer.pop(5, None)

    def test_urgent_stale_ssd_read_prefers_newer_flushing_version(self):
        storage = VersionedBlockingStorage()
        cache = self.make_cache(storage)
        thread, result, errors = self.run_prefetch_in_thread(cache, [5])
        self.assertTrue(storage.read_started.wait(timeout=2.0))

        newer = torch.full((storage.block_size, storage.point_dim), 20.0)
        with cache.cache_lock:
            cache.block_versions[5] = 2
            with cache.flushing_lock:
                cache.flushing_buffer[5] = (newer, time.time(), 2)
        storage.release_read.set()
        thread.join(timeout=2.0)

        self.assertEqual(errors, [])
        self.assertTrue(torch.equal(result[5], newer))
        self.assertEqual(storage.read_counts[5], 1)
        with cache.flushing_lock:
            cache.flushing_buffer.pop(5, None)

    def test_urgent_stale_ssd_read_retries_after_newer_ram_is_released(self):
        storage = VersionedBlockingStorage()
        cache = self.make_cache(storage)
        thread, result, errors = self.run_prefetch_in_thread(cache, [6])
        self.assertTrue(storage.read_started.wait(timeout=2.0))

        newer = torch.full((storage.block_size, storage.point_dim), 30.0)
        with storage.lock:
            storage.data[6] = newer
            storage.versions[6] = 2
        with cache.cache_lock:
            cache.block_versions[6] = 2
        storage.release_read.set()
        thread.join(timeout=2.0)

        self.assertEqual(errors, [])
        self.assertTrue(torch.equal(result[6], newer))
        self.assertEqual(storage.read_counts[6], 2)
        self.assertEqual(cache.get_block_versions([6]), {6: 2})

    def test_future_stale_ssd_read_prefers_newer_flushing_version(self):
        storage = VersionedBlockingStorage()
        cache = self.make_cache(storage)
        self.assertEqual(cache.prefetch_future([7], target_iteration=33), 1)
        self.assertTrue(storage.read_started.wait(timeout=2.0))

        newer = torch.full((storage.block_size, storage.point_dim), 40.0)
        with cache.cache_lock:
            cache.block_versions[7] = 2
            with cache.flushing_lock:
                cache.flushing_buffer[7] = (newer, time.time(), 2)
        storage.release_read.set()
        cache.future_prefetch_queue.join()

        result = cache.prefetch([7])
        self.assertTrue(torch.equal(result[7], newer))
        self.assertEqual(storage.read_counts[7], 1)
        with cache.flushing_lock:
            cache.flushing_buffer.pop(7, None)

    def test_partitioned_io_service_time_is_split_by_actual_bytes(self):
        storage = FakeStorage(block_size=2, point_dim=3)
        cache = self.make_cache(storage)
        full = torch.full((2, 3), 1.0)
        partial = torch.full((1, 3), 2.0)

        cache.record_partitioned_io_events(
            operation="ssd_write_async",
            tier="ssd",
            block_tensors={5: full, 6: partial},
            block_origin_iterations={5: 1, 6: 33},
            service_ms=9.0,
        )

        events = sorted(
            cache.drain_io_events(),
            key=lambda event: event["origin_iteration"],
        )
        self.assertEqual(events[0]["blocks"], 1)
        self.assertEqual(events[0]["bytes"], full.numel() * full.element_size())
        self.assertAlmostEqual(events[0]["service_ms"], 6.0)
        self.assertEqual(events[1]["blocks"], 1)
        self.assertEqual(
            events[1]["bytes"],
            partial.numel() * partial.element_size(),
        )
        self.assertAlmostEqual(events[1]["service_ms"], 3.0)

    def test_mixed_origin_dirty_flush_emits_one_event_per_origin(self):
        storage = FakeStorage(block_size=2, point_dim=3)
        cache = self.make_cache(storage)
        full = torch.full((2, 3), 1.0)
        partial = torch.full((1, 3), 2.0)
        cache.upsert_dirty_block_batch(
            {5: full, 6: partial},
            block_versions={5: 2, 6: 3},
            block_origin_iterations={5: 1, 6: 33},
        )

        self.assertEqual(cache.submit_dirty_blocks([5, 6]), 2)
        cache.flush_queue.join()

        events = sorted(
            (
                event
                for event in cache.drain_io_events()
                if event["operation"] == "ssd_write_async"
            ),
            key=lambda event: event["origin_iteration"],
        )
        self.assertEqual(
            [(event["origin_iteration"], event["blocks"]) for event in events],
            [(1, 1), (33, 1)],
        )
        self.assertEqual(events[0]["bytes"], full.numel() * full.element_size())
        self.assertEqual(
            events[1]["bytes"],
            partial.numel() * partial.element_size(),
        )

    def test_future_failure_wakes_urgent_and_allows_fallback_read(self):
        storage = FakeStorage()
        storage.block_first_read = True
        storage.fail_first_read = True
        cache = self.make_cache(storage)

        self.assertEqual(cache.prefetch_future([11]), 1)
        self.assertTrue(storage.read_started.wait(timeout=2.0))

        thread, result, errors = self.run_prefetch_in_thread(cache, [11])
        time.sleep(0.05)
        self.assertTrue(thread.is_alive())

        storage.release_read.set()
        thread.join(timeout=2.0)

        self.assertFalse(thread.is_alive())
        self.assertEqual(errors, [])
        self.assertTrue(torch.equal(result[11], storage.data[11]))
        self.assertEqual(storage.read_counts[11], 2)

        stats = cache.get_stats()
        self.assertEqual(stats["future_prefetch_errors"], 1)
        self.assertGreaterEqual(stats["inflight_fallback_blocks"], 1)


class RecordingStateStorage(FakeStorage):
    def __init__(self, block_size=2, point_dim=3):
        super().__init__(block_size=block_size, point_dim=point_dim)
        self.written_states = {}
        self.state_data = {}
        self.state_read_calls = []

    def write_patch(self, dirty_blocks, block_versions=None, block_states=None):
        with self.lock:
            if block_states:
                self.written_states.update(
                    {int(k): (v[0].clone(), int(v[1])) for k, v in block_states.items()}
                )
        return 1

    def read_block_states(self, block_ids):
        block_ids = list(block_ids)
        self.state_read_calls.append(block_ids)
        return {
            int(block_id): dict(self.state_data[int(block_id)])
            for block_id in block_ids
            if int(block_id) in self.state_data
        }


class StateExtentCacheTest(unittest.TestCase):
    def setUp(self):
        self.storage = RecordingStateStorage()
        self.cache = TieredCacheManager(
            self.storage, max_ram_gb=1, block_size=2, point_dim=3, verbose=False
        )

    def tearDown(self):
        shutdown = getattr(self.cache, "shutdown", None)
        if callable(shutdown):
            shutdown()

    @unittest.skipUnless(TORCH_AVAILABLE, "requires torch storage")
    def test_pageable_batch_avoids_cuda_queries_and_keeps_newest_independent_copy(self):
        from utils import scaling_diag as diag
        from unittest.mock import Mock

        source = torch.arange(12, dtype=torch.float32).reshape(4, 3)
        expected = source.clone()
        collector = Mock()
        with patch.object(torch.Tensor, "is_pinned", side_effect=AssertionError("CUDA query")), \
                patch.object(diag, "active", collector), patch.object(diag, "sampled", return_value=True):
            self.assertEqual(self.cache.upsert_dirty_block_batch(
                {0: source[:2], 1: source[2:]}, {0: 4, 1: 5}), 2)
            source.zero_()
            self.assertEqual(self.cache.upsert_dirty_block_batch({1: source[2:]}, {1: 4}), 0)
        names = [call.args[0] for call in collector.add.call_args_list]
        self.assertEqual(names.count("cache.alloc_cpu_sample"), 2)
        self.assertNotIn("cache.alloc_pinned_sample", names)
        self.assertTrue(torch.equal(self.cache.cache_data[0], expected[:2]))
        self.assertTrue(torch.equal(self.cache.cache_data[1], expected[2:]))
        self.assertEqual(self.cache.get_block_versions([0, 1]), {0: 4, 1: 5})

    @unittest.skipUnless(TORCH_AVAILABLE, "requires torch storage")
    def test_extent_can_publish_during_admission_with_flush_guards_intact(self):
        from concurrent.futures import ThreadPoolExecutor
        from strategies.tide_engine.gpu_resident_optimizer import GPUResidentAdam

        opt = GPUResidentAdam(device="cpu", block_size=2)
        try:
            opt.enable_state_extent(self.cache, quantization="int8")
            # Re-entering the optimizer factory used to register legacy callbacks.
            opt.bind_gaussian_cache(self.cache)
            self.assertEqual(self.cache._state_admission_listeners, [])
            self.assertEqual(self.cache._state_eviction_listeners, [])
            self.assertEqual(self.cache._state_flush_complete_listeners, [])
            self.assertEqual(self.cache._state_pending_predicate, opt.has_pending_state_encode)
            self.assertEqual(self.cache._state_flush_barrier, opt.wait_for_state_encode)
            tensor = torch.ones((2, 3))
            with ThreadPoolExecutor(1) as worker, opt._state_lock:
                publish = worker.submit(self.cache._publish_storage_block, 3, tensor, 7,
                                        promote_flushing=False)
                self.assertEqual(publish.result(timeout=2)[1:], (True, False))
                commit = worker.submit(self.cache.upsert_dirty_block_batch, {3: tensor}, {3: 8})
                self.assertEqual(commit.result(timeout=2), 1)
            self.assertEqual(self.cache.get_block_versions([3]), {3: 8})
        finally:
            opt.close()

    @unittest.skipUnless(TORCH_AVAILABLE, "requires torch storage")
    def test_legacy_listeners_work_for_separate_state_and_stop_on_extent_binding(self):
        from strategies.tide_engine.gpu_resident_optimizer import GPUResidentAdam

        opt = GPUResidentAdam(device="cpu", block_size=2)
        try:
            opt.bind_gaussian_cache(self.cache)
            opt.on_cpu_block_evicted(4)
            self.assertIn(4, opt._cpu_blocks_unavailable)
            self.assertEqual(self.cache._state_admission_listeners, [opt.on_cpu_block_available])
            self.cache._publish_storage_block(4, torch.ones((2, 3)), 1, promote_flushing=False)
            self.assertNotIn(4, opt._cpu_blocks_unavailable)
            opt.enable_state_extent(self.cache)
            opt.on_cpu_block_evicted(4)
            self.assertNotIn(4, opt._cpu_blocks_unavailable)
        finally:
            opt.close()

    @unittest.skipUnless(TORCH_AVAILABLE, "requires torch storage")
    def test_extent_factory_does_not_register_legacy_callbacks_on_reuse(self):
        from tests.test_resident_checkpoint_engine_integration import real_factory

        factory, created = real_factory()
        model = types.SimpleNamespace(
            args=types.SimpleNamespace(paper_optimizer_state_mode="resident_ssd_cache",
                                       gaussian_block_size=2),
            _block_reader=types.SimpleNamespace(_cache=self.cache),
        )
        opt = factory(model, 32)
        try:
            self.assertIs(factory(model, 32), opt)
            self.assertEqual(created, [opt])
            self.assertEqual(self.cache._state_admission_listeners, [])
            self.assertEqual(self.cache._state_eviction_listeners, [])
            self.assertEqual(self.cache._state_flush_complete_listeners, [])
        finally:
            opt.close()

    @unittest.skipUnless(TORCH_AVAILABLE, "requires torch storage")
    def test_rejected_extent_submission_releases_both_version_and_staging(self):
        from contextlib import nullcontext
        from unittest.mock import Mock, patch
        from strategies.tide_engine.distributed_engine import DistributedResidentState, _flush_blocks

        state = DistributedResidentState(block_versions={3: 5})
        state.mark_dirty_blocks([3], iteration=32)
        payload = Mock(block_ids=[3])
        manager = Mock()
        manager.stage_updated_blocks.return_value = payload
        adapter = Mock(cache=self.cache)
        adapter.submit_cache_writeback.side_effect = RuntimeError("rejected before enqueue")
        with patch("strategies.tide_engine.distributed_engine.tide_range", nullcontext), \
                self.assertRaisesRegex(RuntimeError, "rejected"):
            _flush_blocks(adapter, manager, state, [3], paired_extent=True)
        payload.release.assert_called_once_with()
        self.assertEqual(state.gpu_dirty_versions, {3: 6})
        self.assertEqual(self.cache._pending_extent_versions, {})
        self.assertEqual(self.cache._snapshot_versions, {})

    @unittest.skipUnless(TORCH_AVAILABLE, "requires torch storage")
    def test_extent_lru_cannot_separate_two_halves_of_distributed_writeback(self):
        from strategies.tide_engine.gpu_resident_optimizer import GPUResidentAdam

        opt = GPUResidentAdam(device="cpu", block_size=2)
        opt.enable_state_extent(self.cache)
        self.addCleanup(opt.close)
        cache = self.cache
        old, new = torch.zeros((2, 3)), torch.ones((2, 3))
        cache._publish_storage_block(3, old, 5, promote_flushing=False)
        cache._publish_storage_block(4, old, 5, promote_flushing=False)
        cache.begin_extent_writeback({3: 6, 4: 7})
        # Parameter 3 arrives first. Parameter 4 is still at its old version.
        cache.upsert_dirty_block_batch({3: new}, {3: 6})
        self.assertEqual(opt._state_block_versions(iter([3, 4])), [6, 7])
        cache._publish_storage_block(5, old, 1, promote_flushing=False)
        cache.evict_and_flush(num_blocks=3)
        self.assertEqual(set(cache.cache_data), {3, 4})
        self.assertEqual(cache.submit_dirty_blocks([3]), 0)
        with self.assertRaisesRegex(RuntimeError, "incomplete"):
            cache.flush_all_dirty()
        for block, version in zip([3, 4], opt._state_block_versions([3, 4])):
            cache.attach_block_state(block, new, step=10, state_version=version)
        cache.finish_extent_snapshots()
        # A delayed old write cannot consume the new state before parameter 4.
        self.assertEqual(cache._state_payloads_for_flush([4], {4: 5}), {})
        cache._forget_flushed_states([4], {4: 5})
        cache.evict_and_flush(num_blocks=2)
        cache.flush_queue.join()
        self.assertEqual(set(self.storage.written_states), {3})
        self.assertEqual(set(cache.cache_data), {4})
        self.assertEqual(cache.peek_block_state(4)["version"], 7)
        cache.upsert_dirty_block_batch({4: new}, {4: 7})
        cache.evict_and_flush(num_blocks=1)
        cache.flush_queue.join()
        self.assertEqual(set(self.storage.written_states), {3, 4})
        self.assertEqual(cache._pending_extent_versions, {})
        self.assertEqual(cache.state_payload_stats(), (0, 0))

    @unittest.skipUnless(TORCH_AVAILABLE, "requires torch storage")
    def test_cache_blocks_survive_writeback_slot_reuse(self):
        staging = torch.ones((128, 3))
        self.assertEqual(self.cache.upsert_dirty_block_batch({0: staging[:2]}), 1)
        staging.zero_()
        block = self.cache.cache_data[0]
        self.assertTrue(bool((block == 1).all()))
        self.assertEqual(block.untyped_storage().nbytes(), block.numel() * block.element_size())

    def count_state_lock_acquisitions(self):
        original = self.cache.state_payloads_lock

        class CountingLock:
            acquisitions = 0

            def __enter__(self):
                original.acquire()
                self.acquisitions += 1
                return self

            def __exit__(self, *args):
                original.release()

        return CountingLock()

    def test_peek_block_states_snapshots_present_records_under_one_lock(self):
        self.cache.attach_block_state(0, torch.full((2, 3), 1.0), step=2, state_version=3)
        self.cache.attach_block_state(1, torch.full((1, 3), 2.0), step=4, state_version=5)
        self.seed_clean_state(5)
        self.cache.state_prefetch([5])
        lock = self.count_state_lock_acquisitions()
        with patch.object(self.cache, "state_payloads_lock", lock):
            records = self.cache.peek_block_states(iter([0, 1, 0, 5, 99]))
        self.assertEqual(lock.acquisitions, 1)
        self.assertEqual(set(records), {0, 1})
        for block_id, record in records.items():
            single = self.cache.peek_block_state(block_id)
            self.assertEqual(set(record), set(single))
            self.assertIs(record["payload"], single["payload"])
            self.assertIs(record["tensor"], record["payload"])
            self.assertEqual((record["step"], record["version"]),
                             (single["step"], single["version"]))
        records[0]["step"] = -1
        self.assertEqual(self.cache.peek_block_state(0)["step"], 2)
        self.assertEqual(self.cache.peek_block_states([]), {})

    def test_consume_block_states_matches_all_generations_under_one_lock(self):
        for block_id in (0, 1, 2):
            self.cache.attach_block_state(block_id, torch.full((2, 3), float(block_id)),
                                          step=4, state_version=5)
        records = self.cache.peek_block_states([0, 1])
        records[1]["step"], records[1]["version"] = "4", "5"
        lock = self.count_state_lock_acquisitions()
        with patch.object(self.cache, "state_payloads_lock", lock):
            self.assertIsNone(self.cache.consume_block_states_if_match(records))
        self.assertEqual(lock.acquisitions, 1)
        self.assertEqual(set(self.cache.peek_block_states([0, 1, 2])), {2})
        self.assertEqual(self.cache.state_payload_stats(), (1, 24))

    def test_consume_block_states_invalidates_clean_records_absent_from_ram(self):
        record = self.seed_clean_state()
        self.cache.state_prefetch([5])
        epoch = self.cache._clean_state_cache_epoch
        self.cache.consume_block_states_if_match({
            5: {"payload": record["tensor"], "step": 13, "version": 6}, 99: {},
        })
        self.assertEqual(self.cache._clean_state_cache_epoch, epoch + 2)
        self.assertEqual(self.cache.state_prefetch([5], allow_storage=False), {})
        self.assertEqual(self.cache._clean_state_cache_bytes, 0)
        self.assertEqual(self.cache.state_payload_stats(), (0, 0))
        self.assertEqual(self.storage.state_read_calls, [[5]])

    def test_consume_block_states_mismatch_rolls_back_payloads_and_clean_cache(self):
        self.cache.attach_block_state(0, torch.full((2, 3), 1.0), step=2, state_version=3)
        self.cache.attach_block_state(1, torch.full((2, 3), 2.0), step=4, state_version=5)
        self.seed_clean_state()
        self.cache.state_prefetch([5])
        epoch = self.cache._clean_state_cache_epoch
        for field, value in (("payload", torch.full((2, 3), 2.0)),
                             ("step", 99), ("version", 99), ("step", "invalid")):
            with self.subTest(field=field, value=value):
                records = self.cache.peek_block_states([0, 1])
                records[1][field] = value
                with self.assertRaisesRegex(RuntimeError, "state changed during consume for block 1"):
                    self.cache.consume_block_states_if_match({5: {}, **records})
                self.assertEqual(set(self.cache.peek_block_states([0, 1])), {0, 1})
                self.assertEqual(self.cache.peek_block_state(1)["step"], 4)
                self.assertEqual(self.cache.peek_block_state(1)["version"], 5)
                self.assertEqual(self.cache.state_payload_stats(), (2, 48))
                self.assertIn(5, self.cache._clean_state_read_cache)
                self.assertEqual(self.cache._clean_state_cache_epoch, epoch)
        records = self.cache.peek_block_states([0, 1])
        self.cache.attach_block_state(1, torch.full((2, 3), 9.0), step=6, state_version=7)
        with self.assertRaisesRegex(RuntimeError, "state changed during consume for block 1"):
            self.cache.consume_block_states_if_match(records)
        self.assertIs(self.cache.peek_block_state(0)["payload"], records[0]["payload"])
        self.assertEqual(self.cache.peek_block_state(1)["version"], 7)
        self.assertEqual(self.cache.state_payload_stats(), (2, 48))

    def test_state_payload_stats_tracks_tensor_mutations_flush_and_shutdown(self):
        self.assertEqual(self.cache.state_payload_stats(), (0, 0))
        self.cache.attach_block_state(0, torch.ones(3, dtype=torch.float64), state_version=1)
        self.assertEqual(self.cache.state_payload_stats(), (1, 24))
        self.cache.attach_block_state(0, torch.ones(2, dtype=torch.float32), state_version=2)
        self.cache.attach_block_state(1, torch.ones(3, dtype=torch.int16), state_version=3)
        self.assertEqual(self.cache.state_payload_stats(), (2, 14))
        self.cache.attach_block_state(0, None)
        self.cache.take_block_state(99)
        self.assertEqual(self.cache.state_payload_stats(), (2, 14))
        record = self.cache.peek_block_state(0)
        self.assertIsNone(self.cache.take_block_state_if_match(
            0, payload=record["payload"], step=0, version=1
        ))
        self.assertEqual(self.cache.state_payload_stats(), (2, 14))
        self.cache.take_block_state_if_match(0, payload=record["payload"], step=0, version=2)
        self.assertEqual(self.cache.state_payload_stats(), (1, 6))
        self.cache._forget_flushed_states([1], {1: 2})
        self.assertEqual(self.cache.state_payload_stats(), (1, 6))
        self.cache._forget_flushed_states([1], {1: 3})
        self.assertEqual(self.cache.state_payload_stats(), (0, 0))
        self.cache.attach_block_state(0, torch.ones(2))
        self.cache.take_block_state(0)
        self.assertEqual(self.cache.state_payload_stats(), (0, 0))
        self.seed_clean_state()
        self.cache.enable_state_prefetch()
        self.cache._prefetch_states_for([5])
        self.assertEqual(self.cache.state_payload_stats(), (0, 0))
        self.cache.attach_block_state(0, torch.ones(2))
        self.cache.shutdown()
        self.assertEqual(self.cache.state_payload_stats(), (0, 0))

    @unittest.skipUnless(hasattr(_MODULE.StatePayload, "compressed_size"),
                         "real StatePayload is required")
    def test_state_payload_stats_counts_encoded_bytes_and_avoids_scanning(self):
        class NoScanDict(dict):
            def __iter__(self):
                raise AssertionError("state stats must not iterate payloads")

            values = items = keys = __iter__

        payload = _MODULE.StatePayload(
            codec="fp32_v1", row_count=2, raw_size=1024, payload=b"x" * 16
        )
        self.cache.attach_block_state(0, payload, step=2, state_version=3)
        self.cache.attach_block_state(1, torch.ones(3))
        self.cache.state_payloads = NoScanDict(self.cache.state_payloads)
        self.assertEqual(self.cache.state_payload_stats(), (2, 28))
        record = self.cache.peek_block_states([0])[0]
        self.assertIs(record["payload"], payload)
        self.assertNotIn("tensor", record)
        self.cache.attach_block_state(1, payload)
        self.assertEqual(self.cache.state_payload_stats(), (2, 32))
        self.cache.consume_block_states_if_match({0: record})
        self.assertEqual(self.cache.state_payload_stats(), (1, 16))
        self.cache.take_block_state(1)
        self.assertEqual(self.cache.state_payload_stats(), (0, 0))

    def test_attach_state_flushes_with_block_and_pairs_version(self):
        state = torch.full((2, 118), 7.0)
        with self.cache.cache_lock:
            self.cache._store_cache_block_locked(0, torch.full((2, 3), 1.0))
            self.cache.block_versions[0] = 1
            self.cache.dirty_set.add(0)
        self.cache.attach_block_state(0, state, step=5)
        self.cache._flush_dirty_blocks(
            {0: torch.full((2, 3), 2.0)}, block_versions={0: 2}, mode="sync"
        )
        self.assertIn(0, self.storage.written_states)
        written, step = self.storage.written_states[0]
        self.assertTrue(torch.equal(written, state))
        self.assertEqual(step, 5)
        self.assertIsNone(self.cache.peek_block_state(0))

    def test_state_prefetch_prefers_attached_then_storage(self):
        attached = torch.full((2, 118), 1.0)
        self.cache.attach_block_state(0, attached, step=2)
        self.storage.state_data[1] = {
            "tensor": torch.full((2, 118), 3.0),
            "row_count": 2,
            "step": 9,
            "version": 4,
        }
        result = self.cache.state_prefetch([0, 1])
        self.assertTrue(torch.equal(result[0]["tensor"], attached))
        self.assertEqual(result[1]["step"], 9)

    def test_background_state_prefetch_populates_only_clean_cache(self):
        self.cache.enable_state_prefetch(True)
        self.storage.state_data[5] = {
            "tensor": torch.full((2, 118), 5.0),
            "row_count": 2,
            "step": 13,
            "version": 6,
        }
        self.cache._prefetch_states_for([5, 6])
        payload = self.cache.state_prefetch([5], allow_storage=False)[5]
        self.assertIsNotNone(payload)
        self.assertTrue(torch.equal(payload["tensor"], torch.full((2, 118), 5.0)))
        self.assertEqual(payload["step"], 13)
        self.assertIsNone(self.cache.peek_block_state(5))
        self.assertIsNone(self.cache.peek_block_state(6))
        self.assertEqual(self.cache.state_payloads, {})
        self.assertEqual(self.storage.state_read_calls, [[5, 6]])

    def seed_clean_state(self, block_id=5, *, columns=118):
        record = {
            "tensor": torch.full((2, columns), float(block_id)),
            "step": 13,
            "version": 6,
        }
        self.storage.state_data[block_id] = record
        return record

    def test_state_prefetch_reuses_storage_read_and_keeps_results_independent(self):
        record = self.seed_clean_state()
        first = self.cache.state_prefetch(iter([5, 5]))
        first[5]["step"] = -1
        second = self.cache.state_prefetch([5])
        self.assertEqual(self.storage.state_read_calls, [[5]])
        self.assertEqual(second[5]["step"], 13)
        self.assertIs(second[5]["tensor"], record["tensor"])
        self.assertEqual(self.cache._clean_state_cache_bytes, 2 * 118 * 4)
        self.assertEqual(self.cache.max_clean_state_cache_bytes, 256 * 1024 * 1024)
        self.assertIsNone(self.cache.peek_block_state(5))
        self.assertEqual(self.cache.state_payloads, {})

    def test_clean_state_does_not_trigger_eviction_writeback(self):
        self.seed_clean_state()
        self.cache.state_prefetch([5])
        with self.cache.cache_lock:
            self.cache._store_cache_block_locked(5, self.storage.data[5])
        with patch.object(self.storage, "write_patch") as write, patch.object(
            self.cache, "_enqueue_dirty_flush"
        ) as enqueue:
            self.cache.evict_and_flush(num_blocks=1)
            enqueue.assert_not_called()
            write.assert_not_called()
        self.assertEqual(self.cache.dirty_set, set())
        self.assertEqual(self.cache.state_payloads, {})
        self.assertEqual(self.cache._clean_state_read_cache, {})
        self.assertEqual(self.cache._clean_state_cache_bytes, 0)

    def test_clean_state_invalidated_by_state_mutation_and_flush_helpers(self):
        for operation in ("attach", "take", "take_if_match", "flush", "forget"):
            with self.subTest(operation=operation):
                record = self.seed_clean_state()
                self.cache.state_prefetch([5])
                self.assertIn(5, self.cache._clean_state_read_cache)
                if operation == "attach":
                    newer = torch.full((2, 118), 99.0)
                    self.cache.attach_block_state(5, newer, step=20, state_version=7)
                    result = self.cache.state_prefetch([5])[5]
                    self.assertEqual(result["step"], 20)
                    self.assertTrue(torch.equal(result["tensor"], newer))
                    self.cache.take_block_state(5)
                elif operation == "take":
                    self.assertIsNone(self.cache.take_block_state(5))
                elif operation == "take_if_match":
                    self.assertIsNone(self.cache.take_block_state_if_match(
                        5, payload=record["tensor"], step=13, version=6
                    ))
                elif operation == "flush":
                    self.assertEqual(self.cache._state_payloads_for_flush([5], {5: 6}), {})
                else:
                    self.cache._forget_flushed_states([5], {5: 6})
                self.assertNotIn(5, self.cache._clean_state_read_cache)
                self.assertEqual(self.cache._clean_state_cache_bytes, 0)
                self.assertEqual(self.cache.state_prefetch([5], allow_storage=False), {})

    def test_take_if_match_preserves_newer_attached_generation(self):
        state = torch.full((2, 118), 2.0)
        self.cache.attach_block_state(5, state, step=2, state_version=3)
        attached = self.cache.peek_block_state(5)
        self.assertIsNone(self.cache.take_block_state_if_match(
            5, payload=attached["payload"], step=1, version=3
        ))
        self.assertEqual(self.cache.peek_block_state(5)["step"], 2)
        taken = self.cache.take_block_state_if_match(
            5, payload=attached["payload"], step=2, version=3
        )
        self.assertIs(taken["payload"], attached["payload"])
        self.assertIsNone(self.cache.peek_block_state(5))

    def test_clean_state_lru_byte_cap_and_oversized_payload(self):
        for block_id in (1, 2, 3):
            self.seed_clean_state(block_id, columns=2)
        self.cache.max_clean_state_cache_bytes = 32
        self.cache.state_prefetch([1, 2])
        self.cache.state_prefetch([1], allow_storage=False)
        self.cache.state_prefetch([3])
        self.assertEqual(list(self.cache._clean_state_read_cache), [1, 3])
        self.assertEqual(self.cache._clean_state_cache_bytes, 32)
        self.assertEqual(self.cache.state_prefetch([2], allow_storage=False), {})
        self.seed_clean_state(4, columns=5)
        self.assertIn(4, self.cache.state_prefetch([4]))
        self.assertEqual(list(self.cache._clean_state_read_cache), [1, 3])
        self.assertEqual(self.cache._clean_state_cache_bytes, 32)
        self.cache.state_prefetch([2])
        self.assertEqual(list(self.cache._clean_state_read_cache), [3, 2])
        self.assertEqual(self.cache._clean_state_cache_bytes, 32)
        self.assertEqual(self.storage.state_read_calls, [[1, 2], [3], [4], [2]])

    def test_zero_byte_cap_and_missing_storage_records(self):
        self.cache.max_clean_state_cache_bytes = 0
        self.seed_clean_state()
        self.assertEqual(self.cache.state_prefetch([5, 6], allow_storage=False), {})
        self.assertEqual(self.storage.state_read_calls, [])
        self.assertIn(5, self.cache.state_prefetch([5, 6]))
        self.assertEqual(self.cache.state_prefetch([6]), {})
        self.cache.state_prefetch([5])
        self.assertEqual(self.storage.state_read_calls, [[5, 6], [6], [5]])
        self.assertEqual(self.cache._clean_state_read_cache, {})
        self.assertEqual(self.cache._clean_state_cache_bytes, 0)

    @unittest.skipUnless(hasattr(_MODULE.StatePayload, "compressed_size"),
                         "real StatePayload is required")
    def test_clean_state_counts_encoded_bytes_and_tensor_aliases(self):
        payload = _MODULE.StatePayload(
            codec="fp32_v1", row_count=2, raw_size=16, payload=b"x" * 16
        )
        tensor = torch.full((2, 2), 1.0)
        self.storage.state_data[5] = {
            "payload": payload, "tensor": tensor, "tensor_alias": tensor,
            "step": 1, "version": 1,
        }
        self.cache.max_clean_state_cache_bytes = 32
        self.assertIs(self.cache.state_prefetch([5])[5]["payload"], payload)
        self.cache.state_prefetch([5])
        self.assertEqual(self.storage.state_read_calls, [[5]])
        self.assertEqual(self.cache._clean_state_cache_bytes, 32)
        self.cache.take_block_state(5)
        self.assertEqual(self.cache._clean_state_cache_bytes, 0)

    def test_state_read_cannot_repopulate_cache_after_invalidation(self):
        record = self.seed_clean_state()
        read_started = threading.Event()
        release_read = threading.Event()
        original_read = self.storage.read_block_states
        result, errors = {}, []

        def blocking_read(block_ids):
            records = original_read(block_ids)
            read_started.set()
            if not release_read.wait(timeout=2.0):
                raise TimeoutError("state read was not released")
            return records

        def prefetch():
            try:
                result.update(self.cache.state_prefetch([5]))
            except Exception as error:
                errors.append(error)

        with patch.object(self.storage, "read_block_states", side_effect=blocking_read):
            thread = threading.Thread(target=prefetch)
            thread.start()
            try:
                self.assertTrue(read_started.wait(timeout=2.0))
                self.cache.attach_block_state(5, record["tensor"], step=20, state_version=7)
            finally:
                release_read.set()
                thread.join(timeout=2.0)
        self.assertFalse(thread.is_alive())
        self.assertEqual(errors, [])
        self.assertEqual(result[5]["step"], 20)
        self.assertEqual(self.cache._clean_state_read_cache, {})
        self.assertEqual(self.cache._clean_state_cache_bytes, 0)
        self.cache.take_block_state(5)

    def test_invalidated_storage_read_is_not_retained(self):
        self.seed_clean_state()
        original_read = self.storage.read_block_states

        def read_then_invalidate(block_ids):
            records = original_read(block_ids)
            self.cache.take_block_state(5)
            return records

        with patch.object(self.storage, "read_block_states", side_effect=read_then_invalidate):
            self.assertIn(5, self.cache.state_prefetch([5]))
        self.assertEqual(self.cache._clean_state_read_cache, {})
        self.assertEqual(self.cache._clean_state_cache_bytes, 0)
        self.cache.state_prefetch([5])
        self.assertEqual(self.storage.state_read_calls, [[5], [5]])

    def test_flush_helpers_preserve_newer_attached_state(self):
        state = torch.full((2, 118), 9.0)
        self.cache.attach_block_state(5, state, step=9, state_version=10)
        self.assertEqual(self.cache._state_payloads_for_flush([5], {5: 9}), {})
        self.cache._forget_flushed_states([5], {5: 9})
        attached = self.cache.peek_block_state(5)
        self.assertEqual(attached["version"], 10)
        flushed = self.cache._state_payloads_for_flush([5], {5: 10})
        self.assertIs(flushed[5][0], attached["payload"])
        self.cache._forget_flushed_states([5], {5: 10})
        self.assertIsNone(self.cache.peek_block_state(5))

    def test_shutdown_clears_clean_state_without_writeback(self):
        self.seed_clean_state()
        self.cache.state_prefetch([5])
        with patch.object(self.storage, "write_patch") as write:
            self.cache.shutdown()
            write.assert_not_called()
        self.assertEqual(self.cache._clean_state_read_cache, {})
        self.assertEqual(self.cache._clean_state_cache_bytes, 0)


if __name__ == "__main__":
    unittest.main()
