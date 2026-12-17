import threading
import time
import unittest
from queue import Queue

import torch

from storage.block_reader import TieredCacheBlockReader
# KMeans is used only by camera clustering, outside this cache commit fixture.
try:
    from storage.tide_storage_adapter import TideStorageAdapter
except ModuleNotFoundError as error:
    if error.name not in ('sklearn', 'sklearn.cluster'):
        raise
    import sys
    from types import ModuleType
    from unittest.mock import patch
    cluster = ModuleType('sklearn.cluster')

    def _unused_kmeans(*args, **kwargs):
        raise AssertionError("Cache commit tests must not invoke camera clustering")

    cluster.KMeans = _unused_kmeans
    with patch.dict(sys.modules, {'sklearn': ModuleType('sklearn'), 'sklearn.cluster': cluster}):
        from storage.tide_storage_adapter import TideStorageAdapter


# CPU logical tests exercise cache/lease contracts without CUDA profiling.
def setUpModule():
    if not torch.cuda.is_available():
        from unittest.mock import patch
        for target in ('torch.cuda.nvtx.range_push', 'torch.cuda.nvtx.range_pop'):
            mock = patch(target, return_value=None)
            mock.start()
            unittest.addModuleCleanup(mock.stop)


class _Payload:
    def __init__(self, block_id, tensor):
        self.block_ids = [block_id]
        self.tensor = tensor
        self.ready = threading.Event()
        self.released = threading.Event()

    def wait_gpu(self):
        self.ready.wait(timeout=2.0)

    def wait(self):
        if not self.ready.wait(timeout=2.0):
            raise TimeoutError("payload was not released")
        return {self.block_ids[0]: self.tensor}

    def release(self):
        self.released.set()


class _Storage:
    """Explicit backing-storage health contract for this adapter fixture."""

    def __init__(self):
        self.failure = None

    def assert_healthy(self):
        if self.failure is not None:
            raise self.failure


class _Cache:
    def __init__(self, block_id, tensor):
        self.data = {block_id: tensor}
        self.future_hints = []

    def prefetch(self, block_ids):
        return {block_id: self.data[block_id] for block_id in block_ids}

    def prefetch_future(self, block_ids):
        self.future_hints.append(list(block_ids))
        return len(block_ids)


class _ResidentState:
    def __init__(self, block_ids, origin_iterations=None):
        self._dirty = set(block_ids)
        self._origin_iterations = dict(origin_iterations or {})

    def dirty_blocks(self):
        return sorted(self._dirty)

    def mark_blocks_written_back(self, block_ids):
        self._dirty.difference_update(block_ids)

    def origins_for_blocks(self, block_ids):
        return {
            block_id: self._origin_iterations[block_id]
            for block_id in block_ids
            if block_id in self._origin_iterations
        }

    def latest_dirty_iteration(self, block_ids):
        origins = set(self.origins_for_blocks(block_ids).values())
        return next(iter(origins)) if len(origins) == 1 else None


class _WorkingSet:
    def __init__(self, payloads):
        self.payloads = payloads
        self.stage_kwargs = []

    def stage_updated_blocks(self, block_ids, **kwargs):
        payload = _Payload(block_ids[0], torch.full((4, 59), 9.0))
        payload.origin_iteration = kwargs.get("origin_iteration")
        payload.block_origin_iterations = kwargs.get(
            "block_origin_iterations",
            {},
        )
        payload.ready.set()
        self.payloads.append(payload)
        self.stage_kwargs.append(dict(kwargs))
        return payload


class AsyncCacheCommitTest(unittest.TestCase):
    def setUp(self):
        self.adapter = TideStorageAdapter.__new__(TideStorageAdapter)
        self.adapter.block_owner = None
        self.adapter.owner_rank = None
        self.adapter.storage = _Storage()
        self.adapter.execution_metrics = {
            "paper_cache_sync_calls": 0,
            "paper_cache_sync_blocks": 0,
            "paper_cache_sync_staged_blocks": 0,
            "paper_bounds_refresh_blocks": 0,
            "background_cache_commit_jobs": 0,
            "background_cache_commit_blocks": 0,
            "background_cache_commit_waits": 0,
        }
        self.adapter._cache_commit_queue = Queue()
        self.adapter._cache_commit_lock = threading.RLock()
        self.adapter._pending_cache_commits = {}
        self.adapter._cache_commit_error = None
        self.adapter._cache_commit_thread = None
        self.payloads = []
        self.refresh_bounds_flags = []
        self.sync_origin_metadata = []
        self.cache = _Cache(3, torch.zeros(4, 59))
        self.adapter.cache = self.cache

        def sync_cache(
            updated,
            *,
            refresh_bounds=True,
            origin_iteration=None,
            block_origin_iterations=None,
        ):
            self.refresh_bounds_flags.append(bool(refresh_bounds))
            self.sync_origin_metadata.append(
                {
                    "origin_iteration": origin_iteration,
                    "block_origin_iterations": block_origin_iterations,
                }
            )
            self.cache.data.update(
                {block_id: tensor.clone() for block_id, tensor in updated.items()}
            )
            return len(updated)

        self.adapter.sync_cache_from_cpu_views = sync_cache
        self.adapter._start_cache_commit_worker()

    def tearDown(self):
        for payload in self.payloads:
            payload.ready.set()
        # Cleanup must not call a health-checked public drain: failure tests
        # deliberately leave storage poisoned while the worker still needs a
        # stop sentinel and any already queued payloads must be released.
        try:
            self.adapter._cache_commit_queue.join()
        finally:
            self.adapter._cache_commit_queue.put(None)
            self.adapter._cache_commit_queue.join()
            self.adapter._cache_commit_thread.join(timeout=2.0)
        self.assertFalse(self.adapter._cache_commit_thread.is_alive())

    def test_reader_waits_for_new_version_and_hint_skips_pending_block(self):
        updated = torch.full((4, 59), 7.0)
        payload = _Payload(3, updated)
        self.payloads.append(payload)
        self.assertEqual(self.adapter.submit_cache_writeback(payload), 1)

        reader = TieredCacheBlockReader(
            cache_manager=self.cache,
            total_gaussians=16,
            block_size=4,
            before_read=self.adapter.wait_for_cache_blocks,
            filter_hint=self.adapter.filter_cache_prefetch_candidates,
        )
        self.assertEqual(reader.hint_future([3]), 0)
        self.assertEqual(self.cache.future_hints, [])

        result = {}
        thread = threading.Thread(
            target=lambda: result.update(reader.read_blocks([3])),
        )
        thread.start()
        time.sleep(0.05)
        self.assertTrue(thread.is_alive())

        payload.ready.set()
        thread.join(timeout=2.0)
        self.assertFalse(thread.is_alive())
        self.assertTrue(torch.equal(result[3], updated))
        self.assertTrue(payload.released.is_set())
        self.assertEqual(self.refresh_bounds_flags[-1], True)

    def test_adapter_wait_and_drain_propagate_storage_failure(self):
        failure = RuntimeError("storage fail-stop")
        self.adapter.storage.failure = failure
        for action in (
            lambda: self.adapter.wait_for_cache_blocks([3]),
            self.adapter.drain_cache_writebacks,
            self.adapter.drain_storage_writebacks,
        ):
            with self.subTest(action=action):
                with self.assertRaisesRegex(RuntimeError, "storage fail-stop") as caught:
                    action()
                self.assertIs(caught.exception, failure)

    def test_failed_storage_drain_still_finishes_pending_cache_payload(self):
        payload = _Payload(3, torch.full((4, 59), 5.0))
        self.payloads.append(payload)
        self.adapter.submit_cache_writeback(payload)
        self.adapter.storage.failure = RuntimeError("storage fail-stop")
        payload.ready.set()
        with self.assertRaisesRegex(RuntimeError, "storage fail-stop"):
            self.adapter.drain_cache_writebacks()
        self.assertTrue(payload.released.is_set())
        self.assertEqual(self.adapter._cache_commit_queue.unfinished_tasks, 0)
        # tearDown keeps this failure installed and must nevertheless stop the worker.

    def test_training_commit_skips_duplicate_cpu_bounds_refresh(self):
        payload = _Payload(3, torch.full((4, 59), 5.0))
        self.payloads.append(payload)
        self.assertEqual(
            self.adapter.submit_cache_writeback(
                payload,
                bounds_managed_externally=True,
            ),
            1,
        )
        payload.ready.set()
        self.adapter.drain_cache_writebacks()
        self.assertEqual(self.refresh_bounds_flags[-1], False)

    def test_checkpoint_flushes_gpu_dirty_resident_blocks(self):
        resident = _ResidentState([3], origin_iterations={3: 33})
        working_set = _WorkingSet(self.payloads)
        self.adapter.bind_resident_writeback(resident, working_set)

        self.assertEqual(self.adapter.flush_resident_dirty(), 1)
        self.assertEqual(
            working_set.stage_kwargs,
            [{"block_origin_iterations": {3: 33}, "origin_iteration": 33}],
        )
        self.assertEqual(
            self.sync_origin_metadata,
            [{"block_origin_iterations": {3: 33}, "origin_iteration": 33}],
        )
        self.assertEqual(resident.dirty_blocks(), [])
        self.assertTrue(torch.equal(self.cache.data[3], torch.full((4, 59), 9.0)))
        self.assertTrue(self.payloads[-1].released.is_set())

    def test_checkpoint_waits_for_already_pending_gpu_commit(self):
        payload = _Payload(3, torch.full((4, 59), 6.0))
        self.payloads.append(payload)
        self.assertEqual(self.adapter.submit_cache_writeback(payload), 1)
        self.adapter.bind_resident_writeback(_ResidentState([]), _WorkingSet([]))

        thread = threading.Thread(target=self.adapter.flush_resident_dirty)
        thread.start()
        time.sleep(0.05)
        self.assertTrue(thread.is_alive())
        payload.ready.set()
        thread.join(timeout=2.0)

        self.assertFalse(thread.is_alive())
        self.assertTrue(torch.equal(self.cache.data[3], torch.full((4, 59), 6.0)))


if __name__ == "__main__":
    unittest.main()


class PaperWritebackIsolationTest(unittest.TestCase):
    def test_omega_refresh_reads_owned_cache_after_staging_release(self):
        from types import SimpleNamespace
        from strategies.tide_engine.runtime import apply_paper_writeback_payload
        staging = torch.full((4, 59), 7.0)
        payload = _Payload(3, staging)
        payload.ready.set()
        cached = {}
        refreshed = {}

        def release():
            payload.released.set()
            # Simulate immediate reuse by the next D2H writer.
            staging.fill_(-9)

        payload.release = release

        def commit(blocks, **kwargs):
            cached.update({bid: tensor.clone() for bid, tensor in blocks.items()})
            return len(blocks)

        def refresh(**kwargs):
            self.assertTrue(payload.released.is_set())
            refreshed.update(kwargs['block_cache'])
            return len(kwargs['block_ids'])

        double_buffer = SimpleNamespace(
            finalize_retained_blocks=lambda **kwargs: SimpleNamespace(ready_blocks=0, copied_blocks=0),
            refresh_blocks_from_block_cache=refresh,
        )
        adapter = SimpleNamespace(sync_cache_from_cpu_views=commit, cache=SimpleNamespace(
            prefetch=lambda ids: {bid: cached[bid] for bid in ids},
        ))
        result = apply_paper_writeback_payload(
            storage_adapter=adapter, args=SimpleNamespace(gaussian_block_size=4),
            payload_iteration=1, current_iteration=1, updated_block_ids=[3], omega_blocks=[3],
            total_n_gaussians=16, original_xyz=None, original_scaling=None, original_rotation=None,
            original_opacity=None, original_features_dc=None, original_features_rest=None,
            build_updated_blocks_dict_from_gpu_fn=lambda **kwargs: payload,
            sync_updated_blocks_from_gpu_views_to_cpu_fn=lambda **kwargs: None,
            materialize_updated_blocks_from_cpu_views_fn=lambda **kwargs: None,
            get_double_buffer_gpu_fn=lambda **kwargs: double_buffer,
        )
        self.assertEqual(result, (1, 1, 1, 1))
        self.assertNotEqual(refreshed[3].data_ptr(), staging.data_ptr())
        self.assertTrue(torch.equal(refreshed[3], torch.full((4, 59), 7.0)))

    def test_real_cache_commit_owns_independent_storage(self):
        from storage.tiered_cache_manager import TieredCacheManager
        cache = TieredCacheManager(_Storage(), block_size=4, verbose=False)
        try:
            staging = torch.arange(6 * 59, dtype=torch.float32).view(6, 59)
            expected = staging.clone()
            self.assertEqual(cache.upsert_dirty_block_batch({0: staging[:4], 1: staging[4:]}), 2)
            cached = cache.prefetch([0, 1])
            self.assertNotEqual(cached[0].untyped_storage().data_ptr(), staging.untyped_storage().data_ptr())
            self.assertNotEqual(cached[1].untyped_storage().data_ptr(), staging.untyped_storage().data_ptr())
            staging.fill_(0)
            self.assertTrue(torch.equal(cached[0], expected[:4]))
            self.assertTrue(torch.equal(cached[1], expected[4:]))
        finally:
            # This fixture tests ownership, not SSD flush; no storage writer is bound.
            cache.dirty_set.clear()
            cache.shutdown()
