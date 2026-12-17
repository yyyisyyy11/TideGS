import unittest

import torch

from storage.block_reader import BlockLayout, _pack_block_batch
from strategies.tide_engine.gpu_working_set import GPUWorkingSet


def _components(global_ids):
    rows = global_ids.to(dtype=torch.float32).unsqueeze(1)
    return {
        "xyz": rows + torch.tensor([0.1, 0.2, 0.3], device=rows.device),
        "scaling": rows + torch.tensor([1.1, 1.2, 1.3], device=rows.device),
        "rotation": rows
        + torch.tensor([2.1, 2.2, 2.3, 2.4], device=rows.device),
        "opacity": rows + 3.1,
        "features_dc": rows
        + torch.tensor([4.1, 4.2, 4.3], device=rows.device),
        "features_rest": rows
        + torch.arange(45, device=rows.device) * 0.01
        + 5.0,
    }


def _cache_block(block_id, block_size, total_gaussians):
    start = block_id * block_size
    end = min(start + block_size, total_gaussians)
    values = _components(torch.arange(start, end))
    return torch.cat(
        [
            values["xyz"],
            values["scaling"],
            values["rotation"],
            values["opacity"],
            values["features_dc"],
            values["features_rest"],
        ],
        dim=1,
    )


# CPU logical tests exercise cache/lease contracts without CUDA profiling.
def setUpModule():
    if not torch.cuda.is_available():
        from unittest.mock import patch
        for target in ('torch.cuda.nvtx.range_push', 'torch.cuda.nvtx.range_pop'):
            mock = patch(target, return_value=None)
            mock.start()
            unittest.addModuleCleanup(mock.stop)


class _Reader:
    layout = BlockLayout.CACHE

    def __init__(self, total_gaussians, block_size):
        self.total_gaussians = total_gaussians
        self.block_size = block_size
        self.num_blocks = (total_gaussians + block_size - 1) // block_size
        self.blocks = {
            block_id: _cache_block(block_id, block_size, total_gaussians)
            for block_id in range(self.num_blocks)
        }
        self.calls = []

    def read_blocks(self, block_ids):
        self.calls.append(list(block_ids))
        return {block_id: self.blocks[block_id] for block_id in block_ids}

    def read_batch(self, block_ids, out=None):
        return _pack_block_batch(
            self.read_blocks(block_ids),
            block_ids,
            self.layout,
            out,
        )


@unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
class GPUWorkingSetRetentionTest(unittest.TestCase):
    def setUp(self):
        torch.cuda.set_device(0)

    def _manager(self, total_gaussians=16, block_size=4):
        manager = GPUWorkingSet(
            num_total_gaussians=total_gaussians,
            block_size=block_size,
            device="cuda",
            verbose=False,
        )
        self.addCleanup(manager.clear)
        return manager

    def _load(self, manager, reader, blocks, enable_retention):
        tensors, stats = manager.load_visible_blocks_with_retention(
            visible_block_ids=blocks,
            enable_retention=enable_retention,
            block_reader=reader,
            allow_gpu_hotspots=True,
        )
        torch.cuda.synchronize()
        return tensors, stats

    @staticmethod
    def _bind_as_parameters(manager, tensors):
        attributes = {
            "xyz": "gpu_xyz",
            "scaling": "gpu_scaling",
            "rotation": "gpu_rotation",
            "opacity": "gpu_opacity",
            "features_dc": "gpu_features_dc",
            "features_rest": "gpu_features_rest",
        }
        for name, attribute in attributes.items():
            setattr(
                manager,
                attribute,
                torch.nn.Parameter(tensors[name].requires_grad_(True)),
            )
        return manager._persistent_component_tensors()

    def test_empty_resident_set_supports_collective_sentinel(self):
        manager = self._manager()
        reader = _Reader(total_gaussians=16, block_size=4)

        tensors, empty_stats = self._load(
            manager,
            reader,
            [],
            enable_retention=False,
        )

        self.assertEqual(
            {name: tuple(tensor.shape) for name, tensor in tensors.items()},
            {
                "xyz": (0, 3),
                "scaling": (0, 3),
                "rotation": (0, 4),
                "opacity": (0, 1),
                "features_dc": (0, 3),
                "features_rest": (0, 45),
            },
        )
        self.assertEqual(empty_stats["total_count"], 0)
        self.assertEqual(empty_stats["hit_rate"], 0.0)
        self.assertEqual(manager.loaded_blocks, [])
        self.assertEqual(manager.block_to_gpu_slice, {})

        tensors, _ = self._load(manager, reader, [0], enable_retention=True)
        self._bind_as_parameters(manager, tensors)
        tensors, empty_stats = self._load(
            manager,
            reader,
            [],
            enable_retention=True,
        )

        self.assertEqual(empty_stats["total_count"], 0)
        self.assertEqual(empty_stats["num_gaussians"], 0)
        self.assertEqual(manager.loaded_blocks, [])
        self.assertEqual(manager.block_to_gpu_slice, {})
        self.assertTrue(bool((manager.local_to_global_idx == -1).all()))

    def test_retained_block_stays_in_place_and_only_delta_is_read(self):
        manager = self._manager()
        reader = _Reader(total_gaussians=16, block_size=4)
        tensors, first_stats = self._load(
            manager,
            reader,
            [0, 1],
            enable_retention=False,
        )
        tensors = self._bind_as_parameters(manager, tensors)
        pointers = {name: tensor.data_ptr() for name, tensor in tensors.items()}
        retained_slice = manager.block_to_gpu_slice[1]
        with torch.no_grad():
            manager.gpu_xyz[retained_slice].add_(10.0)
        retained_xyz = manager.gpu_xyz[retained_slice].clone()

        tensors, second_stats = self._load(
            manager,
            reader,
            [1, 2],
            enable_retention=True,
        )

        self.assertEqual(reader.calls, [[0, 1], [2]])
        self.assertEqual(manager.block_to_gpu_slice[1], retained_slice)
        self.assertEqual(manager.block_to_gpu_slice[2], slice(0, 4))
        self.assertEqual(
            {name: tensor.data_ptr() for name, tensor in tensors.items()},
            pointers,
        )
        torch.testing.assert_close(manager.gpu_xyz[retained_slice], retained_xyz)
        self.assertEqual(first_stats["gpu_slot_growth_blocks"], 2)
        self.assertEqual(second_stats["gpu_slot_growth_blocks"], 0)
        self.assertEqual(second_stats["hotspot_count"], 1)
        self.assertEqual(second_stats["cold_count"], 1)
        self.assertEqual(second_stats["h2d_bytes"], 4 * 59 * 4)
        self.assertEqual(
            manager.local_to_global_idx[manager.block_to_gpu_slice[2]].tolist(),
            [8, 9, 10, 11],
        )

        _, third_stats = self._load(
            manager,
            reader,
            [1, 2],
            enable_retention=True,
        )
        self.assertEqual(reader.calls, [[0, 1], [2]])
        self.assertEqual(third_stats["cold_count"], 0)
        self.assertEqual(third_stats["h2d_bytes"], 0)

    def test_growth_preserves_retained_values_and_partial_block(self):
        manager = self._manager(total_gaussians=10, block_size=4)
        reader = _Reader(total_gaussians=10, block_size=4)
        tensors, _ = self._load(
            manager,
            reader,
            [0],
            enable_retention=False,
        )
        tensors = self._bind_as_parameters(manager, tensors)
        old_pointer = tensors["xyz"].data_ptr()
        with torch.no_grad():
            manager.gpu_xyz[manager.block_to_gpu_slice[0]].add_(20.0)
        retained_xyz = manager.gpu_xyz[
            manager.block_to_gpu_slice[0]
        ].clone()

        tensors, stats = self._load(
            manager,
            reader,
            [0, 1, 2],
            enable_retention=True,
        )

        self.assertNotEqual(tensors["xyz"].data_ptr(), old_pointer)
        self.assertEqual(stats["gpu_slot_capacity_blocks"], 3)
        self.assertEqual(stats["gpu_slot_growth_blocks"], 2)
        torch.testing.assert_close(
            manager.gpu_xyz[manager.block_to_gpu_slice[0]],
            retained_xyz,
        )
        self.assertEqual(
            manager.block_to_gpu_slice[2].stop
            - manager.block_to_gpu_slice[2].start,
            2,
        )
        self.assertEqual(
            manager.local_to_global_idx[manager.block_to_gpu_slice[2]].tolist(),
            [8, 9],
        )

    def test_slot_overwrite_waits_for_evicted_block_d2h(self):
        manager = self._manager(total_gaussians=8, block_size=4)
        reader = _Reader(total_gaussians=8, block_size=4)
        tensors, _ = self._load(manager, reader, [0], enable_retention=False)
        self._bind_as_parameters(manager, tensors)
        expected = reader.blocks[0].clone()

        payload = manager.stage_updated_blocks([0])
        self.assertIsNotNone(payload)
        self._load(manager, reader, [1], enable_retention=True)
        written_back = payload.wait()[0]
        payload.release()

        torch.testing.assert_close(written_back, expected)
        torch.testing.assert_close(
            manager.gpu_xyz[manager.block_to_gpu_slice[1]],
            _components(torch.arange(4, 8, device="cuda"))["xyz"],
        )


if __name__ == "__main__":
    unittest.main()


class _LeaseEvent:
    def __init__(self, *args, **kwargs):
        self.done = False
        self.waits = 0
        self.duration = 1.25

    def record(self, stream=None):
        self.done = False

    def query(self):
        return self.done

    def synchronize(self):
        self.waits += 1
        self.done = True

    def elapsed_time(self, other):
        return self.duration


class LoadLeasePoolTest(unittest.TestCase):
    def _pool(self, budget=4096):
        from unittest.mock import patch
        from strategies.tide_engine.gpu_working_set import _PersistentLoadLeasePool
        original_empty = torch.empty

        def cpu_empty(*args, **kwargs):
            if kwargs.get('pin_memory'):
                raise RuntimeError('CPU test has no pinned allocator')
            return original_empty(*args, **kwargs)

        allocator = patch('torch.empty', side_effect=cpu_empty)
        allocator.start()
        self.addCleanup(allocator.stop)
        events = patch('torch.cuda.Event', _LeaseEvent)
        events.start()
        self.addCleanup(events.stop)
        return _PersistentLoadLeasePool(torch.device('cpu'), max_host_bytes=budget)

    def test_backpressure_freezes_old_timing_before_event_reuse(self):
        pool = self._pool()
        first = pool.borrow(4, 8)
        old_timing = pool.submit(first)
        second = pool.borrow(4, 8)
        pool.submit(second)
        reused = pool.borrow(4, 8)
        self.assertIs(reused, first)
        self.assertGreater(first.end_event.waits, 0)
        first.start_event.duration = 99.0
        self.assertEqual(old_timing.elapsed_time(old_timing), 1.25)
        self.assertEqual(len(pool.slots), 2)
        self.assertLessEqual(sum(slot.host_bytes for slot in pool.slots), pool.max_host_bytes)

    def test_completed_slot_reuses_storage_without_waiting_for_other_slot(self):
        pool = self._pool()
        first = pool.borrow(4, 8)
        pool.submit(first)
        second = pool.borrow(4, 8)
        pool.submit(second)
        second.end_event.done = True
        pointer = second.packed_cpu.data_ptr()
        self.assertIs(pool.borrow(2, 4), second)
        self.assertEqual(second.packed_cpu.data_ptr(), pointer)
        self.assertEqual(first.end_event.waits, 0)

    def test_pin_failure_falls_back_and_high_water_stays_bounded(self):
        from unittest.mock import patch
        pool = self._pool(budget=2048)
        original_empty = torch.empty
        attempts = []

        def empty(*args, **kwargs):
            if kwargs.get('pin_memory'):
                attempts.append(True)
                raise RuntimeError('pin allocation failure')
            return original_empty(*args, **kwargs)

        with patch('torch.empty', side_effect=empty):
            slot = pool.borrow(4, 2)
            pointer = slot.packed_cpu.data_ptr()
            self.assertFalse(slot.is_pinned)
            self.assertIs(pool.borrow(3, 2), slot)
            self.assertEqual(slot.packed_cpu.data_ptr(), pointer)
            self.assertEqual(len(attempts), 2)
            # Growing auxiliary storage retires the incompatible high water.
            pool.borrow(0, 128)
            self.assertLessEqual(sum(s.host_bytes for s in pool.slots), pool.max_host_bytes)
            with self.assertRaises(ValueError):
                pool.borrow(5, 0)

    def test_writeback_timing_is_cached_after_release(self):
        from strategies.tide_engine.gpu_working_set import PendingBlockWriteback
        import threading
        available = threading.Event()
        start, end = _LeaseEvent(), _LeaseEvent()
        payload = PendingBlockWriteback([(0, 1)], torch.zeros(1, 59), start, end,
                                        release_event=available, generation=7)
        payload.wait_gpu()
        payload.release()
        start.duration = 100
        self.assertEqual(payload.gpu_elapsed_ms(), 1.25)
        self.assertEqual(payload.generation, 7)
        self.assertTrue(available.is_set())
        self.assertIsNone(payload.ready_event)


class TrustedBatchReaderTest(unittest.TestCase):
    def test_checked_parity_with_tail_and_cache_read_fence(self):
        from storage.block_reader import UnifiedParamsBlockReader, TieredCacheBlockReader
        from types import SimpleNamespace
        source = torch.arange(10 * 59, dtype=torch.float32).reshape(10, 59)
        calls = []

        def prefetch(ids):
            calls.append(('prefetch', list(ids)))
            return {bid: source[bid * 4:min(bid * 4 + 4, 10)] for bid in ids}

        readers = [UnifiedParamsBlockReader(source, 4), TieredCacheBlockReader(
            SimpleNamespace(prefetch=prefetch), 10, 4,
            before_read=lambda ids: calls.append(('fence', list(ids))),
        )]
        for reader in readers:
            with self.subTest(layout=reader.layout):
                checked = reader.read_batch([2, 0, 1]).tensor
                out = torch.full((12, 59), -1.0)
                calls.clear()
                layout = reader.read_batch_trusted([2, 0, 1], out=out,
                                                  expected_rows=[2, 4, 4], total_rows=10)
                self.assertEqual(layout, reader.layout)
                self.assertTrue(torch.equal(out[:10].view(torch.uint8), checked.view(torch.uint8)))
                self.assertTrue(bool((out[10:] == -1).all()))
                if reader.layout == BlockLayout.CACHE:
                    self.assertEqual(calls, [('fence', [2, 0, 1]), ('prefetch', [2, 0, 1])])
                with self.assertRaises(ValueError):
                    reader.read_batch_trusted([2], out=out, expected_rows=[4], total_rows=4)


@unittest.skipUnless(torch.cuda.is_available(), 'CUDA is required')
class PersistentDataPlaneTest(unittest.TestCase):
    setUp = GPUWorkingSetRetentionTest.setUp
    _manager = GPUWorkingSetRetentionTest._manager
    _load = GPUWorkingSetRetentionTest._load

    def test_layout_versions_shrink_empty_tail_and_idle_slots(self):
        from unittest.mock import patch
        manager = self._manager(total_gaussians=14)
        reader = _Reader(14, 4)
        self.assertEqual(manager.layout_version, 0)
        self._load(manager, reader, [0, 1, 2], True)
        version = manager.layout_version
        manager.prepare_for_retention()
        self.assertEqual(manager.layout_version, version)
        self._load(manager, reader, [0, 1, 2], True)
        self.assertEqual(manager.layout_version, version)
        self._load(manager, reader, [0], True)
        self.assertEqual(manager.layout_version, version + 1)
        self.assertTrue(bool((manager.local_to_global_idx[4:] == -1).all()))
        # An idle slot sentinel proves an unrelated load never rewrites it.
        manager.local_to_global_idx[8:12] = -77
        uploads = []
        original = manager._upload_long_vector

        def upload(slot, name, values, **kwargs):
            if name == 'changed_slots':
                uploads.extend(values)
            return original(slot, name, values, **kwargs)

        with patch.object(manager, '_upload_long_vector', side_effect=upload):
            self._load(manager, reader, [3], True)
        self.assertEqual(uploads, [0])
        self.assertEqual(manager.local_to_global_idx[:4].tolist(), [12, 13, -1, -1])
        self.assertEqual(manager.local_to_global_idx[8:12].tolist(), [-77] * 4)
        manager.local_to_global_idx[8:12] = -1
        self._load(manager, reader, [], True)
        self.assertTrue(bool((manager.local_to_global_idx == -1).all()))
        version = manager.layout_version
        manager.refresh_topology(15)
        self.assertEqual(manager.layout_version, version + 1)
        manager.clear()
        self.assertEqual(manager.layout_version, version + 2)

    def test_async_load_reuse_preserves_data_and_late_timing(self):
        manager = self._manager()
        reader = _Reader(16, 4)
        stats, snapshots = [], []
        for bid in [0, 1, 2, 3, 0, 2]:
            _, current = manager.load_visible_blocks_with_retention(
                [bid], block_reader=reader, allow_gpu_hotspots=True,
            )
            torch.cuda.current_stream().wait_event(current['ready_event'])
            snapshots.append((bid, manager.gpu_xyz[:4].clone()))
            stats.append(current)
        stats[-1]['ready_event'].synchronize()
        for bid, snapshot in snapshots:
            torch.testing.assert_close(snapshot.cpu(), reader.blocks[bid][:, :3])
        before = [item['h2d_events'][0].elapsed_time(item['h2d_events'][1]) for item in stats]
        self._load(manager, reader, [1], True)
        after = [item['h2d_events'][0].elapsed_time(item['h2d_events'][1]) for item in stats]
        self.assertEqual(before, after)
        # Completed DMA may legitimately reuse one slot before the next borrow.
        self.assertGreaterEqual(len(manager._load_lease_pool.slots), 1)
        self.assertLessEqual(len(manager._load_lease_pool.slots), manager._load_lease_pool.max_slots)

    def test_reserve_both_writeback_slots_reuse_then_grow_without_touching_other_lease(self):
        manager = self._manager()
        settings = dict(global_cap=16, world_size=4, owned_blocks=4)
        self.assertEqual(manager.reserve_writeback_staging(**settings), 2)
        self.assertEqual(manager._writeback_staging_capacities, [8, 8])
        self.assertEqual(manager._next_writeback_slot, 0)
        self.assertTrue(all(e.is_set() for e in manager._writeback_slot_available))
        hosts = list(manager._writeback_staging_slots)
        devices = list(manager._writeback_gpu_staging_slots)
        indices = [r.aux_cpu for r in manager._writeback_resources]
        self._load(manager, _Reader(16, 4), [0, 1, 2], True)
        first = manager.stage_updated_blocks([0, 1])
        self.addCleanup(first.release)
        second = manager.stage_updated_blocks([1])
        self.addCleanup(second.release)
        for i in range(2):
            self.assertIs(manager._writeback_staging_slots[i], hosts[i])
            self.assertIs(manager._writeback_gpu_staging_slots[i], devices[i])
            self.assertIs(manager._writeback_resources[i].aux_cpu, indices[i])
            self.assertEqual(manager._writeback_resources[i].aux_gpu.shape, (3, 2))
        with self.assertRaisesRegex(RuntimeError, "leased"):
            manager.reserve_writeback_staging(**settings)
        first.release()
        larger = manager.stage_updated_blocks([0, 1, 2])
        self.addCleanup(larger.release)
        self.assertEqual(manager._writeback_staging_capacities, [12, 8])
        self.assertIs(manager._writeback_staging_slots[1], hosts[1])
        self.assertTrue(torch.equal(larger.wait()[1], second.wait()[1]))

    def test_writeback_reserve_uncapped_or_limited_to_ownership(self):
        manager = self._manager()
        self.assertEqual(manager.reserve_writeback_staging(global_cap=-1, world_size=4, owned_blocks=3), 0)
        self.assertEqual(manager._writeback_staging_slots, [None, None])
        self.assertEqual(manager.reserve_writeback_staging(global_cap=16, world_size=4, owned_blocks=1), 1)
        self.assertEqual(manager._writeback_staging_capacities, [4, 4])

    def test_failed_growth_releases_slot_and_preserves_old_buffers(self):
        from unittest.mock import patch
        manager = self._manager()
        manager.reserve_writeback_staging(global_cap=16, world_size=4, owned_blocks=4)
        old = manager._writeback_staging_slots[0]
        with patch("strategies.tide_engine.gpu_working_set._host_empty",
                   side_effect=RuntimeError("mock allocation failure")):
            with self.assertRaisesRegex(RuntimeError, "mock allocation"):
                manager._acquire_writeback_staging(12)
        self.assertTrue(manager._writeback_slot_available[0].is_set())
        self.assertIs(manager._writeback_staging_slots[0], old)
        self.assertEqual(manager._writeback_staging_capacities, [8, 8])

    def test_two_writeback_leases_block_third_until_release(self):
        import threading
        manager = self._manager()
        self._load(manager, _Reader(16, 4), [0], True)
        first = manager.stage_updated_blocks([0])
        second = manager.stage_updated_blocks([0])
        self.addCleanup(first.release)
        self.addCleanup(second.release)
        entered, finished = threading.Event(), threading.Event()
        results, errors = [], []

        def third_batch():
            try:
                entered.set()
                results.append(manager.stage_updated_blocks([0]))
            except Exception as error:
                errors.append(error)
            finally:
                finished.set()

        thread = threading.Thread(target=third_batch)
        thread.start()
        self.assertTrue(entered.wait(1))
        self.assertFalse(finished.wait(0.05))
        elapsed = first.gpu_elapsed_ms()
        first.release()
        thread.join(2)
        self.assertFalse(thread.is_alive())
        self.assertFalse(errors)
        third = results[0]
        self.addCleanup(third.release)
        self.assertEqual(third.generation, first.generation + 1)
        self.assertEqual(first.gpu_elapsed_ms(), elapsed)
        self.assertTrue(torch.equal(second.wait()[0], third.wait()[0]))


class PersistentDataPlaneCPUTest(PersistentDataPlaneTest):
    """Run mapping/chunk/writeback logic with synchronous CPU stream doubles."""
    __unittest_skip__ = False
    def setUp(self):
        from contextlib import nullcontext
        from unittest.mock import patch
        from types import SimpleNamespace
        from strategies.tide_engine import gpu_working_set as module
        stream = SimpleNamespace(wait_stream=lambda other: None)
        original_empty = torch.empty

        def empty(*args, **kwargs):
            if kwargs.get('pin_memory'):
                raise RuntimeError('CPU test has no pinned allocator')
            return original_empty(*args, **kwargs)

        for target, replacement in (
            ('torch.cuda.Stream', lambda **kwargs: stream),
            ('torch.cuda.current_stream', lambda *args: stream),
            ('torch.cuda.stream', lambda stream: nullcontext()),
            ('torch.cuda.Event', _LeaseEvent),
            ('torch.empty', empty),
        ):
            mock = patch(target, replacement)
            mock.start()
            self.addCleanup(mock.stop)
        mock = patch.object(module, 'triton', None)
        mock.start()
        self.addCleanup(mock.stop)

    def _manager(self, total_gaussians=16, block_size=4):
        manager = GPUWorkingSet(total_gaussians, block_size, device='cpu')
        self.addCleanup(lambda: manager.clear(release_cuda_cache=False))
        return manager

    def _load(self, manager, reader, blocks, enable_retention):
        return manager.load_visible_blocks_with_retention(
            blocks, block_reader=reader, allow_gpu_hotspots=True,
            enable_retention=enable_retention,
        )

    def test_async_load_reuse_preserves_data_and_late_timing(self):
        # The real two-stream DMA test remains CUDA-only in the parent class.
        self.skipTest('CPU stream doubles cannot validate asynchronous DMA')

    def test_chunked_trusted_load_respects_host_budget(self):
        from storage.block_reader import UnifiedParamsBlockReader
        from strategies.tide_engine.gpu_working_set import _PersistentLoadLeasePool
        manager = self._manager(total_gaussians=14)
        manager._load_lease_pool = _PersistentLoadLeasePool(torch.device('cpu'), max_host_bytes=2048)
        source = torch.arange(14 * 59, dtype=torch.float32).reshape(14, 59)
        reader = UnifiedParamsBlockReader(source, 4)
        _, stats = self._load(manager, reader, [0, 1, 2, 3], True)
        self.assertEqual(manager.layout_version, 1)
        self.assertEqual(stats['h2d_bytes'], 14 * 236)
        torch.testing.assert_close(manager.gpu_xyz[:14], source[:, :3])
        self.assertEqual(manager.local_to_global_idx.tolist(), list(range(14)) + [-1, -1])
        self.assertLessEqual(sum(slot.host_bytes for slot in manager._load_lease_pool.slots), 2048)
        self.assertEqual(len(manager._load_lease_pool.slots), 2)
        before = stats['h2d_events'][0].elapsed_time(stats['h2d_events'][1])
        self._load(manager, reader, [1], True)
        self.assertEqual(before, stats['h2d_events'][0].elapsed_time(stats['h2d_events'][1]))
        # Topology clear and materialization publish one outer layout change.
        reader = UnifiedParamsBlockReader(source[:10], 4)
        version = manager.layout_version
        self._load(manager, reader, [2], True)
        self.assertEqual(manager.layout_version, version + 1)


    def test_empty_compact_load_invalidates_previous_block_lookup(self):
        manager = self._manager()
        reader = _Reader(16, 4)
        manager.load_visible_blocks_with_retention([1], block_reader=reader)
        self.assertEqual(manager.global_to_local(torch.tensor([4])).tolist(), [0])
        version = manager.layout_version
        manager.load_visible_blocks_with_retention([], block_reader=reader)
        self.assertEqual(manager.layout_version, version + 1)
        self.assertEqual(manager.global_to_local(torch.tensor([4])).tolist(), [-1])

    def test_prefetched_activation_publishes_layout_version(self):
        from types import SimpleNamespace
        from strategies.tide_engine.runtime import activate_paper_prefetched_buffer
        manager = self._manager()
        self._load(manager, _Reader(16, 4), [1], True)
        version = manager.layout_version
        active = SimpleNamespace(
            **manager._persistent_component_tensors(),
            local_to_global_idx=manager.local_to_global_idx,
            loaded_blocks=manager.loaded_blocks,
            filters_local=[], block_to_local_slice=manager.block_to_gpu_slice.copy(),
            resident_blocks=[1], streamed_blocks=[], evicted_blocks=[],
        )
        activate_paper_prefetched_buffer(
            SimpleNamespace(gpu_working_set_manager=manager),
            SimpleNamespace(active_buffer=active),
            lambda *args, **kwargs: manager.local_to_global_idx,
        )
        self.assertEqual(manager.layout_version, version + 1)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
class PersistentLoadLeaseConcurrencyTest(unittest.TestCase):
    def test_two_pending_h2d_leases_backpressure_and_generation_timing(self):
        from unittest.mock import patch
        from strategies.tide_engine.gpu_working_set import _PersistentLoadLeasePool

        torch.cuda.set_device(0)
        device = torch.device("cuda", 0)
        shape = (4, 59)
        # Allocate destinations and warm the pinned allocator before holding DMA.
        outputs = [torch.empty(shape, dtype=torch.float32, device=device) for _ in range(3)]
        warm_pinned = [torch.empty(shape, dtype=torch.float32, pin_memory=True) for _ in range(3)]
        self.assertTrue(all(value.is_pinned() for value in warm_pinned))
        del warm_pinned
        stream = torch.cuda.Stream(device=device)
        setup_ready = torch.cuda.Event()
        setup_ready.record(torch.cuda.current_stream(device))
        stream.wait_event(setup_ready)
        pool = _PersistentLoadLeasePool(device, max_slots=2, max_host_bytes=4096)
        # Retain all DMA sources and destinations through failure cleanup as well.
        references = [pool, outputs]

        def drain_owned_stream():
            stream.synchronize()
            references.clear()

        self.addCleanup(drain_owned_stream)
        first = pool.borrow(4, 0)
        self.assertTrue(first.is_pinned)
        first.packed_cpu.fill_(11.)
        with torch.cuda.stream(stream):
            first.start_event.record(stream)
            # Bounded device work creates an actual pending-event precondition.
            # No wall-time duration is used as evidence of pool backpressure.
            torch.cuda._sleep(500_000_000)
            outputs[0].copy_(first.packed_cpu, non_blocking=True)
            first.end_event.record(stream)
        first_timing = pool.submit(first)
        self.assertFalse(first.end_event.query(), "GPU delay ended before second borrow; overlap precondition missing")
        second = pool.borrow(4, 0)
        self.assertIsNot(second, first)
        self.assertEqual(len(pool.slots), 2)
        self.assertTrue(second.is_pinned)
        second.packed_cpu.fill_(22.)
        with torch.cuda.stream(stream):
            second.start_event.record(stream)
            outputs[1].copy_(second.packed_cpu, non_blocking=True)
            second.end_event.record(stream)
        second_timing = pool.submit(second)
        self.assertFalse(first.end_event.query(), "GPU delay ended before third borrow; overlap precondition missing")
        self.assertFalse(second.end_event.query(), "Second DMA must still be queued behind the first")

        first_query, second_query = first.end_event.query, second.end_event.query
        first_synchronize = first.end_event.synchronize
        observations = []

        def query_first():
            ready = first_query()
            observations.append(("first_query", ready))
            return ready

        def query_second():
            ready = second_query()
            observations.append(("second_query", ready))
            return ready

        def synchronize_first():
            observations.append(("first_synchronize", first_query()))
            return first_synchronize()

        # Observe the real CUDA readiness/wait calls, without replacing their behavior.
        with patch.object(first.end_event, "query", side_effect=query_first), \
                patch.object(second.end_event, "query", side_effect=query_second), \
                patch.object(first.end_event, "synchronize", side_effect=synchronize_first):
            third = pool.borrow(4, 0)
        self.assertIn(("first_query", False), observations, "First DMA was not pending at the actual pool check")
        self.assertIn(("second_query", False), observations, "Second DMA was not pending at the actual pool check")
        self.assertIn(("first_synchronize", False), observations, "Third borrow did not wait for pending oldest DMA")
        self.assertIs(third, first)
        self.assertTrue(first.end_event.query())
        self.assertIsNotNone(first_timing._elapsed_ms)
        before = [timing.elapsed_time(timing) for timing in (first_timing, second_timing)]
        # Overwriting the returned pinned source is safe only after its first DMA.
        third.packed_cpu.fill_(33.)
        with torch.cuda.stream(stream):
            third.start_event.record(stream)
            outputs[2].copy_(third.packed_cpu, non_blocking=True)
            third.end_event.record(stream)
        third_timing = pool.submit(third)
        self.assertIsNot(third_timing, first_timing)
        third.end_event.synchronize()
        for observed, value in zip(outputs, (11., 22., 33.)):
            torch.testing.assert_close(observed.cpu(), torch.full(shape, value), rtol=0, atol=0)
        after = [timing.elapsed_time(timing) for timing in (first_timing, second_timing)]
        self.assertEqual(before, after)
        self.assertEqual(len(pool.slots), 2)
        self.assertLessEqual(sum(slot.host_bytes for slot in pool.slots), pool.max_host_bytes)
