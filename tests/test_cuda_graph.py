"""CPU contract tests for the CUDA graph boundary. GPU checks live in tools/run_distributed_pair_smoke.py."""

from argparse import ArgumentParser
from contextlib import nullcontext
from dataclasses import replace
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

try:
    import torch
except ModuleNotFoundError:
    torch = None

with patch.dict(sys.modules, {} if torch is not None else {"torch": SimpleNamespace()}):
    from strategies.tide_engine import cuda_graph as graph
    from strategies.tide_engine import gsplat_backend as backend


def layout():
    return graph._Layout(
        active_rows=32, cameras=2, height=16, width=32, tile_size=16,
        device="cuda:0", stream=4, dtype="float32", target_dtype="uint8",
        sh_degree=2, background=True, schedule="off", pair_limit=80,
    )


class GraphCacheTest(unittest.TestCase):
    def setUp(self):
        self.cache = graph.FixedShapeCudaGraphCache(enabled=True)
        self.launch = Mock()
        self.current = Mock()
        self.worker = Mock(device="cuda:0")
        cuda = SimpleNamespace(
            current_stream=Mock(return_value=self.current),
            Stream=Mock(return_value=self.worker),
            stream=lambda worker: nullcontext(),
            CUDAGraph=Mock(return_value=self.launch),
        )
        entry = Mock()
        entry.graph = None
        entry.compute.return_value = (Mock(), Mock(), Mock(), (Mock(),))
        self.entry = entry
        for decorator in (patch.object(graph, "torch", SimpleNamespace(cuda=cuda)),
                          patch.object(graph, "_Entry", return_value=entry)):
            decorator.start()
            self.addCleanup(decorator.stop)

    def run_step(self, shape=None, rows=12, intersections=15):
        ids = SimpleNamespace(numel=lambda: intersections)
        return self.cache._execute(shape or layout(), (range(rows),), None, ids,
                                   None, None, None, None)

    def test_capture_also_launches_and_every_replay_restages(self):
        self.run_step()
        self.launch.replay.assert_not_called()
        self.worker.wait_stream.assert_called_once_with(self.current)
        self.current.wait_stream.assert_called_once_with(self.worker)
        result = self.run_step(rows=9)
        self.launch.capture_begin.assert_called_once_with(capture_error_mode="thread_local")
        self.launch.capture_end.assert_called_once()
        self.launch.replay.assert_called_once()
        # Only the post-C1 packed buffers are graph inputs.
        self.assertIs(self.run_step(replace(layout(), active_rows=48), rows=13), result)
        self.assertEqual(self.entry.stage.call_count, 3)
        self.assertEqual(self.entry.compute.call_count, 2)
        self.assertEqual(self.launch.replay.call_count, 2)
        self.assertEqual((self.cache.capture_count, self.cache.replay_count, self.cache.eager_count),
                         (1, 1, 1))

    def test_growth_keeps_both_high_water_marks_and_limits(self):
        self.run_step(rows=15, intersections=32)
        self.run_step(rows=33, intersections=4)
        self.run_step(rows=5, intersections=33)
        key, = self.cache._entries
        self.assertEqual((key.pair_capacity, key.intersection_capacity), (64, 64))
        self.assertEqual(self.cache.capacity_misses, 2)
        self.assertEqual(self.cache.warmup_count, 3)
        self.assertEqual(graph._capacity(79, 80), 80)
        self.assertEqual(graph._capacity(graph.INT32_PAIR_LIMIT, graph.INT32_PAIR_LIMIT),
                         graph.INT32_PAIR_LIMIT)

    def test_invalid_sizes_do_not_allocate_or_replay(self):
        for rows, count in [(0, 1), (1, 0), (81, 4), (1, 2**31)]:
            self.assertIsNone(self.run_step(rows=rows, intersections=count))
        self.assertEqual(self.cache.eager_count, 4)
        self.assertFalse(self.cache._entries)
        self.entry.stage.assert_not_called()
        self.launch.replay.assert_not_called()

    def test_layout_changes_are_not_hits_and_cache_is_bounded(self):
        self.run_step()
        for name, value in [("cameras", 1), ("height", 32), ("width", 16),
                            ("stream", 9), ("sh_degree", 3), ("background", False),
                            ("target_dtype", "float32"), ("schedule", "heavy_first")]:
            self.run_step(replace(layout(), **{name: value}))
            self.assertEqual(len(self.cache._entries), 2)
        self.launch.replay.assert_not_called()
        self.cache.clear()
        self.assertFalse(self.cache._entries)

    def test_invalidated_capture_falls_back_once_with_original_error(self):
        self.run_step()
        self.entry.compute.side_effect = RuntimeError("synchronizing operator")
        self.launch.capture_end.side_effect = RuntimeError("capture invalidated")
        with self.assertWarnsRegex(UserWarning, "synchronizing operator"):
            self.assertIsNone(self.run_step())
        self.assertIsNone(self.run_step(replace(layout(), active_rows=9)))
        self.launch.capture_end.assert_called_once()
        self.launch.replay.assert_not_called()
        self.assertEqual(self.cache.capture_failures, 1)
        self.assertFalse(self.cache._entries)

    def test_warmup_failure_rejoins_the_worker_stream(self):
        self.entry.compute.side_effect = RuntimeError("warmup")
        with self.assertWarnsRegex(UserWarning, "warmup"):
            self.assertIsNone(self.run_step())
        self.current.wait_stream.assert_called_once_with(self.worker)

    def test_failed_launch_never_executes_a_second_backward(self):
        self.run_step()
        self.run_step()
        self.launch.replay.side_effect = RuntimeError("launch failed")
        with self.assertRaisesRegex(RuntimeError, "launch failed"):
            self.run_step()
        self.assertEqual(self.cache.eager_count, 1)
        self.assertEqual(self.cache.replay_count, 0)


class GraphCapabilityTest(unittest.TestCase):
    def test_cli_defaults_to_heavy_first_with_graph_opt_in(self):
        # Exercise the actual parser defaults without importing GPU utilities.
        with patch.dict(sys.modules, {"utils.general_utils": SimpleNamespace()}):
            from arguments import AuxiliaryParams

        parser = ArgumentParser()
        AuxiliaryParams(parser)
        args = parser.parse_args([])
        self.assertEqual(args.tide_cuda_graph, "off")
        self.assertEqual(args.tide_tile_schedule, "heavy_first")
        self.assertEqual(args.tide_pair_overflow_policy, "eager_split")
        self.assertEqual(args.tide_pair_capacity, 0)
        enabled = parser.parse_args(["--tide_cuda_graph", "render_loss_backward"])
        self.assertEqual(enabled.tide_cuda_graph, "render_loss_backward")
        self.assertEqual(enabled.tide_tile_schedule, "heavy_first")
        legacy = parser.parse_args(["--tide_tile_schedule", "off"])
        self.assertEqual(legacy.tide_tile_schedule, "off")
        self.assertEqual(legacy.tide_cuda_graph, "off")

    def test_requires_native_backward_and_both_micro_pipeline_hooks(self):
        native = SimpleNamespace(rasterize_to_pixels_3dgs_fwd=Mock())
        handle = SimpleNamespace(wait_and_render=lambda *, tide_pixel_fn: None,
                                 intermediate_backward=lambda *, pixel_gradients: None)
        available = backend.supports_fixed_shape_cuda_graph
        self.addCleanup(available.cache_clear)
        with patch.object(backend, "require_gsplat_cuda_backend", return_value=native), patch.dict(
            sys.modules, {"gsplat.distributed_pipeline": SimpleNamespace(DistributedRasterizationHandle=handle)}
        ):
            available.cache_clear()
            self.assertFalse(available("micro"))
            native.rasterize_to_pixels_3dgs_bwd = Mock()
            available.cache_clear()
            self.assertTrue(available("micro"))
            handle.intermediate_backward = lambda loss: None
            available.cache_clear()
            self.assertFalse(available("micro"))


@unittest.skipUnless(torch is not None and hasattr(torch, "tensor"), "requires CPU PyTorch")
class StaticStagingTest(unittest.TestCase):
    def test_shifted_intervals_preserve_order_empty_tiles_and_last_id(self):
        source = Path(__file__).parents[1] / "submodules/gsplat/gsplat/tile_schedule.py"
        spec = importlib.util.spec_from_file_location("tile_schedule_under_test", source)
        tiles = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(tiles)
        key = graph._Key(layout(), pair_capacity=8, intersection_capacity=16)
        targets = (torch.zeros(3, 16, 32, dtype=torch.uint8),
                   torch.ones(3, 16, 32, dtype=torch.uint8))
        background = torch.randn(2, 3)
        attrs = tuple(torch.randn(4, width) for width in (2, 3, 3)) + (torch.randn(4),)
        offsets = torch.tensor([[[0, 2]], [[2, 3]]], dtype=torch.int32)
        ids = torch.tensor([2, 1, 0, 1, 3, 2], dtype=torch.int32)
        entry = graph._Entry(key, attrs, offsets, ids, targets, background)
        entry.ids.fill_(-1)
        pointers = [v.data_ptr() for v in (*entry.values, entry.ids, entry.targets)]
        for n in (6, 3):
            entry.stage(attrs, offsets, ids[:n], targets, background)
            ends = entry.offsets.flatten().tolist() + [entry.ids.numel()]
            intervals = [entry.ids[a:b].tolist() for a, b in zip(ends, ends[1:])]
            self.assertEqual(intervals, [[2, 1], [], [0], ids[3:n].tolist()])
            before = tiles.tile_pair_schedule(offsets, n)
            after = tiles.tile_pair_schedule(entry.offsets, entry.ids.numel())
            for a, b in zip(before, after):
                torch.testing.assert_close(a, b)
            torch.testing.assert_close(entry.targets, torch.stack(targets))
            torch.testing.assert_close(entry.background, background)
            for static, dynamic in zip(entry.values, attrs):
                torch.testing.assert_close(static[:4], dynamic)
            targets = targets[::-1]
            background.add_(1.0)
        self.assertEqual(pointers, [v.data_ptr() for v in (*entry.values, entry.ids, entry.targets)])


if __name__ == "__main__":
    unittest.main()
