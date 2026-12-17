from contextlib import nullcontext
import pickle
import threading
import time
from types import SimpleNamespace
import unittest
from unittest import mock

from strategies.tide_engine.plan_process import PlanProcess, unpack_preview
from tests import test_optional_finalize_plan as fixture
from tests.test_micro_pipeline_mode import arguments_parser
from tests.test_state_prefetch_plan_hooks import load_nodes


def semantic(plan):
    return {key: val for key, val in plan.to_dict().items() if not key.endswith("_ms")}


class ProcessPlanning(unittest.TestCase):
    def test_independent_flags(self):
        parser, _ = arguments_parser()
        for enabled in [[], ["--tide_plan_process"], ["--tide_batched_camera_matrices"],
                        ["--tide_plan_process", "--tide_batched_camera_matrices"]]:
            args = parser.parse_args(enabled)
            self.assertEqual(args.tide_plan_process, "--tide_plan_process" in enabled)
            self.assertEqual(args.tide_batched_camera_matrices, "--tide_batched_camera_matrices" in enabled)

    def test_process_requires_async_planning(self):
        init = load_nodes(fixture.ROOT / "arguments/__init__.py", {"init_args"}, {})["init_args"]
        with self.assertRaisesRegex(ValueError, "requires --tide_async_plan"):
            init(SimpleNamespace(tide_plan_process=True, tide_async_plan=False))

    def test_async_publish_prefetch_and_worker_failure(self):
        schedule = SimpleNamespace(batch_indices=fixture.CAMERAS, epoch=1)
        start = load_nodes(
            fixture.ROOT / "train_tidegs.py",
            {"_AsyncDistributedPlanHandle", "_start_async_distributed_plan",
             "_normalize_camera_blocks"},
            dict(time=time, threading=threading, tide_range=lambda _: nullcontext(),
                 get_camera_batch_schedule=lambda **_: schedule),
        )["_start_async_distributed_plan"]
        planner = fixture._planner(assignment="gaussian_balanced")
        service = PlanProcess(planner)
        self.addCleanup(service.close)
        blocks = fixture._blocks([0, 1, 4, 6])
        expected, _ = planner.preview(iteration=65, epoch=1, camera_ids=fixture.CAMERAS,
                                      camera_blocks=blocks)
        storage = SimpleNamespace(get_visible_blocks_batch=mock.Mock(return_value=(1, blocks)))
        # Reproduce the CPU object broadcast by round-tripping the rank-zero payload.
        def publish(value):
            if value is not None:
                self.wire = pickle.dumps(value)
            return pickle.loads(self.wire)

        def launch(rank):
            context = SimpleNamespace(rank=rank, is_rank0=rank == 0, broadcast_plan_object=publish,
                                      all_gather_plan_object=lambda status: [status])
            prefetch, reader = mock.Mock(), mock.Mock()
            reader.hint_future.return_value = 1
            handle = start(context=context, planner=planner if not rank else None,
                           plan_process=service if not rank else None,
                           storage_adapter=storage if not rank else None, block_reader=reader,
                           current_resident_blocks=[0], training_schedule=[], iteration=65,
                           batch_size=8, schedule_ordering="trajectory", state_prefetch=prefetch)
            return handle, prefetch, reader

        for rank, resident in enumerate(expected.rank_resident_blocks):
            handle, prefetch, reader = launch(rank)
            result = handle.wait()
            self.assertEqual(result["rank0_preview"] is None, rank != 0)
            self.assertNotIn("private", pickle.loads(self.wire))
            self.assertNotIn("preview", pickle.loads(self.wire))
            self.assertEqual(result["plan"].rank_resident_blocks[rank], resident)
            prefetch.request.assert_called_once_with(target_iteration=65, predicted=set(resident),
                                                     current_plan_resident=[0], current_iteration=57)
            reader.hint_future.assert_called_once_with(sorted(set(resident) - {0}), target_iteration=65)
        storage.get_visible_blocks_batch.assert_called_once_with(fixture.CAMERAS, for_plan_process=True)
        service._process.kill()
        service._process.join(5)
        for rank in range(planner.world_size):
            handle, prefetch, reader = launch(rank)
            with self.assertRaisesRegex(RuntimeError, "predictive plan failed: .*pipe failed"):
                handle.wait()
            prefetch.request.assert_not_called()
            reader.hint_future.assert_not_called()

    def test_persistent_preview_restore_repair_and_commit(self):
        helper = fixture.OptionalFinalizePlanTest()
        helper.setUp()
        self.addCleanup(helper.tearDown)
        for policy in ("topc_balanced", "topc_strict"):
            p = fixture._planner(policy=policy)
            reference = fixture._planner(policy=policy)
            service = PlanProcess(p)
            self.addCleanup(service.close)
            pid = service._process.pid
            for i, (changed, requested) in enumerate(((False, False), (True, False),
                                                     (True, True), (False, True))):
                iteration = 65 + i * 8
                snapshot = p.snapshot_state()
                before = fixture._blocks([0, 1, 2])
                after = fixture._blocks([3, 4, 7]) if changed else before
                expected, preview = helper._preview(reference, before, iteration=iteration)
                saved, view, costs = service.preview(
                    p, iteration, 1, fixture.CAMERAS,
                    dict(bounds_generation=i, union_camera_blocks=before))
                self.assertEqual(pid, service._process.pid)
                self.assertEqual(snapshot, p.snapshot_state())
                self.assertEqual(view.rank_resident_blocks, expected.rank_resident_blocks)
                self.assertTrue(all(v >= 0 for v in costs.values()))
                private = dict(bounds_generation=1, union_camera_blocks=helper.normalize(before),
                               private=saved, cpu_ms=1, snapshot_ms=2, cull_metrics={})
                plan, state = unpack_preview(private, iteration, fixture.CAMERAS)
                self.assertEqual(semantic(plan), semantic(expected))
                self.assertIs(state.resident, view.global_resident_blocks)
                self.assertIs(plan.rank_resident_blocks, view.rank_resident_blocks)
                self.assertEqual(tuple(state.resident), preview["predicted_state"].resident)
                self.assertEqual(state.active, preview["predicted_state"].active)
                self.assertEqual(state.recency, preview["predicted_state"].recency)
                with self.assertRaises(RuntimeError):
                    unpack_preview(private, iteration+8, fixture.CAMERAS)
                resolved = helper._finalize(p, view, private, after, requested=requested)
                actual = helper._finalize(reference, expected, preview, after, requested=requested)
                self.assertEqual(semantic(resolved), semantic(actual))
                self.assertEqual(p.snapshot_state(), reference.snapshot_state())
                p.restore_state(pickle.loads(pickle.dumps(reference.snapshot_state())))
            service.close()
            self.assertFalse(service._process.is_alive())

    def test_crash_and_pending_guard(self):
        planner = fixture._planner()
        service = PlanProcess(planner)
        self.addCleanup(service.close)
        args = (planner, 65, 1, fixture.CAMERAS,
                dict(bounds_generation=1, union_camera_blocks=fixture._blocks([0, 2])))
        with service._busy, self.assertRaisesRegex(RuntimeError, "pending"):
            service.preview(*args)
        with mock.patch.object(service._pipe, "poll", return_value=False):
            with self.assertRaises(TimeoutError):
                service.preview(*args)
        service._process.join(5)
        self.assertFalse(service._process.is_alive())
        with self.assertRaisesRegex(RuntimeError, "pipe failed"):
            service.preview(*args)

    def test_worker_error_is_reported(self):
        p = fixture._planner()
        service = PlanProcess(p)
        self.addCleanup(service.close)
        with self.assertRaisesRegex(RuntimeError, "unique"):
            service.preview(p, 65, 1, [0]*8,
                            dict(bounds_generation=1, union_camera_blocks=fixture._blocks([0])))


if __name__ == "__main__":
    unittest.main()
