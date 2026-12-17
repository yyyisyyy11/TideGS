"""CPU-only contract checks for plan-driven state prefetch, independent of RAM hints."""
import ast
from contextlib import nullcontext
from pathlib import Path
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from strategies.tide_engine.phase_clock import PhaseClock, phase as clock_phase


ROOT = Path(__file__).resolve().parents[1]


def load_nodes(path, names, namespace):
    namespace.setdefault("clock_phase", clock_phase)
    tree = ast.parse(path.read_text())
    nodes = [node for node in tree.body
             if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names]
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), namespace)
    return namespace


class StatePrefetchPlanHooksTest(unittest.TestCase):
    def test_extracted_sync_phase_uses_real_phase_clock(self):
        namespace = load_nodes(ROOT / "train_tidegs.py",
                               {"_run_synchronized_training_phase"}, {})
        context = SimpleNamespace(enabled=True, rank=0,
                                  all_gather_object=lambda status: [status])
        with PhaseClock() as clock:
            self.assertEqual(namespace["_run_synchronized_training_phase"](
                context, phase="fixture", operation=lambda: 42), 42)
        self.assertGreater(clock.finish()["wall_rank_sync_ms"], 0)

    def test_shutdown_waits_for_prefetch_before_storage_flush_and_close(self):
        tree = ast.parse((ROOT / "train_tidegs.py").read_text())
        training = next(node for node in tree.body if isinstance(node, ast.FunctionDef)
                        and node.name == "training")
        shutdown = next(node for node in training.body if isinstance(node, ast.If)
                        and isinstance(node.test, ast.Compare)
                        and isinstance(node.test.left, ast.Name)
                        and node.test.left.id == "storage_adapter"
                        and any(isinstance(call, ast.keyword) and call.arg == "phase"
                                and isinstance(call.value, ast.Constant)
                                and call.value.value == "storage shutdown"
                                for call in ast.walk(node)))
        # Execute the actual cleanup control flow with an in-flight reader.
        shutdown.body = [node for node in shutdown.body if not isinstance(node, ast.ImportFrom)]
        for maintenance_done in (False, True):
            with self.subTest(maintenance_done=maintenance_done):
                entered, release = threading.Event(), threading.Event()
                order = []
                def drain():
                    order.append("drain_started")
                    entered.set()
                    if not release.wait(timeout=2):
                        raise TimeoutError("test reader was not released")
                    order.append("drain_finished")
                def storage_operation(name):
                    self.assertIn("drain_finished", order)
                    order.append(name)
                namespace = load_nodes(ROOT / "train_tidegs.py",
                    {"_run_synchronized_training_phase", "_drain_state_prefetch_for_storage_shutdown"}, {})
                namespace.update(
                    distributed_context=SimpleNamespace(enabled=False, barrier=lambda: None),
                    gaussians=SimpleNamespace(_paper_gpu_resident_optimizer=SimpleNamespace(
                        drain_state_prefetch=drain, close=lambda: order.append("optimizer_close"))),
                    storage_adapter=SimpleNamespace(flush_resident_dirty=lambda: storage_operation("flush"),
                        shutdown=lambda **_: storage_operation("storage_close")),
                    metrics_enabled=False, final_storage_maintenance_complete=maintenance_done,
                    run_compaction_maintenance=lambda **_: order.append("compaction"),
                    opt_args=SimpleNamespace(iterations=6400),
                    args=SimpleNamespace(tide_storage_compaction_target_patch_files=8,
                                         tide_storage_compaction_rank_concurrency=2),
                    get_distributed_metrics_writer=lambda *_: SimpleNamespace(write_compaction=lambda _: None),
                    shutdown_double_buffer_gpu=lambda: None,
                )
                errors = []
                def cleanup():
                    try:
                        exec(compile(ast.Module(body=[shutdown], type_ignores=[]), "cleanup", "exec"), namespace)
                    except BaseException as error:
                        errors.append(error)
                worker = threading.Thread(target=cleanup)
                worker.start()
                self.assertTrue(entered.wait(timeout=2))
                self.assertNotIn("storage_close", order)
                self.assertNotIn("flush", order)
                release.set()
                worker.join(timeout=2)
                self.assertFalse(worker.is_alive())
                self.assertEqual(errors, [])
                self.assertLess(order.index("drain_finished"), order.index("storage_close"))
                self.assertLess(order.index("storage_close"), order.index("optimizer_close"))
        order.clear()
        namespace["gaussians"] = SimpleNamespace(_paper_gpu_resident_optimizer=SimpleNamespace(
            drain_state_prefetch=Mock(side_effect=ValueError("failed prefetch"))))
        with self.assertRaisesRegex(ValueError, "failed prefetch"):
            exec(compile(ast.Module(body=[shutdown], type_ignores=[]), "cleanup", "exec"), namespace)
        self.assertEqual(order, [])

    def test_request_before_first_optimizer_is_only_stashed_and_then_forwarded(self):
        ns = load_nodes(ROOT / "strategies/tide_engine/distributed_engine.py",
                        {"PlanStatePrefetchDispatcher"}, {"threading": threading})
        gaussians = SimpleNamespace()
        dispatcher = ns["PlanStatePrefetchDispatcher"](gaussians)
        dispatcher.request(target_iteration=65, predicted=[7, 4, 7],
                           current_plan_resident=[4, 2], current_iteration=1)
        dispatcher.reconcile(target_iteration=65, actual_resident=[4, 8],
                             current_plan_resident=[4, 2])
        optimizer = Mock()
        gaussians._paper_gpu_resident_optimizer = optimizer
        dispatcher.optimizer_ready(optimizer)
        optimizer.request_state_prefetch.assert_called_once_with(65, (4, 7), (2, 4), current_iteration=1)
        optimizer.reconcile_state_prefetch.assert_called_once_with(65, (4, 8), (2, 4))
        dispatcher.optimizer_ready(optimizer)
        self.assertEqual(optimizer.request_state_prefetch.call_count, 1)

    def test_async_receiver_enqueues_state_without_a_gaussian_block_reader(self):
        plan = SimpleNamespace(iteration=65, rank_resident_blocks=[[], [4, 5, 6]])
        context = SimpleNamespace(
            is_rank0=False, rank=1,
            broadcast_plan_object=Mock(return_value={"iteration": 65, "rank": 0, "ok": True, "plan": {}}),
            all_gather_plan_object=Mock(side_effect=lambda value: [value]),
        )
        ns = load_nodes(ROOT / "train_tidegs.py",
                        {"_AsyncDistributedPlanHandle", "_start_async_distributed_plan"},
                        dict(threading=threading, time=time, tide_range=lambda _: nullcontext(),
                             DistributedBatchPlan=SimpleNamespace(from_dict=lambda _: plan),
                             get_camera_batch_schedule=lambda **_: SimpleNamespace(batch_indices=[], epoch=0)))
        dispatcher = Mock()
        handle = ns["_start_async_distributed_plan"](
            context=context, planner=None, storage_adapter=None, block_reader=None,
            current_resident_blocks=[3, 4], training_schedule=[], iteration=65,
            batch_size=64, schedule_ordering="trajectory", current_iteration=1,
            state_prefetch=dispatcher)
        self.assertIs(handle.wait()["plan"], plan)
        dispatcher.request.assert_called_once_with(target_iteration=65, predicted={4, 5, 6},
                                                   current_plan_resident=[3, 4], current_iteration=1)

    def test_topc_keeps_preview_prefetch_and_uncapped_reconciles(self):
        from tests.test_optional_finalize_plan import OptionalFinalizePlanTest, _planner, _blocks
        helper = OptionalFinalizePlanTest()
        helper.setUp()
        try:
            planner = _planner()
            predicted, preview = helper._preview(planner, _blocks([0, 1]))
            dispatcher = Mock()
            actual, _ = helper.finalize(
                context=helper.context, planner=planner,
                storage_adapter=SimpleNamespace(get_bounds_generation=lambda: 1),
                training_schedule=[], iteration=65, batch_size=8, schedule_ordering="trajectory",
                predicted_plan=predicted, rank0_preview=preview,
                state_prefetch=dispatcher, current_plan_resident=[99])
            dispatcher.reconcile.assert_not_called()
            self.assertIs(actual.rank_resident_blocks, predicted.rank_resident_blocks)
            planner = _planner(capacity=-1, policy="passthrough_active_set")
            predicted, preview = helper._preview(planner, _blocks([0, 1]))
            actual, _ = helper.finalize(
                context=helper.context, planner=planner,
                storage_adapter=SimpleNamespace(get_bounds_generation=lambda: 2,
                    get_visible_blocks_batch=lambda _: (2, _blocks([0, 4]))),
                training_schedule=[], iteration=65, batch_size=8, schedule_ordering="trajectory",
                predicted_plan=predicted, rank0_preview=preview,
                state_prefetch=dispatcher, current_plan_resident=[99])
            dispatcher.reconcile.assert_called_once_with(
                target_iteration=65, actual_resident=actual.rank_resident_blocks[0],
                current_plan_resident=[99])
        finally:
            helper.tearDown()


if __name__ == "__main__":
    unittest.main()
