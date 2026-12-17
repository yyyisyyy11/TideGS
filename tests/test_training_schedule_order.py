"""Exercise the real scheduling and finalize phases without a CUDA training run."""
import ast
import json
import time
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from storage.schedule_utils import CameraBatchScheduler


def _training_phases():
    path = Path(__file__).resolve().parents[1] / "train_tidegs.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    loop = next(node for node in ast.walk(tree) if isinstance(node, ast.With)
                and ast.unparse(node.items[0].context_expr) == "tide_range('tide.batch.step')")
    marks = {node.value.args[0].value: i for i, node in enumerate(loop.body)
             if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call)
             and ast.unparse(node.value.func) == "clock.mark"}

    def section(first, stop):
        nodes = loop.body[marks[first]:marks[stop]]
        return compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec")

    return (section("wall_schedule_ms", "wall_cam_h2d_ms"),
            section("wall_plan_finalize_wait_ms", "wall_post_cleanup_ms"))


class TrainingScheduleOrderTest(unittest.TestCase):
    def test_prefetch_dispatch_and_checkpoint_order(self):
        dispatch, finalize = _training_phases()
        schedule = list(range(10))
        for rank in (0, 1):
            for equal in (False, True):
                for asynchronous in (False, True):
                    with self.subTest(rank=rank, equal=equal, asynchronous=asynchronous):
                        scheduler = CameraBatchScheduler(schedule, 4)
                        events = []
                        first = scheduler.batch(5)
                        current = SimpleNamespace(iteration=5, rank_resident_blocks=[[], []],
                                                  global_camera_ids=first.batch_indices,
                                                  rank_camera_ids=[[4, 5], [6, 7]])
                        next_plan = SimpleNamespace(iteration=9, rank_resident_blocks=[[], []],
                            global_camera_ids=[8, 9, 0, 1], prediction_replanned=False,
                            rank_camera_ids=[[8, 9], [0, 1]] if equal else [[8, 0], [9, 1]])

                        def preview(**kwargs):
                            self.assertIs(kwargs["schedule_info"], env["next_schedule"])
                            events.append("preview")
                            if asynchronous:
                                return SimpleNamespace(wait=lambda: dict(plan=next_plan, rank0_preview=None))
                            return next_plan, None, None

                        def resolve(**kwargs):
                            self.assertIs(kwargs["schedule_info"], env["next_schedule"])
                            events.append("finalize")
                            return next_plan, None

                        def snapshot():
                            events.append("snapshot")
                            return "current"

                        env = dict(
                            time=time, json=json, clock=Mock(), tide_range=lambda _: nullcontext(),
                            camera_scheduler=scheduler, next_schedule=first, iteration=5,
                            args=SimpleNamespace(bsz=4, log_folder="", checkpoint_iterations=[5, 8]),
                            opt_args=SimpleNamespace(iterations=9), ssd_training_schedule=schedule,
                            effective_trajectory_offset=0, _append_camera_batch_metrics=Mock(),
                            optimizer_step=2, optimizer_churn_tsv=None, distributed_enabled=True,
                            distributed_context=SimpleNamespace(rank=rank, world_size=2, is_rank0=rank == 0),
                            current_distributed_plan=current, equal_cameras=equal,
                            async_distributed_plan=asynchronous, _start_async_distributed_plan=preview,
                            _preview_distributed_plan=preview, _finalize_distributed_plan=resolve,
                            distributed_planner=SimpleNamespace(snapshot_state=snapshot),
                            metrics_enabled=False, timeline_writer=None, plan_process=None,
                            storage_adapter=Mock(), state_prefetch_dispatcher=Mock(), gaussians=Mock(),
                            camera_batch_prefetcher=SimpleNamespace(
                                get=lambda ids: events.append(("get", ids)),
                                submit=lambda ids: events.append(("submit", ids))),
                        )
                        exec(dispatch, env)
                        self.assertEqual(env["matched_checkpoint_iterations"], [5, 8])
                        self.assertEqual(env["checkpoint_planner_state"], "current" if rank == 0 else None)
                        expected = (["snapshot"] if rank == 0 else []) + [
                            ("get", current.rank_camera_ids[rank]), "preview"]
                        submit = ("submit", next_plan.rank_camera_ids[rank])
                        self.assertEqual(events, expected + ([submit] if equal else []))
                        exec(finalize, env)
                        self.assertEqual(events, expected + ([submit, "finalize"] if equal
                                                             else ["finalize", submit]))
                        events.clear()
                        env.update(iteration=9, optimizer_step=3)
                        exec(dispatch, env)
                        exec(finalize, env)
                        self.assertIsNone(env["checkpoint_planner_state"])
                        self.assertEqual(events, [("get", next_plan.rank_camera_ids[rank])])
