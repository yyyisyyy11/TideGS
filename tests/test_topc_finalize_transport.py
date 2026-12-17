"""Exercise the training helpers over a real CPU process group, without CUDA."""

from contextlib import nullcontext
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from strategies.tide_engine.distributed_plan import DistributedBatchPlan, DistributedBatchPlanner
from strategies.tide_engine.plan_process import PlanProcess
from tests import test_optional_finalize_plan as fixture
from tests.test_state_prefetch_plan_hooks import load_nodes


class _Context:
    enabled = True

    def __init__(self, rank, dist):
        self.rank = rank
        self.is_rank0 = rank == 0
        self.dist = dist
        self.messages = []

    def broadcast_object(self, message):
        payload = [message]
        self.dist.broadcast_object_list(payload, src=0)
        self.messages.append(payload[0])
        return payload[0]

    def all_gather_object(self, item):
        items = [None, None]
        self.dist.all_gather_object(items, item)
        return items

    broadcast_plan_object = broadcast_object
    all_gather_plan_object = all_gather_object


def _run_rank(rank, store):
    import torch.distributed as dist

    dist.init_process_group("gloo", init_method=store, rank=rank, world_size=2,
                            timeout=timedelta(seconds=30))
    test = fixture.OptionalFinalizePlanTest()
    test.setUp()
    try:
        helpers = load_nodes(
            fixture.ROOT / "train_tidegs.py",
            {"_preview_distributed_plan", "_start_async_distributed_plan",
             "_AsyncDistributedPlanHandle", "_split_camera_blocks", "_normalize_camera_blocks",
             "_run_synchronized_training_phase"},
            dict(threading=threading, time=time, tide_range=lambda _: nullcontext(),
                 DistributedBatchPlan=DistributedBatchPlan,
                 get_camera_batch_schedule=lambda **_: test.schedule),
        )
        for mode in ("sync", "thread", "process"):
            ctx = _Context(rank, dist)
            planner = DistributedBatchPlanner(
                block_owner=[0, 1, 0, 1], total_points=13, block_size=4, world_size=2,
                resident_capacity_blocks=2, resident_lambda=0.3, resident_recency_decay=0.95,
                balanced_seed_fraction=0.25, camera_assignment="equal",
                resident_selection_policy="topc_balanced",
            ) if ctx.is_rank0 else None
            storage = SimpleNamespace(
                get_bounds_generation=lambda: 2,
                get_visible_blocks_batch=Mock(side_effect=[
                    (1, fixture._blocks([0, 3])), (2, fixture._blocks([1, 2, 3])),
                ]),
            )
            args = dict(context=ctx, planner=planner, storage_adapter=storage,
                        training_schedule=[], iteration=65, batch_size=8, schedule_ordering="trajectory")
            prefetch = Mock()
            if mode == "sync":
                preview, _, private = helpers["_preview_distributed_plan"](**args)
            else:
                service = PlanProcess(planner) if mode == "process" and ctx.is_rank0 else None
                try:
                    result = helpers["_start_async_distributed_plan"](
                        **args, block_reader=None, current_resident_blocks=[],
                        state_prefetch=prefetch, plan_process=service,
                    ).wait()
                finally:
                    if service is not None:
                        service.close()
                preview, private = result["plan"], result["rank0_preview"]
                prefetch.request.assert_called_once()
                test.assertEqual(prefetch.request.call_args.kwargs["predicted"], {0} if rank == 0 else {3})
            test.assertEqual(private is None, rank != 0)
            plan, _ = test.finalize(**args, predicted_plan=preview, rank0_preview=private,
                                    finalize_plan=True, state_prefetch=prefetch)
            prefetch.reconcile.assert_not_called()
            test.assertEqual(len(ctx.messages), 2)
            test.assertEqual(set(ctx.messages[-1]), {"active_update"})
            update = ctx.messages[-1]["active_update"]
            for field in ("global_resident_blocks", "rank_resident_blocks",
                          "stream_in_blocks", "evict_blocks"):
                test.assertNotIn(field, update)
                test.assertIs(getattr(plan, field), getattr(preview, field))
            test.assertEqual(plan.global_resident_blocks, [0, 3])
            test.assertEqual(plan.global_active_blocks, [1, 2, 3])
            test.assertEqual(plan.rank_active_blocks, [[2], [1, 3]])
            test.assertEqual(plan.rank_owner_active_rows, [0, 1])
            test.assertEqual(plan.rank_participation_rows, [1, 1])
            test.assertEqual(plan.active_resident_count, 1)
            test.assertEqual(plan.prediction_replanned, 0)
            test.assertEqual(storage.get_visible_blocks_batch.call_count, 2 if rank == 0 else 0)
            copies = ctx.all_gather_object(plan)
            test.assertEqual(copies[0], copies[1])
    finally:
        test.tearDown()
        dist.destroy_process_group()


class TopCTransportTest(unittest.TestCase):
    def test_two_cpu_ranks_share_only_residency_then_active_update(self):
        try:
            import torch.distributed as dist
            import torch.multiprocessing as mp
        except ImportError:
            self.skipTest("PyTorch is not installed")
        if not dist.is_available() or not dist.is_gloo_available():
            self.skipTest("Gloo is not available")
        with TemporaryDirectory() as tmp:
            mp.spawn(_run_rank, args=((Path(tmp) / "store").as_uri(),), nprocs=2)
