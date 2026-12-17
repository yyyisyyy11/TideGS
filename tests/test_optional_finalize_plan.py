"""Exercise the real CPU planner and training finalize helper without CUDA/torch."""

import ast
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from strategies.tide_engine.distributed_plan import (
    DistributedBatchPlan,
    DistributedBatchPlanner,
    DistributedPlannerState,
    assign_cameras_balanced,
)
from tests.test_micro_pipeline_mode import arguments_parser
from strategies.tide_engine.phase_clock import PhaseClock, phase as clock_phase


ROOT = Path(__file__).resolve().parents[1]
CAMERAS = list(range(8))


def _blocks(values):
    return {camera: list(values) if camera == 0 else [] for camera in CAMERAS}


def _planner(*, capacity=6, assignment="equal", policy="topc_strict"):
    planner = DistributedBatchPlanner(
        block_owner=[0, 1, 2, 3, 0, 1, 2, 3],
        total_points=29, block_size=4, world_size=4,
        resident_capacity_blocks=capacity, resident_lambda=0.3,
        resident_recency_decay=0.95, balanced_seed_fraction=1.0,
        camera_assignment=assignment, resident_selection_policy=policy,
    )
    planner.restore_state(DistributedPlannerState(
        resident=(0, 1, 2, 3, 6, 7), active=(0, 1, 2),
        recency={0: 2.0, 1: 1.0, 7: 0.5},
    ))
    return planner


class _Context:
    enabled = True
    is_rank0 = True
    rank = 0

    def __init__(self):
        self.statuses = []
        self.broadcasts = []

    def all_gather_object(self, value):
        self.statuses.append(value)
        return [value] + [{"rank": rank, "error": None} for rank in range(1, 4)]

    def broadcast_object(self, value):
        self.broadcasts.append(value)
        return value


class OptionalFinalizePlanTest(unittest.TestCase):
    def setUp(self):
        path = ROOT / "train_tidegs.py"
        names = {"_normalize_camera_blocks", "_split_camera_blocks", "_union_camera_ids",
                 "_run_synchronized_training_phase", "_finalize_distributed_plan"}
        tree = ast.parse(path.read_text())
        nodes = [node for node in tree.body if (
            isinstance(node, ast.FunctionDef) and node.name in names
        ) or (
            isinstance(node, ast.Assign)
            and any(isinstance(target, ast.Name) and target.id == "CULL_METRIC_FIELDS"
                    for target in node.targets)
        )]
        self.ranges = []
        self.open_ranges = []

        @contextmanager
        def tide_range(name):
            self.ranges.append(name)
            self.open_ranges.append(name)
            try:
                yield
            finally:
                self.assertEqual(self.open_ranges.pop(), name)

        self.schedule = SimpleNamespace(batch_indices=CAMERAS, epoch=1)
        namespace = dict(time=time, tide_range=tide_range, clock_phase=clock_phase,
                         DistributedBatchPlan=DistributedBatchPlan,
                         get_camera_batch_schedule=Mock(return_value=self.schedule))
        exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), namespace)
        self.finalize = namespace["_finalize_distributed_plan"]
        self.normalize = namespace["_normalize_camera_blocks"]
        self.context = _Context()

    def tearDown(self):
        self.assertEqual(self.open_ranges, [])

    def _preview(self, planner, blocks, *, iteration=65):
        predicted, state = planner.preview(
            iteration=iteration, epoch=1, camera_ids=CAMERAS, camera_blocks=blocks,
        )
        union = dict(blocks)
        return predicted, dict(bounds_generation=1, predicted_state=state,
                               union_camera_blocks=self.normalize(union))

    def _finalize(self, planner, predicted, preview, blocks, *, requested=False,
                  generation=2):
        union = dict(blocks)
        self.storage = SimpleNamespace(
            get_bounds_generation=Mock(return_value=generation),
            get_visible_blocks_batch=Mock(return_value=(generation, union)),
        )
        return self.finalize(
            context=self.context, planner=planner, storage_adapter=self.storage,
            training_schedule=object(), iteration=predicted.iteration, batch_size=8,
            schedule_ordering="trajectory", predicted_plan=predicted,
            rank0_preview=preview, finalize_plan=requested,
        )[0]

    def test_cli_default_and_explicit_full_finalize(self):
        parser, _ = arguments_parser()
        self.assertFalse(parser.parse_args([]).finalize_plan)
        self.assertTrue(parser.parse_args(["--finalize_plan"]).finalize_plan)

    def test_refresh_changes_active_assignment_and_rows_without_resident_selection(self):
        before = {camera: [0, 1] if camera == 0 else [2] for camera in CAMERAS}
        after = {0: [7], 1: [2], 2: [], 3: [2], 4: [7], 5: [], 6: [2], 7: []}
        for assignment in ("equal", "gaussian_balanced"):
            for policy in ("topc_strict", "topc_balanced"):
                with self.subTest(assignment=assignment, policy=policy):
                    planner = _planner(assignment=assignment, policy=policy)
                    predicted, preview = self._preview(
                        planner, before)
                    with patch("strategies.tide_engine.distributed_plan.compute_topc_resident_transition",
                               side_effect=AssertionError("resident selection on fast path")):
                        actual = self._finalize(planner, predicted, preview, after)
                    self.assertEqual(actual.global_active_blocks, [2, 7])
                    self.assertEqual(actual.global_gradient_active_blocks, [2, 7])
                    self.assertEqual(actual.rank_active_blocks, [[], [], [2], [7]])
                    self.assertEqual(actual.rank_owner_active_rows, [0, 0, 4, 1])
                    self.assertEqual(actual.rank_participation_rows, [1, 1, 4, 1])
                    for field in ("rank_resident_blocks", "global_resident_blocks",
                                  "stream_in_blocks", "evict_blocks"):
                        self.assertEqual(getattr(actual, field), getattr(predicted, field))
                    if assignment == "gaussian_balanced":
                        expected = assign_cameras_balanced(
                            camera_ids=CAMERAS, camera_blocks=after,
                            block_rows=[4, 4, 4, 4, 4, 4, 4, 1], world_size=4)
                        self.assertEqual(actual.rank_camera_ids, expected)
                        self.assertNotEqual(actual.rank_camera_ids, predicted.rank_camera_ids)
                    else:
                        self.assertEqual(actual.rank_camera_ids, [[0, 1], [2, 3], [4, 5], [6, 7]])
                    self.assertEqual(actual.plan_resolution, "active_refresh")
                    self.assertEqual(actual.prediction_replanned, 0)
                    self.assertIsNone(actual.prediction_missing_blocks)
                    self.assertIsNone(actual.prediction_extra_blocks)
                    self.assertEqual(actual.prediction_exact_plan_ms, 0.0)
                    self.assertEqual(planner.snapshot_state(), replace(
                        preview["predicted_state"], active=(2, 7)))
                    self.assertEqual(self.storage.get_visible_blocks_batch.call_count, 1)
                    self.assertIn("tide.cpu.plan.active_refresh", self.ranges)

    def test_unchanged_bounds_uses_cached_visibility(self):
        for requested in (False, True):
            with self.subTest(requested=requested):
                planner = _planner()
                predicted, preview = self._preview(planner, _blocks([0, 1]))
                with patch.object(planner, "plan", side_effect=AssertionError("unexpected replan")):
                    with PhaseClock() as clock:
                        actual = self._finalize(planner, predicted, preview, _blocks([7]),
                                                requested=requested, generation=1)
                self.assertGreater(clock.finish()["wall_rank_sync_ms"], 0)
                self.storage.get_visible_blocks_batch.assert_not_called()
                self.assertEqual(actual.global_active_blocks, [0, 1])
                self.assertEqual(planner.snapshot_state(), preview["predicted_state"])
                self.assertEqual(actual.plan_resolution, "active_refresh")
                self.assertIsNone(actual.prediction_missing_blocks)
                self.assertIs(actual.rank_active_blocks, predicted.rank_active_blocks)

    def test_topc_never_replans_even_on_misses_or_overflow(self):
        for policy in ("topc_strict", "topc_balanced"):
            for requested in (False, True):
                for capacity, old, new in (
                    (2, [0, 1, 2], [0]), (2, [0], [0, 1, 2]),
                    (4, [0], [0, 4]), (2, [0, 1], [4, 5, 7]),
                    (2, [0, 1, 2], [0, 1, 2]), (0, [0], [1]), (2, [0], []),
                ):
                    with self.subTest(policy=policy, requested=requested, old=old, new=new):
                        planner = _planner(capacity=capacity, policy=policy)
                        predicted, preview = self._preview(planner, _blocks(old))
                        with patch.object(planner, "plan", side_effect=AssertionError("replan")), \
                             patch.object(planner, "_build_plan", side_effect=AssertionError("regroup")), \
                             patch.object(DistributedBatchPlan, "to_dict", side_effect=AssertionError("full wire")), \
                             patch.object(DistributedBatchPlan, "from_dict", side_effect=AssertionError("full decode")):
                            actual = self._finalize(planner, predicted, preview, _blocks(new),
                                                    requested=requested)
                        for field in ("global_resident_blocks", "rank_resident_blocks",
                                      "stream_in_blocks", "evict_blocks"):
                            self.assertIs(getattr(actual, field), getattr(predicted, field))
                            self.assertNotIn(field, self.context.broadcasts[-1]["active_update"])
                        self.assertEqual(actual.plan_resolution, "active_refresh")
                        self.assertEqual(actual.prediction_replanned, 0)
                        self.assertEqual(actual.prediction_exact_plan_ms, 0)
                        self.assertEqual(actual.global_active_blocks, new)
                        self.assertEqual(actual.global_gradient_active_blocks, new)
                        covered = set(new).intersection(predicted.global_resident_blocks)
                        self.assertEqual(actual.active_resident_count, len(covered))
                        for rank in range(planner.world_size):
                            visible = [b for b in new if b % 4 == rank]
                            self.assertEqual(actual.rank_active_blocks[rank], visible)
                            rows = sum(1 if b == 7 else 4 for b in visible if b in covered)
                            self.assertEqual(actual.rank_owner_active_rows[rank], rows)
                            self.assertEqual(actual.rank_participation_rows[rank], max(1, rows))
                        self.assertEqual(planner.snapshot_state(), replace(
                            preview["predicted_state"], active=tuple(new)))


    def test_balanced_refresh_reads_each_camera_once_when_only_loads_change(self):
        class ReadOnce(list):
            def __iter__(self):
                if getattr(self, "read", False):
                    raise AssertionError("camera visibility traversed twice")
                self.read = True
                return super().__iter__()

        planner = _planner(assignment="gaussian_balanced")
        predicted, preview = self._preview(planner, _blocks([0, 1, 7]))
        after = {camera: ReadOnce([0, 1, 7] if camera == 5 else []) for camera in CAMERAS}
        with patch.object(planner, "_active_fields", side_effect=AssertionError("regroup")):
            actual = self._finalize(planner, predicted, preview, after)
        self.assertNotEqual(actual.rank_camera_ids, predicted.rank_camera_ids)
        self.assertIn(5, actual.rank_camera_ids[0])
        self.assertIs(actual.rank_active_blocks, predicted.rank_active_blocks)
        self.assertIs(actual.rank_resident_blocks, predicted.rank_resident_blocks)
        self.assertEqual(actual.rank_owner_active_rows, predicted.rank_owner_active_rows)

    def test_unchanged_visibility_after_recull_reuses_preview_layout(self):
        for requested in (False, True):
            with self.subTest(requested=requested):
                planner = _planner()
                predicted, preview = self._preview(planner, _blocks([0]))
                with patch.object(planner, "plan", side_effect=AssertionError("unexpected replan")):
                    actual = self._finalize(planner, predicted, preview, _blocks([0]),
                                            requested=requested)
                self.assertIs(actual.rank_active_blocks, predicted.rank_active_blocks)
                self.assertEqual(self.storage.get_visible_blocks_batch.call_count, 1)
                self.assertEqual(actual.prediction_replanned, 0)
                self.assertEqual(planner.snapshot_state(), preview["predicted_state"])

    def test_uncapped_keeps_exact_residency_and_replanning(self):
        for requested in (False, True):
            planner = _planner(capacity=-1, policy="passthrough_active_set")
            predicted, preview = self._preview(planner, _blocks([0]))
            actual = self._finalize(planner, predicted, preview, _blocks([0, 4]),
                                    requested=requested)
            self.assertEqual(actual.global_resident_blocks, [0, 4])
            self.assertEqual(actual.prediction_replanned, 1)
            self.assertEqual(actual.plan_resolution,
                             "full_requested" if requested else "fallback_uncapped_active_changed")
            self.assertEqual(actual.prediction_missing_blocks, 1)
            self.assertEqual(actual.prediction_extra_blocks, 0)

    def test_construction_failure_does_not_commit_preview(self):
        planner = _planner()
        baseline = planner.snapshot_state()
        predicted, preview = self._preview(planner, _blocks([0]))
        with patch.object(planner, "_active_fields", side_effect=ValueError("bad active layout")):
            with self.assertRaisesRegex(RuntimeError, "final distributed planning.*bad active layout"):
                self._finalize(planner, predicted, preview, _blocks([1]))
        self.assertEqual(planner.snapshot_state(), baseline)
        self.assertEqual(self.context.broadcasts, [])
        self.assertIn("bad active layout", self.context.statuses[-1]["error"])
        preview["predicted_state"] = replace(preview["predicted_state"], resident=())
        with self.assertRaisesRegex(RuntimeError, "different resident blocks"):
            self._finalize(planner, predicted, preview, _blocks([1]))
        self.assertEqual(planner.snapshot_state(), baseline)

    def test_cull_failure_is_published_before_broadcast(self):
        planner = _planner()
        baseline = planner.snapshot_state()
        predicted, preview = self._preview(planner, _blocks([0]))
        storage = SimpleNamespace(get_bounds_generation=lambda: 2,
                                  get_visible_blocks_batch=Mock(side_effect=OSError("cull failed")))
        with self.assertRaisesRegex(RuntimeError, "final distributed planning.*cull failed"):
            self.finalize(context=self.context, planner=planner, storage_adapter=storage,
                          training_schedule=[], iteration=65, batch_size=8,
                          schedule_ordering="trajectory", predicted_plan=predicted,
                          rank0_preview=preview)
        self.assertEqual(planner.snapshot_state(), baseline)
        self.assertEqual(self.context.broadcasts, [])

    def test_missing_visibility_is_not_an_empty_or_unchanged_camera(self):
        planner = _planner()
        baseline = planner.snapshot_state()
        predicted, preview = self._preview(planner, _blocks([0]))
        with self.assertRaisesRegex(RuntimeError, "Incomplete camera visibility"):
            self._finalize(planner, predicted, preview, {0: [0]})
        self.assertEqual(planner.snapshot_state(), baseline)
        self.assertEqual(self.context.broadcasts, [])

    def test_finalization_never_iterates_preview_residency_or_transfers(self):
        class NoScan(list):
            def __iter__(self):
                raise AssertionError("Finalize traversed preview residency")

        planner = _planner(capacity=2)
        plan, state = planner.preview(iteration=65, epoch=1, camera_ids=CAMERAS,
                                      camera_blocks=_blocks([0, 7]), share_residency=True)
        self.assertIs(plan.global_resident_blocks, state.resident)
        resident = NoScan(plan.global_resident_blocks)
        plan = replace(plan, global_resident_blocks=resident,
                       rank_resident_blocks=NoScan(plan.rank_resident_blocks),
                       stream_in_blocks=NoScan(plan.stream_in_blocks),
                       evict_blocks=NoScan(plan.evict_blocks))
        private = dict(predicted_state=replace(state, resident=resident), bounds_generation=1)
        actual = self._finalize(planner, plan, private, _blocks([1, 4, 7]))
        self.assertIs(actual.global_resident_blocks, resident)
        self.assertEqual(actual.rank_owner_active_rows, [0, 0, 0, 1])
        self.assertEqual(actual.active_resident_count, 1)

    def test_topc_reuses_next_schedule_and_rejects_stale_updates(self):
        planner = _planner()
        plan, private = self._preview(planner, _blocks([1]))
        schedule = self.finalize.__globals__["get_camera_batch_schedule"]
        result, used = self.finalize(
            context=self.context, planner=planner,
            storage_adapter=SimpleNamespace(get_bounds_generation=lambda: 1),
            training_schedule=[], schedule_info=self.schedule, iteration=plan.iteration,
            batch_size=8, schedule_ordering="trajectory", predicted_plan=plan,
            rank0_preview=private,
        )
        schedule.assert_not_called()
        self.assertIs(used, self.schedule)
        self.assertIs(result.global_resident_blocks, plan.global_resident_blocks)
        update = self.context.broadcasts[-1]["active_update"]
        with self.assertRaisesRegex(ValueError, "preview iteration"):
            DistributedBatchPlan.with_active_update(plan, {**update, "iteration": 66})

    def test_multiple_refreshes_advance_recency_once_and_state_round_trips(self):
        planner = _planner(capacity=-1)
        for batch in range(4):
            predicted, preview = self._preview(planner, _blocks([0, 1]), iteration=65 + 64 * batch)
            actual = self._finalize(planner, predicted, preview, _blocks([2, 7]))
            self.assertEqual(planner.snapshot_state().recency, preview["predicted_state"].recency)
            self.assertEqual(DistributedBatchPlan.from_dict(actual.to_dict()), actual)
            state = planner.snapshot_state()
            restored = _planner(capacity=-1)
            restored.restore_state(state)
            planner = restored
            self.assertEqual(planner.snapshot_state().active, (2, 7))

    def test_legacy_payload_preserves_numeric_comparison_defaults(self):
        planner = _planner()
        predicted, _ = self._preview(planner, _blocks([0]))
        payload = predicted.to_dict()
        for field in ("plan_resolution", "prediction_missing_blocks", "prediction_extra_blocks"):
            payload.pop(field)
        restored = DistributedBatchPlan.from_dict(payload)
        self.assertEqual(restored.plan_resolution, "initial")
        self.assertEqual(restored.prediction_missing_blocks, 0)
        self.assertEqual(restored.prediction_extra_blocks, 0)


if __name__ == "__main__":
    unittest.main()
