import unittest

import numpy as np

from strategies.tide_engine.distributed_plan import (
    DistributedBatchPlan,
    DistributedBatchPlanner,
    assign_cameras_balanced,
    build_balanced_block_owner,
    build_stable_block_owner,
)
from strategies.tide_engine.resident_policy import compute_topc_resident_transition


class DistributedPlanTest(unittest.TestCase):
    def _uncapped_planner(self, world_size, capacity=-1):
        # The last rank owns no blocks; the final block is a partial block.
        owner = np.arange(world_size + 1, dtype=np.int32) % (world_size - 1)
        return owner, DistributedBatchPlanner(
            block_owner=owner, total_points=4 * len(owner) - 1, block_size=4,
            world_size=world_size, resident_capacity_blocks=capacity,
            resident_lambda=0.3, resident_recency_decay=0.95,
            balanced_seed_fraction=0.25, camera_assignment="equal",
            resident_selection_policy="passthrough_active_set",
        )

    def test_uncapped_4_and_8_rank_active_growth_shrink_and_clear(self):
        for world_size in (4, 8):
            with self.subTest(world_size=world_size):
                owner, planner = self._uncapped_planner(world_size)
                previous = set()
                for iteration, active in enumerate(([0], list(range(len(owner))), [1], []), 1):
                    plan = planner.plan(
                        iteration=iteration, epoch=0, camera_ids=list(range(world_size)),
                        camera_blocks={rank: active for rank in range(world_size)},
                    )
                    self.assertEqual(plan.global_active_blocks, active)
                    self.assertEqual(plan.global_resident_blocks, active)
                    self.assertEqual(set(plan.stream_in_blocks), set(active) - previous)
                    self.assertEqual(set(plan.evict_blocks), previous - set(active))
                    self.assertEqual(plan.rank_resident_blocks, plan.rank_active_blocks)
                    for rank in range(world_size):
                        expected = [b for b in active if owner[b] == rank]
                        self.assertEqual(plan.rank_resident_blocks[rank], expected)
                        rows = sum(min(4, planner.total_points - b * 4) for b in expected)
                        self.assertEqual(plan.rank_owner_active_rows[rank], rows)
                        self.assertEqual(plan.rank_participation_rows[rank], max(1, rows))
                    self.assertEqual(plan.rank_resident_blocks[-1], [])
                    self.assertEqual(DistributedBatchPlan.from_dict(plan.to_dict()), plan)
                    self.assertEqual(set(planner.snapshot_state().resident), set(active))
                    self.assertEqual(set(planner.snapshot_state().active), set(active))
                    previous = set(active)

    def test_uncapped_preview_hit_and_active_changed_fallback(self):
        for world_size in (4, 8):
            for exact_active in ([0, 1], [0], [0, 1, 2], []):
                with self.subTest(world_size=world_size, exact_active=exact_active):
                    _, planner = self._uncapped_planner(world_size)
                    camera_ids = list(range(world_size))
                    baseline = planner.snapshot_state()
                    preview, predicted = planner.preview(
                        iteration=1, epoch=0, camera_ids=camera_ids,
                        camera_blocks={rank: [0, 1] for rank in camera_ids},
                    )
                    self.assertEqual(planner.snapshot_state(), baseline)
                    exact_blocks = {rank: exact_active for rank in camera_ids}
                    refreshed, reason = planner.refresh_active(
                        predicted_plan=preview, predicted_state=predicted,
                        camera_blocks=exact_blocks,
                    )
                    if exact_active == [0, 1]:
                        self.assertIsNone(reason)
                        self.assertEqual(refreshed, preview)
                        self.assertEqual(planner.snapshot_state(), predicted)
                    else:
                        self.assertIsNone(refreshed)
                        self.assertEqual(reason, "fallback_uncapped_active_changed")
                        self.assertEqual(planner.snapshot_state(), baseline)
                        exact = planner.plan(iteration=1, epoch=0, camera_ids=camera_ids,
                                             camera_blocks=exact_blocks)
                        _, reference = self._uncapped_planner(world_size)
                        self.assertEqual(exact, reference.plan(
                            iteration=1, epoch=0, camera_ids=camera_ids,
                            camera_blocks=exact_blocks))
                        self.assertEqual(exact.global_resident_blocks, exact_active)

    def test_passthrough_explicitly_rejects_positive_capacity(self):
        for world_size in (4, 8):
            for capacity in (1, 16):
                with self.subTest(world_size=world_size, capacity=capacity):
                    with self.assertRaisesRegex(ValueError, "requires capacity -1"):
                        self._uncapped_planner(world_size, capacity)

    def test_stable_owner_is_round_robin(self):
        owner = build_stable_block_owner(num_blocks=11, world_size=4)
        np.testing.assert_array_equal(
            owner,
            np.asarray([0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2], dtype=np.int32),
        )

    def test_owner_map_is_deterministic_complete_and_balanced(self):
        kwargs = dict(
            num_blocks=17,
            total_points=65,
            block_size=4,
            world_size=4,
            visibility_counts=[20, 1, 1, 1, 10, 1, 1, 1, 5, 1, 1, 1, 2, 1, 1, 1, 0],
        )
        first = build_balanced_block_owner(**kwargs)
        second = build_balanced_block_owner(**kwargs)
        np.testing.assert_array_equal(first, second)
        self.assertEqual(first.shape, (17,))
        self.assertTrue(np.all((first >= 0) & (first < 4)))
        self.assertTrue(all(np.any(first == rank) for rank in range(4)))
        weights = np.asarray(
            [4 * (1 + count) for count in kwargs["visibility_counts"][:-1]] + [1],
            dtype=np.int64,
        )
        loads = [int(weights[first == rank].sum()) for rank in range(4)]
        self.assertLessEqual(max(loads) - min(loads), int(weights.max()))

    def test_camera_assignment_uses_each_camera_once_and_fills_each_rank(self):
        camera_ids = list(range(16))
        camera_blocks = {camera_id: list(range(camera_id % 5 + 1)) for camera_id in camera_ids}
        assignments = assign_cameras_balanced(
            camera_ids=camera_ids,
            camera_blocks=camera_blocks,
            block_rows=[4, 4, 4, 4, 4],
            world_size=4,
        )
        self.assertEqual([len(values) for values in assignments], [4, 4, 4, 4])
        self.assertEqual(sorted(value for values in assignments for value in values), camera_ids)

    def test_balanced_heap_ties_and_full_rank_removal_match_scan(self):
        rng = np.random.default_rng(33)
        for size in (1, 2, 3, 8, 16):
            for per_rank in (0, 1, 4, 7):
                cameras = rng.permutation(size * per_rank).tolist()
                for high in (1, 8):
                    costs = rng.integers(high, size=len(cameras)).tolist()
                    blocks = {cam: list(range(costs[cam])) for cam in cameras}
                    assignments = [[] for _ in range(size)]
                    loads = [0] * size
                    for cam in sorted(cameras, key=lambda c: -costs[c]):
                        rank = min((r for r in range(size) if len(assignments[r]) < per_rank),
                                   key=lambda r: (loads[r], len(assignments[r]), r))
                        assignments[rank].append(cam)
                        loads[rank] += costs[cam]
                    expected = [sorted(row, key=cameras.index) for row in assignments]
                    union = set()
                    actual = assign_cameras_balanced(
                        camera_ids=cameras, camera_blocks=blocks, block_rows=[1] * high,
                        world_size=size, active_union=union,
                    )
                    self.assertEqual(actual, expected)
                    self.assertEqual(union, set(range(max(costs, default=0))))

    def test_planner_enforces_unique_owner_residency_and_round_trips(self):
        owner = np.asarray([block_id % 4 for block_id in range(24)], dtype=np.int32)
        planner = DistributedBatchPlanner(
            block_owner=owner,
            total_points=96,
            block_size=4,
            world_size=4,
            resident_capacity_blocks=3,
            resident_lambda=0.3,
            resident_recency_decay=0.95,
            balanced_seed_fraction=0.5,
            camera_assignment="gaussian_balanced",
        )
        camera_ids = list(range(16))
        camera_blocks = {
            camera_id: sorted({camera_id % 24, (camera_id + 4) % 24, (camera_id + 8) % 24})
            for camera_id in camera_ids
        }
        plan = planner.plan(
            iteration=1,
            epoch=0,
            camera_ids=camera_ids,
            camera_blocks=camera_blocks,
        )
        restored = DistributedBatchPlan.from_dict(plan.to_dict())
        self.assertEqual(restored, plan)
        self.assertEqual(plan.global_s1_camera_ids, plan.global_camera_ids)
        self.assertEqual(plan.rank_s1_camera_ids, plan.rank_camera_ids)
        self.assertEqual(
            plan.rank_gradient_active_blocks, plan.rank_active_blocks
        )
        self.assertEqual([len(values) for values in plan.rank_camera_ids], [4, 4, 4, 4])
        self.assertEqual(
            sorted(value for values in plan.rank_camera_ids for value in values), camera_ids
        )
        seen = set()
        for rank, blocks in enumerate(plan.rank_resident_blocks):
            self.assertLessEqual(len(blocks), 3)
            self.assertTrue(all(owner[block_id] == rank for block_id in blocks))
            self.assertFalse(seen.intersection(blocks))
            seen.update(blocks)
        self.assertLessEqual(len(plan.global_resident_blocks), 3)
        self.assertEqual(seen, set(plan.global_resident_blocks))
        self.assertEqual(
            set(plan.global_active_blocks),
            {
                block_id
                for rank_blocks in plan.rank_active_blocks
                for block_id in rank_blocks
            },
        )
        self.assertEqual(
            set(plan.stream_in_blocks),
            set(plan.global_resident_blocks),
        )

    def test_planner_rejects_duplicate_camera_ids(self):
        planner = DistributedBatchPlanner(
            block_owner=np.asarray([0, 1, 2, 3], dtype=np.int32),
            total_points=16,
            block_size=4,
            world_size=4,
            resident_capacity_blocks=1,
            resident_lambda=0.3,
            resident_recency_decay=0.95,
            balanced_seed_fraction=1.0,
        )
        with self.assertRaisesRegex(ValueError, "unique camera IDs"):
            planner.plan(
                iteration=1,
                epoch=0,
                camera_ids=[0, 1, 2, 2],
                camera_blocks={camera_id: [camera_id] for camera_id in range(4)},
            )


    def test_empty_owner_uses_one_collective_participation_row(self):
        planner = DistributedBatchPlanner(
            block_owner=np.asarray([0, 0], dtype=np.int32),
            total_points=8,
            block_size=4,
            world_size=2,
            resident_capacity_blocks=1,
            resident_lambda=1.0,
            resident_recency_decay=0.95,
            balanced_seed_fraction=1.0,
            camera_assignment="equal",
        )

        plan = planner.plan(
            iteration=1,
            epoch=0,
            camera_ids=[0, 1],
            camera_blocks={0: [0], 1: [0]},
        )

        self.assertEqual(plan.rank_owner_active_rows, [4, 0])
        self.assertEqual(plan.rank_participation_rows, [4, 1])



    def test_legacy_payload_defaults_to_s1_only(self):
        payload = {
            "iteration": 7,
            "epoch": 1,
            "global_camera_ids": [10, 11],
            "rank_camera_ids": [[10], [11]],
            "rank_resident_blocks": [[0], [1]],
            "rank_active_blocks": [[0], [1]],
        }

        plan = DistributedBatchPlan.from_dict(payload)

        self.assertEqual(plan.global_s1_camera_ids, [10, 11])
        self.assertEqual(plan.rank_s1_camera_ids, [[10], [11]])
        self.assertEqual(plan.global_gradient_active_blocks, [0, 1])
        self.assertEqual(plan.global_active_blocks, [0, 1])

    def test_preview_does_not_advance_planner_until_state_is_committed(self):
        planner = DistributedBatchPlanner(
            block_owner=np.asarray([0, 1, 0, 1, 0, 1], dtype=np.int32),
            total_points=24,
            block_size=4,
            world_size=2,
            resident_capacity_blocks=4,
            resident_lambda=0.3,
            resident_recency_decay=0.95,
            balanced_seed_fraction=1.0,
            camera_assignment="equal",
        )
        camera_ids = [0, 1]
        camera_blocks = {0: [0, 2], 1: [1, 3]}
        baseline = planner.snapshot_state()

        preview, predicted_state = planner.preview(
            iteration=1,
            epoch=0,
            camera_ids=camera_ids,
            camera_blocks=camera_blocks,
        )

        self.assertEqual(planner.snapshot_state(), baseline)
        committed = planner.plan(
            iteration=1,
            epoch=0,
            camera_ids=camera_ids,
            camera_blocks=camera_blocks,
        )
        self.assertEqual(committed, preview)
        self.assertEqual(planner.snapshot_state(), predicted_state)

    def test_preview_state_can_be_committed_without_replanning(self):
        planner = DistributedBatchPlanner(
            block_owner=np.asarray([0, 1, 0, 1, 0, 1], dtype=np.int32),
            total_points=24,
            block_size=4,
            world_size=2,
            resident_capacity_blocks=4,
            resident_lambda=0.3,
            resident_recency_decay=0.95,
            balanced_seed_fraction=1.0,
            camera_assignment="equal",
        )
        preview, predicted_state = planner.preview(
            iteration=1,
            epoch=0,
            camera_ids=[0, 1],
            camera_blocks={0: [0, 2], 1: [1, 3]},
        )
        planner.restore_state(predicted_state)

        next_plan = planner.plan(
            iteration=3,
            epoch=0,
            camera_ids=[2, 3],
            camera_blocks={2: [2, 4], 3: [3, 5]},
        )

        self.assertEqual(set(preview.global_resident_blocks), {0, 1, 2, 3})
        self.assertEqual(set(next_plan.stream_in_blocks), {4, 5})

    def test_changed_prediction_can_be_replanned_from_original_state(self):
        kwargs = dict(
            block_owner=np.asarray([0, 1, 0, 1, 0, 1], dtype=np.int32),
            total_points=24,
            block_size=4,
            world_size=2,
            resident_capacity_blocks=2,
            resident_lambda=0.3,
            resident_recency_decay=0.95,
            balanced_seed_fraction=1.0,
            camera_assignment="equal",
        )
        planner = DistributedBatchPlanner(**kwargs)
        baseline = planner.snapshot_state()
        predicted, _ = planner.preview(
            iteration=1,
            epoch=0,
            camera_ids=[0, 1],
            camera_blocks={0: [0], 1: [1]},
        )
        exact = planner.plan(
            iteration=1,
            epoch=0,
            camera_ids=[0, 1],
            camera_blocks={0: [2], 1: [3]},
        )

        reference = DistributedBatchPlanner(**kwargs).plan(
            iteration=1,
            epoch=0,
            camera_ids=[0, 1],
            camera_blocks={0: [2], 1: [3]},
        )
        self.assertEqual(baseline.resident, ())
        self.assertEqual(set(predicted.stream_in_blocks), {0, 1})
        self.assertEqual(exact, reference)

    def test_cull_metadata_round_trips_through_plan_payload(self):
        plan = DistributedBatchPlan(
            iteration=1,
            epoch=0,
            global_camera_ids=[0, 1],
            rank_camera_ids=[[0], [1]],
            rank_resident_blocks=[[0], [1]],
            rank_active_blocks=[[0], [1]],
            block_cull_ms=12.0,
            block_cull_backend="gpu",
            block_cull_gpu_kernel_ms=4.0,
            block_cull_gpu_d2h_ms=1.5,
            block_cull_cache_hit_cameras=3,
            block_cull_gpu_cameras=5,
            block_cull_output_blocks=42,
        )
        self.assertEqual(DistributedBatchPlan.from_dict(plan.to_dict()), plan)

    def test_lambda_one_prioritizes_next_active_blocks_over_recency(self):
        transition = compute_topc_resident_transition(
            current_active_blocks=[0],
            next_active_blocks=[1],
            current_resident_blocks=[0],
            previous_recency_scores={0: 1.0},
            lambda_weight=1.0,
            resident_capacity_blocks=1,
        )
        self.assertEqual(transition.next_resident_blocks, [1])


    def _two_rank_planner(self, capacity, policy=None):
        owner = np.asarray([block_id % 2 for block_id in range(16)], dtype=np.int32)
        kwargs = dict(
            block_owner=owner,
            total_points=64,
            block_size=4,
            world_size=2,
            resident_capacity_blocks=capacity,
            resident_lambda=0.3,
            resident_recency_decay=0.95,
            balanced_seed_fraction=0.25,
            camera_assignment="equal",
        )
        if policy is not None:
            kwargs["resident_selection_policy"] = policy
        return owner, DistributedBatchPlanner(**kwargs)

    # Batch 1 makes blocks 0-3 recent; batch 2 needs blocks 4-8, which then compete with
    # the recent-but-stale blocks under the Eq.(5) ranking.
    _BATCH1 = ([0, 1], {0: [0, 1], 1: [2, 3]})
    _BATCH2 = ([2, 3], {2: [4, 5, 6], 3: [7, 8]})

    def _run_two_batches(self, planner):
        planner.plan(iteration=1, epoch=0, camera_ids=self._BATCH1[0], camera_blocks=self._BATCH1[1])
        return planner.plan(iteration=17, epoch=0, camera_ids=self._BATCH2[0], camera_blocks=self._BATCH2[1])

    def test_active_first_keeps_every_active_block_when_it_fits(self):
        owner, planner = self._two_rank_planner(6, "topc_balanced")
        plan = self._run_two_batches(planner)
        active = set(plan.global_active_blocks)
        resident = set(plan.global_resident_blocks)
        self.assertEqual(active, {4, 5, 6, 7, 8})
        self.assertTrue(active <= resident)
        self.assertLessEqual(len(resident), 6)
        for rank, blocks in enumerate(plan.rank_resident_blocks):
            self.assertTrue(all(owner[block_id] == rank for block_id in blocks))

    def test_all_standard_policies_cover_active_when_it_fits(self):
        for policy in (None, "topc_balanced", "topc_strict", "topc"):
            with self.subTest(policy=policy):
                _, planner = self._two_rank_planner(6, policy)
                plan = self._run_two_batches(planner)
                self.assertTrue(set(plan.global_active_blocks) <= set(plan.global_resident_blocks))
                self.assertTrue(planner.enforce_next_active_coverage)
                expected_policy = "topc_strict" if policy == "topc" else policy or "topc_balanced"
                self.assertEqual(planner.resident_selection_policy, expected_policy)
                self.assertEqual(planner.balanced_camera_seeds, expected_policy == "topc_balanced")

    def test_active_first_selects_only_active_blocks_when_they_exceed_capacity(self):
        _, planner = self._two_rank_planner(3, "topc_balanced")
        plan = self._run_two_batches(planner)
        resident = set(plan.global_resident_blocks)
        self.assertEqual(len(resident), 3)
        self.assertTrue(resident <= set(plan.global_active_blocks))

    def test_standard_policies_match_single_rank_transition(self):
        for policy in (None, "topc_balanced", "topc", "topc_strict"):
            _, planner = self._two_rank_planner(4, policy)
            planner.plan(iteration=1, epoch=0, camera_ids=self._BATCH1[0], camera_blocks=self._BATCH1[1])
            plan = planner.plan(iteration=17, epoch=0, camera_ids=self._BATCH2[0], camera_blocks=self._BATCH2[1])
            first = compute_topc_resident_transition(
                current_active_blocks=[],
                next_active_blocks=[0, 1, 2, 3],
                current_resident_blocks=[],
                next_camera_ids=[0, 1],
                next_camera_blocks={0: [0, 1], 1: [2, 3]},
                previous_recency_scores={},
                lambda_weight=0.3,
                recency_decay=0.95,
                resident_capacity_blocks=4,
                balanced_camera_seeds=(policy in (None, "topc_balanced")),
                balanced_seed_fraction=0.25,
            )
            expected = compute_topc_resident_transition(
                current_active_blocks=[0, 1, 2, 3],
                next_active_blocks=[4, 5, 6, 7, 8],
                current_resident_blocks=first.next_resident_blocks,
                next_camera_ids=[2, 3],
                next_camera_blocks={2: [4, 5, 6], 3: [7, 8]},
                previous_recency_scores=first.updated_recency_scores,
                lambda_weight=0.3,
                recency_decay=0.95,
                resident_capacity_blocks=4,
                balanced_camera_seeds=(policy in (None, "topc_balanced")),
                balanced_seed_fraction=0.25,
            )
            self.assertEqual(plan.global_resident_blocks, expected.next_resident_blocks, msg=str(policy))

    def test_strict_active_first_disables_camera_seeds(self):
        _, planner = self._two_rank_planner(6, "topc_strict")
        self.assertFalse(planner.balanced_camera_seeds)
        self.assertTrue(planner.enforce_next_active_coverage)
        plan = self._run_two_batches(planner)
        self.assertTrue(set(plan.global_active_blocks) <= set(plan.global_resident_blocks))

    def test_planner_rejects_unknown_or_non_topc_policy(self):
        for policy in ("passthrough_active_set", "balanced", "",
                       "topc_balanced_active_first", "topc_strict_active_first"):
            with self.assertRaises(ValueError):
                self._two_rank_planner(4, policy)

    def test_active_first_survives_preview_and_state_round_trip(self):
        _, planner = self._two_rank_planner(6, "topc_balanced")
        planner.plan(iteration=1, epoch=0, camera_ids=self._BATCH1[0], camera_blocks=self._BATCH1[1])
        preview, predicted = planner.preview(
            iteration=17, epoch=0, camera_ids=self._BATCH2[0], camera_blocks=self._BATCH2[1]
        )
        self.assertTrue(set(preview.global_active_blocks) <= set(preview.global_resident_blocks))
        planner.restore_state(predicted)
        self.assertEqual(sorted(planner.snapshot_state().resident), preview.global_resident_blocks)

if __name__ == "__main__":
    unittest.main()
