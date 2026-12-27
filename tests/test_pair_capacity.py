import unittest

from strategies.tide_engine.pair_capacity import (
    INT32_PAIR_LIMIT,
    choose_safe_microbatch,
    projection_pair_upper_bound,
)


class PairCapacityTest(unittest.TestCase):
    def test_upper_bound_uses_global_camera_count(self):
        self.assertEqual(
            projection_pair_upper_bound(
                participation_rows=10, local_cameras=4, world_size=2
            ),
            80,
        )

    def test_requested_microbatch_is_kept_when_safe(self):
        self.assertEqual(
            choose_safe_microbatch(
                local_camera_count=8,
                requested_microbatch=4,
                participation_rows=100,
                world_size=2,
                pair_capacity=1000,
            ),
            (4, False),
        )

    def test_overflow_chooses_largest_divisor(self):
        self.assertEqual(
            choose_safe_microbatch(
                local_camera_count=8,
                requested_microbatch=8,
                participation_rows=100,
                world_size=1,
                pair_capacity=250,
            ),
            (2, True),
        )

    def test_overflow_can_be_unrecoverable(self):
        self.assertEqual(
            choose_safe_microbatch(
                local_camera_count=4,
                requested_microbatch=2,
                participation_rows=100,
                world_size=2,
                pair_capacity=199,
            ),
            (None, True),
        )

    def test_error_policy_raises(self):
        with self.assertRaises(OverflowError):
            choose_safe_microbatch(
                local_camera_count=4,
                requested_microbatch=2,
                participation_rows=100,
                world_size=1,
                pair_capacity=100,
                policy="error",
            )

    def test_explicit_capacity_cannot_override_int32_limit(self):
        options = dict(
            local_camera_count=4, requested_microbatch=4,
            participation_rows=1 << 28, world_size=2, pair_capacity=1 << 32,
        )
        self.assertEqual(choose_safe_microbatch(**options), (2, True))
        with self.assertRaisesRegex(OverflowError, "capacity=2147483647"):
            choose_safe_microbatch(**options, policy="error")

    def test_int32_boundary_does_not_require_allocating_the_pairs(self):
        options = dict(local_camera_count=1, requested_microbatch=1, world_size=1)
        self.assertEqual(choose_safe_microbatch(
            **options, participation_rows=INT32_PAIR_LIMIT), (1, False))
        self.assertEqual(choose_safe_microbatch(
            **options, participation_rows=INT32_PAIR_LIMIT + 1), (None, True))

    def test_zero_capacity_means_int32_limit(self):
        self.assertEqual(
            choose_safe_microbatch(
                local_camera_count=2,
                requested_microbatch=2,
                participation_rows=1,
                world_size=1,
                pair_capacity=0,
            ),
            (2, False),
        )
        self.assertGreater(INT32_PAIR_LIMIT, 0)
