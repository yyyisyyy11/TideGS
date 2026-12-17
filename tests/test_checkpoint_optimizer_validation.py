import types
import unittest

from strategies.tide_engine.checkpoint_validation import (
    build_optimizer_provenance,
    validate_distributed_checkpoint_resume,
    validate_pure_ssd_checkpoint_optimizer,
)


def _args(**overrides):
    values = {
        "paper_optimizer_algorithm": "adam",
        "bsz": 16,
        "iterations": 30_000,
        "paper_optimizer_backend": "gpu_resident",
        "paper_optimizer_state_mode": "resident_blocks",
        "paper_resident_capacity_blocks": 2048,
        "paper_resident_selection_policy": "topc_balanced",
        "paper_resident_lambda": 0.3,
        "paper_resident_recency_decay": 0.95,
        "paper_balanced_seed_fraction": 0.25,
        "lambda_dssim": 0.2,
        "ssd_schedule_ordering": "trajectory",
        "tide_camera_assignment": "equal",
        "tide_camera_microbatch": 4,
    }
    values.update(overrides)
    return types.SimpleNamespace(**values)


def _v3_root(args=None, **overrides):
    args = args or _args()
    root = {
        "checkpoint_version": 3,
        "world_size": 2,
        "global_bsz": 16,
        "next_iteration": 177,
        "global_capacity_blocks": 2048,
        "camera_assignment": "equal",
        "camera_microbatch": 4,
        "optimizer_provenance": build_optimizer_provenance(args),
        "global_optimizer_step": 11,
        "optimizer_state_mode": "cold_start_per_rank",
        "optimizer_ema_saved": False,
        "optimizer_curvature_saved": False,
    }
    root.update(overrides)
    return root


class CheckpointOptimizerValidationTest(unittest.TestCase):
    def test_legacy_resident_policy_provenance_is_normalized(self):
        for legacy, standard in (
            ("topc", "topc_strict"),
            ("topc_balanced_active_first", "topc_balanced"),
            ("topc_strict_active_first", "topc_strict"),
        ):
            with self.subTest(legacy=legacy):
                args = _args(paper_resident_selection_policy=standard)
                root = _v3_root(args)
                root["optimizer_provenance"]["paper_resident_selection_policy"] = legacy
                validate_distributed_checkpoint_resume(args, root, world_size=2)
                provenance = build_optimizer_provenance(_args(paper_resident_selection_policy=legacy))
                self.assertEqual(provenance["paper_resident_selection_policy"], standard)

    def test_future_distributed_manifest_version_is_rejected(self):
        with self.assertRaisesRegex(
            ValueError,
            "Unsupported distributed checkpoint version: 4",
        ):
            validate_distributed_checkpoint_resume(
                _args(),
                _v3_root(checkpoint_version=4),
                world_size=2,
            )

    def test_matching_v3_configuration_is_accepted(self):
        args = _args()
        validate_distributed_checkpoint_resume(
            args,
            _v3_root(args),
            world_size=2,
            global_bsz=16,
        )



    def test_legacy_distributed_checkpoint_only_allows_adam(self):
        root = {
            "checkpoint_version": 2,
            "world_size": 2,
            "global_bsz": 16,
            "global_capacity_blocks": 2048,
            "camera_assignment": "equal",
            "camera_microbatch": 4,
        }
        with self.assertRaisesRegex(ValueError, "Unsupported legacy optimizer algorithm"):
            validate_distributed_checkpoint_resume(_args(paper_optimizer_algorithm="unsupported"), root, world_size=2)

        validate_distributed_checkpoint_resume(
            _args(paper_optimizer_algorithm="adam"),
            root,
            world_size=2,
        )

    def test_world_batch_capacity_and_camera_mismatches_are_rejected(self):
        cases = {
            "world_size": (_args(), _v3_root(), {"world_size": 4}),
            "global_bsz": (_args(bsz=8), _v3_root(), {"world_size": 2}),
            "paper_resident_capacity_blocks": (
                _args(paper_resident_capacity_blocks=1024),
                _v3_root(),
                {"world_size": 2},
            ),
            "tide_camera_assignment": (
                _args(tide_camera_assignment="gaussian_balanced"),
                _v3_root(),
                {"world_size": 2},
            ),
            "tide_camera_microbatch": (
                _args(tide_camera_microbatch=2),
                _v3_root(),
                {"world_size": 2},
            ),
        }
        for expected, (args, root, kwargs) in cases.items():
            with self.subTest(expected=expected):
                with self.assertRaisesRegex(ValueError, expected):
                    validate_distributed_checkpoint_resume(args, root, **kwargs)


    def test_missing_v3_field_is_rejected(self):
        root = _v3_root()
        del root["optimizer_provenance"]["paper_resident_lambda"]
        with self.assertRaisesRegex(ValueError, "paper_resident_lambda"):
            validate_distributed_checkpoint_resume(_args(), root, world_size=2)


    def test_v3_requires_cold_start_metadata_and_valid_step(self):
        with self.assertRaisesRegex(ValueError, "cold_start_per_rank"):
            validate_distributed_checkpoint_resume(
                _args(),
                _v3_root(optimizer_state_mode="cold_start"),
                world_size=2,
            )
        with self.assertRaisesRegex(ValueError, "global_optimizer_step"):
            validate_distributed_checkpoint_resume(
                _args(),
                _v3_root(global_optimizer_step=-1),
                world_size=2,
            )

    def test_v3_accepts_rank_local_ssd_optimizer_state(self):
        args = _args(
            paper_optimizer_algorithm="adam",
            paper_optimizer_state_mode="resident_ssd_cache",
        )
        root = _v3_root(
            args,
            optimizer_state_mode="resident_ssd_cache_per_rank",
            optimizer_ema_saved=True,
            optimizer_curvature_saved=False,
            optimizer_state_format_version=2,
        )
        validate_distributed_checkpoint_resume(args, root, world_size=2)

    def test_v3_rank_local_ssd_state_requires_matching_requested_mode(self):
        root = _v3_root(
            _args(paper_optimizer_algorithm="adam"),
            optimizer_state_mode="resident_ssd_cache_per_rank",
            optimizer_ema_saved=True,
            optimizer_curvature_saved=False,
            optimizer_state_format_version=2,
        )
        with self.assertRaisesRegex(ValueError, "requested mode differs"):
            validate_distributed_checkpoint_resume(
                _args(paper_optimizer_algorithm="adam"),
                root,
                world_size=2,
            )

    def test_resident_checkpoint_accepts_checkpoint_state_without_eviction_persistence(self):
        args = _args(paper_optimizer_algorithm="adam")
        metadata = dict(
            optimizer_state_format_version=1,
            state_storage="resident_snapshot",
            snapshot_scope="resident_only",
            state_quantization="off",
        )
        root = _v3_root(args, optimizer_state_mode="resident_checkpoint_per_rank",
                        optimizer_ema_saved=True, **metadata)
        validate_distributed_checkpoint_resume(args, root, world_size=2)
        single = dict(metadata, optimizer_state_mode="resident_blocks",
                      optimizer_state_saved=True, adam_moments_saved=True,
                      optimizer_state_manifest="optimizer_state_resident/manifest.json",
                      args=vars(args))
        validate_pure_ssd_checkpoint_optimizer(args, single)

    def test_resident_checkpoint_rejects_incomplete_or_misdeclared_snapshot(self):
        args = _args(paper_optimizer_algorithm="adam")
        root = _v3_root(args, optimizer_state_mode="resident_checkpoint_per_rank",
                        optimizer_ema_saved=True, optimizer_state_format_version=1,
                        state_storage="resident_snapshot", snapshot_scope="resident_only",
                        state_quantization="off")
        cases = {
            "optimizer_state_format_version": 2,
            "state_storage": "in_patch",
            "snapshot_scope": "all_blocks",
            "state_quantization": "fp16",
            "optimizer_ema_saved": False,
            "optimizer_curvature_saved": True,
        }
        for field, value in cases.items():
            with self.subTest(field=field), self.assertRaises(ValueError):
                validate_distributed_checkpoint_resume(args, dict(root, **{field: value}))
        with self.assertRaisesRegex(ValueError, "requested mode differs"):
            changed = _args(paper_optimizer_algorithm="adam", paper_optimizer_state_mode="resident_ssd_cache")
            changed_root = dict(root, optimizer_provenance=build_optimizer_provenance(changed))
            validate_distributed_checkpoint_resume(changed, changed_root)
        single = dict(root, optimizer_state_mode="resident_blocks", optimizer_state_saved=True,
                      adam_moments_saved=True, args=vars(args))
        with self.assertRaisesRegex(ValueError, "optimizer_state_manifest"):
            validate_pure_ssd_checkpoint_optimizer(args, single)

    def test_evaluation_only_merge_cannot_be_used_for_training_resume(self):
        args = _args(paper_optimizer_algorithm="adam")
        with self.assertRaisesRegex(ValueError, "Evaluation-only"):
            validate_pure_ssd_checkpoint_optimizer(args, {"evaluation_only": True})
        with self.assertRaisesRegex(ValueError, "Evaluation-only"):
            validate_distributed_checkpoint_resume(args, _v3_root(args, evaluation_only=True))


    def test_legacy_single_rank_without_algorithm_accepts_adam(self):
        validate_pure_ssd_checkpoint_optimizer(
            _args(paper_optimizer_algorithm="adam"),
            {"args": {}},
        )


    def test_legacy_optimizer_checkpoint_is_rejected(self):
        for algorithm in ("3dgs2_tr", "sophia_tr", "sophia-tr", "other"):
            with self.subTest(algorithm=algorithm):
                root = _v3_root()
                root["optimizer_provenance"]["paper_optimizer_algorithm"] = algorithm
                with self.assertRaisesRegex(ValueError, "Unsupported legacy optimizer algorithm in checkpoint"):
                    validate_distributed_checkpoint_resume(_args(), root, world_size=2)
                with self.assertRaisesRegex(ValueError, "Unsupported legacy optimizer algorithm in checkpoint"):
                    validate_pure_ssd_checkpoint_optimizer(_args(), {"args": {"paper_optimizer_algorithm": algorithm}})


if __name__ == "__main__":
    unittest.main()
