"""Uncapped v3 checkpoint round trips and corruption rejection."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np

from storage.distributed_checkpoint import (
    DISTRIBUTED_CHECKPOINT_MANIFEST,
    load_distributed_checkpoint_manifest,
    load_distributed_checkpoint_root,
    planner_state_from_distributed_manifest,
    write_distributed_incremental_checkpoint,
)
from tests.test_distributed_checkpoint_v3 import (
    _SingleRankContext, _args, _write_rank_manifest,
)


class UncappedDistributedCheckpointTest(unittest.TestCase):
    def _save(self, directory, active=(0, 1)):
        args = _args(paper_optimizer_state_mode="none",
                     paper_resident_capacity_blocks=-1,
                     paper_resident_selection_policy="passthrough_active_set",
                     tide_resident_per_rank_capacity_blocks=0)
        state = {"resident": list(active), "active": list(active), "recency": {}}
        checkpoint = Path(directory) / "checkpoint"
        with mock.patch(
            "storage.distributed_checkpoint.write_pure_ssd_incremental_checkpoint",
            side_effect=lambda **kwargs: _write_rank_manifest(kwargs["checkpoint_dir"]),
        ):
            root = write_distributed_incremental_checkpoint(
                context=_SingleRankContext(),
                storage_adapter=SimpleNamespace(
                    block_bounds=np.zeros((2, 6), dtype=np.float32),
                    num_points=8, num_blocks=2, block_size=4),
                gaussians=object(), checkpoint_dir=checkpoint,
                iteration=9, next_iteration=17, args=args,
                block_owner=np.asarray([0, 0], dtype=np.int32),
                planner_state=state, global_optimizer_step=2,
            )
        return checkpoint, root, args, state

    def test_uncapped_v3_save_restore_round_trip_including_empty_active(self):
        for active in ((0, 1), ()):
            with self.subTest(active=active), tempfile.TemporaryDirectory() as directory:
                checkpoint, saved, args, state = self._save(directory, active)
                root = load_distributed_checkpoint_root(checkpoint)
                self.assertEqual({key: root[key] for key in saved}, saved)
                self.assertEqual(root["checkpoint_version"], 3)
                self.assertEqual(root["global_capacity_blocks"], -1)
                self.assertEqual(root["capacity_semantics"], "global")
                self.assertEqual(planner_state_from_distributed_manifest(root), state)
                for field in ("paper_resident_capacity_blocks",
                              "paper_resident_selection_policy",
                              "tide_resident_per_rank_capacity_blocks"):
                    self.assertEqual(root["optimizer_provenance"][field], getattr(args, field))
                restored = load_distributed_checkpoint_manifest(
                    checkpoint, rank=0, world_size=1, global_bsz=8, args=args)
                self.assertEqual(restored["_tide_planner_state"], state)
                self.assertEqual(restored["_tide_global_optimizer_step"], 2)

    def test_uncapped_v3_rejects_inconsistent_provenance(self):
        changes = {"paper_resident_capacity_blocks": 2,
                   "paper_resident_selection_policy": "topc_balanced",
                   "tide_resident_per_rank_capacity_blocks": 1}
        for field, value in changes.items():
            with self.subTest(field=field), tempfile.TemporaryDirectory() as directory:
                checkpoint, root, _, _ = self._save(directory)
                root["optimizer_provenance"][field] = value
                (checkpoint / DISTRIBUTED_CHECKPOINT_MANIFEST).write_text(json.dumps(root))
                with self.assertRaisesRegex(RuntimeError, "global capacity must be positive"):
                    load_distributed_checkpoint_root(checkpoint)

    def test_uncapped_v3_rejects_resume_provenance_mismatch(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint, _, args, _ = self._save(directory)
            args.paper_resident_capacity_blocks = 2
            with self.assertRaisesRegex(ValueError, "paper_resident_capacity_blocks"):
                load_distributed_checkpoint_manifest(
                    checkpoint, rank=0, world_size=1, global_bsz=8, args=args)
            self.assertEqual(args.paper_resident_capacity_blocks, 2)

    def test_uncapped_v3_rejects_resident_active_corruption(self):
        for resident, active in (([0], [0, 1]), ([0, 1], [0]), ([], [0]), ([0], [])):
            with self.subTest(resident=resident, active=active), tempfile.TemporaryDirectory() as directory:
                checkpoint, root, _, _ = self._save(directory)
                root["planner_state"].update(resident=resident, active=active)
                (checkpoint / DISTRIBUTED_CHECKPOINT_MANIFEST).write_text(json.dumps(root))
                with self.assertRaisesRegex(RuntimeError, "residency must equal the complete active set"):
                    load_distributed_checkpoint_root(checkpoint)


if __name__ == "__main__":
    unittest.main()
