"""CPU integration checks for resident-only state in distributed checkpoints."""

import json
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

from storage.distributed_checkpoint import (
    DISTRIBUTED_CHECKPOINT_MANIFEST,
    load_distributed_checkpoint_manifest,
    load_distributed_checkpoint_root,
    write_distributed_incremental_checkpoint,
)
from storage.pure_ssd_checkpoint import (
    CHECKPOINT_MANIFEST,
    _export_optimizer_state,
    _optimizer_state_checkpoint_fields,
)
from strategies.tide_engine.checkpoint_validation import build_optimizer_provenance
from strategies.tide_engine.gpu_resident_optimizer import GPUResidentAdam
from tests.test_distributed_checkpoint_v3 import (
    _SingleRankContext,
    _args,
    _sha256,
    _write_rank_manifest,
    _write_v3_checkpoint,
)


def _write_json(path, payload):
    Path(path).write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")


def _optimizer(total_points=8, row_counts=None, resident_ids=(0, 1)):
    optimizer = GPUResidentAdam(batch_size=8, block_size=4, device="cpu")
    optimizer.set_resident_blocks(list(resident_ids))
    for block, slot in optimizer._block_to_slot.items():
        rows = (row_counts or {}).get(block, min(4, total_points - block * 4))
        optimizer._slot_initialized[slot] = True
        optimizer._slot_steps[slot] = 2
        optimizer._slot_row_counts[slot] = rows
        for name, _, width, _ in optimizer.COMPONENT_SPECS:
            optimizer._exp_avg[name].view(-1, 4, width)[slot, :rows].fill_(0.1 + block)
            optimizer._exp_avg_sq[name].view(-1, 4, width)[slot, :rows].fill_(0.2 + block)
    optimizer._global_optimizer_step = 2
    return optimizer


def _write_resident_rank(rank_dir, optimizer, *, total_points=8):
    manifest = _write_rank_manifest(rank_dir)
    model = types.SimpleNamespace(_paper_gpu_resident_optimizer=optimizer,
                                  _tide_global_optimizer_step=2)
    state = _export_optimizer_state(model, Path(rank_dir))
    manifest.update(_optimizer_state_checkpoint_fields(state, Path(rank_dir)))
    manifest["total_points"] = total_points
    _write_json(Path(rank_dir) / CHECKPOINT_MANIFEST, manifest)
    return manifest


def _write_fixture(directory, *, total_points=8, row_counts=None, world_size=1):
    checkpoint = _write_v3_checkpoint(directory)
    for rank in range(world_size):
        resident_ids = [block for block in range(2) if block % world_size == rank]
        _write_resident_rank(checkpoint / f"rank_{rank}",
                             _optimizer(total_points, row_counts, resident_ids), total_points=total_points)
    owner_path = checkpoint / "block_owner.npy"
    np.save(owner_path, np.asarray([block % world_size for block in range(2)], dtype=np.int32))
    root_path = checkpoint / DISTRIBUTED_CHECKPOINT_MANIFEST
    root = json.loads(root_path.read_text())
    root.update(
        total_points=total_points,
        world_size=world_size,
        block_owner_sha256=_sha256(owner_path),
        rank_manifests=[f"rank_{rank}" for rank in range(world_size)],
        optimizer_state_mode="resident_checkpoint_per_rank",
        optimizer_ema_saved=True,
        optimizer_curvature_saved=False,
        optimizer_state_format_version=1,
        state_storage="resident_snapshot",
        snapshot_scope="resident_only",
        state_quantization="off",
        optimizer_provenance=build_optimizer_provenance(_args(paper_optimizer_algorithm="adam")),
        rank_manifest_sha256=[_sha256(checkpoint / f"rank_{rank}" / CHECKPOINT_MANIFEST)
                              for rank in range(world_size)],
    )
    _write_json(root_path, root)
    return checkpoint


def _edit_root(checkpoint, edit):
    path = checkpoint / DISTRIBUTED_CHECKPOINT_MANIFEST
    root = json.loads(path.read_text())
    edit(root)
    _write_json(path, root)


def _edit_rank(checkpoint, edit, rank=0):
    path = checkpoint / f"rank_{rank}" / CHECKPOINT_MANIFEST
    manifest = json.loads(path.read_text())
    edit(manifest)
    _write_json(path, manifest)
    _edit_root(checkpoint, lambda root: root["rank_manifest_sha256"].__setitem__(rank, _sha256(path)))


def _edit_snapshot(checkpoint, edit):
    path = checkpoint / "rank_0" / "optimizer_state_resident" / "manifest.json"
    snapshot = json.loads(path.read_text())
    edit(snapshot)
    _write_json(path, snapshot)
    _edit_rank(checkpoint, lambda manifest: manifest.update(optimizer_state_manifest_sha256=_sha256(path)))


class DistributedResidentCheckpointTest(unittest.TestCase):
    def test_load_routes_real_resident_snapshot_without_enabling_eviction_persistence(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = _write_fixture(directory)
            root = load_distributed_checkpoint_root(checkpoint)
            self.assertEqual(root["optimizer_state_mode"], "resident_checkpoint_per_rank")
            manifest = load_distributed_checkpoint_manifest(
                checkpoint, rank=0, world_size=1, global_bsz=8,
                args=_args(paper_optimizer_algorithm="adam"),
            )
            self.assertEqual(manifest["_tide_optimizer_state_mode"], "resident_checkpoint_per_rank")
            self.assertEqual(manifest["_tide_global_optimizer_step"], 2)
            self.assertEqual(manifest["_tide_planner_state"]["resident"], [0, 1])
            restored = GPUResidentAdam(block_size=4, device="cpu")
            restored.restore_resident_checkpoint(manifest["optimizer_state_manifest"])
            self.assertEqual(restored._resident_blocks, {0, 1})
            self.assertEqual(restored._global_optimizer_step, 2)
            self.assertFalse(restored._persistent_state_enabled)
            self.assertIsNone(restored._ssd_state_store)
            restored.set_resident_blocks([1])
            restored.set_resident_blocks([0, 1])
            self.assertFalse(restored._slot_initialized[restored._block_to_slot[0]])

    def test_two_ranks_route_only_their_owned_resident_moments(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = _write_fixture(directory, world_size=2)
            root = load_distributed_checkpoint_root(checkpoint)
            self.assertEqual(root["world_size"], 2)
            for rank in range(2):
                manifest = load_distributed_checkpoint_manifest(
                    checkpoint, rank=rank, world_size=2, global_bsz=8,
                    args=_args(paper_optimizer_algorithm="adam"),
                )
                restored = GPUResidentAdam(block_size=4, device="cpu")
                restored.bind_block_owner([0, 1], owner_rank=rank)
                restored.restore_resident_checkpoint(manifest["optimizer_state_manifest"])
                self.assertEqual(restored._resident_blocks, {rank})
                self.assertEqual(restored._slot_steps[restored._block_to_slot[rank]], 2)

    def test_rejects_non_owner_resident_block(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = _write_fixture(directory)
            _write_rank_manifest(checkpoint / "rank_1")
            owner_path = checkpoint / "block_owner.npy"
            np.save(owner_path, np.asarray([0, 1], dtype=np.int32))
            _edit_root(checkpoint, lambda root: root.update(
                world_size=2, block_owner_sha256=_sha256(owner_path),
                rank_manifests=["rank_0", "rank_1"],
                rank_manifest_sha256=[_sha256(checkpoint / f"rank_{rank}" / CHECKPOINT_MANIFEST)
                                      for rank in range(2)],
            ))
            with self.assertRaisesRegex(RuntimeError, "non-owner block 1"):
                load_distributed_checkpoint_root(checkpoint)

    def test_rejects_out_of_range_or_planner_missing_resident_block(self):
        for case in ("out_of_range", "planner_missing"):
            with self.subTest(case=case), tempfile.TemporaryDirectory() as directory:
                checkpoint = _write_fixture(directory)
                if case == "out_of_range":
                    _edit_snapshot(checkpoint, lambda snapshot: snapshot.update(resident_block_ids=[0, 1, 2]))
                    error = "out-of-range"
                else:
                    _edit_root(checkpoint, lambda root: root["planner_state"].update(resident=[1]))
                    error = "differs from planner_state"
                with self.assertRaisesRegex((ValueError, RuntimeError), error):
                    load_distributed_checkpoint_root(checkpoint)

    def test_partial_last_block_requires_exact_row_count(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = _write_fixture(directory, total_points=7)
            self.assertEqual(load_distributed_checkpoint_root(checkpoint)["total_points"], 7)
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = _write_fixture(directory, total_points=7, row_counts={1: 4})
            with self.assertRaisesRegex((ValueError, RuntimeError), "row_count"):
                load_distributed_checkpoint_root(checkpoint)

    def test_rejects_snapshot_global_step_different_from_root(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = _write_fixture(directory)
            _edit_snapshot(checkpoint, lambda snapshot: snapshot.update(global_optimizer_step=3))
            with self.assertRaisesRegex(RuntimeError, "resident global_optimizer_step mismatch"):
                load_distributed_checkpoint_root(checkpoint)

    def test_rejects_escaping_or_tampered_sidecars(self):
        cases = ("manifest_path", "manifest_hash", "payload_path", "payload_hash")
        for case in cases:
            with self.subTest(case=case), tempfile.TemporaryDirectory() as directory:
                checkpoint = _write_fixture(directory)
                sidecar = checkpoint / "rank_0" / "optimizer_state_resident" / "manifest.json"
                if case == "manifest_path":
                    _edit_rank(checkpoint, lambda manifest: manifest.update(optimizer_state_manifest="../outside.json"))
                    error, exception = "escapes", ValueError
                elif case == "manifest_hash":
                    sidecar.write_text(sidecar.read_text() + " ")
                    error, exception = "snapshot manifest SHA-256 mismatch", ValueError
                elif case == "payload_path":
                    _edit_snapshot(checkpoint, lambda snapshot: snapshot["blocks"]["0"].update(path="../outside.pt"))
                    error, exception = "inside its snapshot directory", ValueError
                else:
                    state = json.loads(sidecar.read_text())
                    payload = sidecar.parent / state["blocks"]["0"]["path"]
                    data = bytearray(payload.read_bytes())
                    data[len(data) // 2] ^= 1
                    payload.write_bytes(data)
                    error, exception = "checksum mismatch", ValueError
                with self.assertRaisesRegex(exception, error):
                    load_distributed_checkpoint_root(checkpoint)

    def test_rejects_rank_cold_start_under_resident_root(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = _write_fixture(directory, world_size=2)
            _edit_rank(checkpoint, lambda manifest: manifest.update(
                optimizer_state_mode="cold_start", optimizer_state_saved=False, adam_moments_saved=False,
            ), rank=1)
            with self.assertRaisesRegex(RuntimeError, "invalid resident snapshot metadata"):
                load_distributed_checkpoint_root(checkpoint)

    def test_distributed_writer_recognizes_real_resident_state_export(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "checkpoint"
            optimizer = _optimizer()

            def rank_writer(**kwargs):
                return _write_resident_rank(kwargs["checkpoint_dir"], optimizer)

            storage_adapter = types.SimpleNamespace(
                block_bounds=np.zeros((2, 6), dtype=np.float32), num_points=8, num_blocks=2, block_size=4,
            )
            with mock.patch("storage.distributed_checkpoint.write_pure_ssd_incremental_checkpoint",
                            side_effect=rank_writer):
                root = write_distributed_incremental_checkpoint(
                    context=_SingleRankContext(), storage_adapter=storage_adapter,
                    gaussians=types.SimpleNamespace(_paper_gpu_resident_optimizer=optimizer),
                    checkpoint_dir=checkpoint, iteration=9, next_iteration=17,
                    args=_args(paper_optimizer_algorithm="adam"),
                    block_owner=np.asarray([0, 0], dtype=np.int32),
                    planner_state={"resident": [0, 1], "active": [1], "recency": {0: 0.5, 1: 1.0}},
                    global_optimizer_step=2,
                )
            self.assertEqual(root["optimizer_state_mode"], "resident_checkpoint_per_rank")
            self.assertTrue(root["optimizer_ema_saved"])
            self.assertFalse(root["optimizer_curvature_saved"])
            self.assertEqual(root["optimizer_state_format_version"], 1)
            self.assertEqual(root["state_storage"], "resident_snapshot")
            self.assertEqual(root["snapshot_scope"], "resident_only")
            load_distributed_checkpoint_manifest(
                checkpoint, rank=0, world_size=1, global_bsz=8,
                args=_args(paper_optimizer_algorithm="adam"),
            )


if __name__ == "__main__":
    unittest.main()
