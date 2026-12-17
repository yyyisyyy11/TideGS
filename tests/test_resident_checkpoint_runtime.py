"""Checkpoint restoration must not turn on eviction-state persistence."""
import ast
import math
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Tuple
import unittest


ROOT = Path(__file__).resolve().parents[1]


def load_function(relative_path, name, namespace):
    path = ROOT / relative_path
    definition = next(node for node in ast.parse(path.read_text()).body
                      if isinstance(node, ast.FunctionDef) and node.name == name)
    exec(compile(ast.Module(body=[definition], type_ignores=[]), str(path), "exec"), namespace)
    return namespace[name]


def factory(restored_step=2):
    instances = []

    class Optimizer:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)
            self.state_mode = "resident_blocks"
            self._persistent_state_enabled = False
            self._ssd_state_store = None
            self.restores = []
            self.persistent_enables = []
            self.owner = None
            instances.append(self)

        def restore_resident_checkpoint(self, path):
            self.restores.append(path)
            self.owner_at_restore = self.owner
            return {"global_optimizer_step": restored_step}

        def bind_block_owner(self, owner, owner_rank):
            self.owner = (owner, owner_rank)

        def enable_cpu_state_cache(self):
            self.persistent_enables.append("cpu")

        def enable_ssd_state_cache(self, *args, **kwargs):
            self.persistent_enables.append("ssd")

        def enable_state_extent(self, *args, **kwargs):
            self.persistent_enables.append("extent")

    get_optimizer = load_function("strategies/tide_engine/engine.py", "get_gpu_resident_optimizer",
                                 {"math": math, "GPUResidentAdam": Optimizer})
    return get_optimizer, instances


def model_with_snapshot(**overrides):
    metadata = dict(optimizer_state_mode="resident_blocks", optimizer_state_saved=True,
                    adam_moments_saved=True, optimizer_state_manifest="/saved/resident/manifest.json",
                    next_iteration=129, _tide_global_optimizer_step=2)
    metadata.update(overrides)
    return SimpleNamespace(args=SimpleNamespace(
        paper_optimizer_state_mode="resident_blocks", paper_optimizer_algorithm="adam",
        _pure_ssd_resume_manifest=metadata))


class ResidentCheckpointRuntimeTest(unittest.TestCase):
    def test_distributed_lazy_factory_restores_once_before_return_without_store(self):
        get_optimizer, instances = factory()
        model = model_with_snapshot()
        optimizer = get_optimizer(model, 64)
        self.assertEqual(optimizer.restores, ["/saved/resident/manifest.json"])
        self.assertFalse(optimizer._persistent_state_enabled)
        self.assertIsNone(optimizer._ssd_state_store)
        self.assertEqual(optimizer.persistent_enables, [])
        self.assertIs(get_optimizer(model, 64), optimizer)
        self.assertEqual(len(instances), 1)
        self.assertEqual(len(optimizer.restores), 1)

    def test_factory_refuses_to_recreate_and_rewind_a_restored_optimizer(self):
        get_optimizer, instances = factory()
        model = model_with_snapshot()
        get_optimizer(model, 64)
        with self.assertRaisesRegex(RuntimeError, "Cannot recreate"):
            get_optimizer(model, 32)
        self.assertEqual(len(instances), 1)

    def test_owner_is_bound_before_snapshot_restore(self):
        get_optimizer, _ = factory()
        model = model_with_snapshot()
        model.args._tide_distributed_context = SimpleNamespace(enabled=True, rank=1)
        model.args._tide_block_owner = [0, 1, 1]
        optimizer = get_optimizer(model, 64)
        self.assertEqual(optimizer.owner_at_restore, ([0, 1, 1], 1))

    def test_legacy_cold_checkpoint_remains_cold(self):
        get_optimizer, _ = factory()
        model = model_with_snapshot(optimizer_state_mode="cold_start", optimizer_state_manifest=None)
        optimizer = get_optimizer(model, 64)
        self.assertEqual(optimizer.restores, [])
        self.assertEqual(optimizer.persistent_enables, [])

    def test_snapshot_cannot_enable_ssd_by_requested_mode(self):
        get_optimizer, instances = factory()
        model = model_with_snapshot()
        model.args.paper_optimizer_state_mode = "resident_ssd_cache"
        with self.assertRaisesRegex(ValueError, "requires resident_blocks"):
            get_optimizer(model, 64)
        self.assertEqual(instances, [])

    def test_missing_snapshot_and_wrong_global_step_are_rejected(self):
        get_optimizer, _ = factory()
        with self.assertRaisesRegex(ValueError, "optimizer_state_manifest"):
            get_optimizer(model_with_snapshot(optimizer_state_manifest=None), 64)
        with self.assertRaisesRegex(ValueError, "global_optimizer_step"):
            get_optimizer(model_with_snapshot(_tide_global_optimizer_step=3), 64)
        get_optimizer, _ = factory(restored_step=3)
        model = model_with_snapshot()
        model.args._pure_ssd_resume_manifest.pop("_tide_global_optimizer_step")
        with self.assertRaisesRegex(ValueError, "global_optimizer_step"):
            get_optimizer(model, 64)

    def test_single_runtime_forwards_resident_sidecar_without_creating_ssd_path(self):
        initialize = load_function("strategies/tide_engine/runtime.py", "initialize_paper_mode_runtime_state",
                                   {"os": os, "Tuple": Tuple,
                                    "_GPU_RESIDENT_STATE_MODES": {"resident_blocks", "resident_ssd_cache"}})
        model = model_with_snapshot()
        model.use_gpu_features = True
        model.args.paper_optimizer_backend = "gpu_resident"
        initialize(gaussians=model, args=model.args, is_paper_ssd_mode=True, iteration=2)
        self.assertEqual(model._paper_optimizer_state_resume_manifest, "/saved/resident/manifest.json")
        self.assertFalse(hasattr(model, "_paper_optimizer_state_dir"))


if __name__ == "__main__":
    unittest.main()
