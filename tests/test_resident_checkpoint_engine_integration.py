"""Exercise the real Adam state through the engine's first resumed bind."""
import math
from pathlib import Path
import shutil
import tempfile
from types import SimpleNamespace
import unittest

import torch

from strategies.tide_engine.gpu_resident_optimizer import GPUResidentAdam
from tests.test_resident_checkpoint_runtime import load_function


def model(block_ids, params=None):
    rows = len(block_ids) * 4
    manager = SimpleNamespace(
        loaded_blocks=list(block_ids),
        block_to_gpu_slice={block: slice(index * 4, (index + 1) * 4)
                            for index, block in enumerate(block_ids)},
        local_to_global_idx=torch.arange(rows),
    )
    gaussians = SimpleNamespace(gpu_working_set_manager=manager)
    for name, attr, width, _ in GPUResidentAdam.COMPONENT_SPECS:
        values = torch.zeros(rows, width) if params is None else params[name]
        setattr(gaussians, attr, torch.nn.Parameter(values.clone()))
    gaussians.optimizer = SimpleNamespace(
        columns_lr=torch.ones(6) * .01,
        param_groups=[dict(betas=(.9, .999), eps=1e-8)])
    return gaussians


def update(optimizer, gaussians, local_ids, iteration):
    return optimizer.step(
        iteration, gaussians, torch.tensor(local_ids),
        {name: torch.full((len(local_ids), width), .2 * iteration)
         for name, _, width, _ in GPUResidentAdam.COMPONENT_SPECS})


def real_factory():
    created = []

    def create(**kwargs):
        result = GPUResidentAdam(**dict(kwargs, device="cpu"))
        created.append(result)
        return result

    return load_function("strategies/tide_engine/engine.py", "get_gpu_resident_optimizer",
                         {"math": math, "GPUResidentAdam": create}), created


class ResidentCheckpointEngineIntegrationTest(unittest.TestCase):
    def test_first_bind_with_new_manager_layout_preserves_intersection_and_discards_eviction(self):
        original = GPUResidentAdam(block_size=4, batch_size=64, device="cpu")
        original.set_resident_blocks([1, 2])
        old_model = model([1, 2])
        update(original, old_model, list(range(8)), 1)
        original._global_optimizer_step = 2
        factory, created = real_factory()
        try:
            with tempfile.TemporaryDirectory() as directory:
                checkpoint = Path(directory) / "checkpoint"
                metadata = original.export_persistent_state(checkpoint)
                # The Gaussian manager has already loaded this batch's [2, 3]
                # layout before the distributed engine creates the optimizer.
                params = {
                    name: torch.cat((getattr(old_model, attr).detach()[4:8], torch.zeros(4, width)))
                    for name, attr, width, _ in original.COMPONENT_SPECS
                }
                resumed_model = model([2, 3], params)
                reference_model = model([2, 3], params)
                resumed_model.args = SimpleNamespace(
                    paper_optimizer_state_mode="resident_blocks", paper_optimizer_algorithm="adam",
                    gaussian_block_size=4,
                    _tide_distributed_context=SimpleNamespace(enabled=True, rank=0),
                    _tide_block_owner=[0, 0, 0, 0],
                    _pure_ssd_resume_manifest=dict(metadata, next_iteration=129,
                                                  _tide_global_optimizer_step=2),
                )
                restored = factory(resumed_model, 64)
                self.assertEqual(restored._resident_blocks, {1, 2})
                self.assertEqual(restored._state_owner_rank, 0)
                shutil.rmtree(checkpoint)
                # The first real plan keeps block 2, discards 1, and admits 3 cold.
                for optimizer in (original, restored):
                    optimizer.set_resident_blocks([2, 3])
                self.assertNotIn(1, restored._block_to_slot)
                self.assertFalse(restored._slot_initialized[restored._block_to_slot[3]])
                actual = update(restored, resumed_model, [0, 1, 2, 3], 2)
                expected = update(original, reference_model, [0, 1, 2, 3], 2)
                self.assertEqual(actual, expected)
                self.assertEqual(actual["cold_rows"], 0)
                for name, attr, _, _ in original.COMPONENT_SPECS:
                    torch.testing.assert_close(getattr(resumed_model, attr), getattr(reference_model, attr),
                                               rtol=0, atol=0)
                    actual_slot = restored._block_to_slot[2]
                    expected_slot = original._block_to_slot[2]
                    torch.testing.assert_close(restored._exp_avg[name][actual_slot*4:(actual_slot+1)*4],
                                               original._exp_avg[name][expected_slot*4:(expected_slot+1)*4],
                                               rtol=0, atol=0)
                restored.set_resident_blocks([1, 2, 3])
                self.assertFalse(restored._slot_initialized[restored._block_to_slot[1]])
                self.assertEqual(restored._cpu_state_cache, {})
                self.assertIsNone(restored._ssd_state_store)
                self.assertFalse(restored._persistent_state_enabled)
                self.assertEqual(restored.get_stats()["persistent_state_saves"], 0)
        finally:
            original.close()
            for optimizer in created:
                optimizer.close()

    def test_engine_owner_binding_rejects_wrong_owner_before_snapshot_allocation(self):
        original = GPUResidentAdam(block_size=4, device="cpu")
        original.set_resident_blocks([1])
        original._global_optimizer_step = 2
        factory, created = real_factory()
        try:
            with tempfile.TemporaryDirectory() as directory:
                metadata = original.export_persistent_state(directory)
                gaussians = model([1])
                gaussians.args = SimpleNamespace(
                    gaussian_block_size=4, _pure_ssd_resume_manifest=metadata,
                    _tide_distributed_context=SimpleNamespace(enabled=True, rank=0),
                    _tide_block_owner=[0, 1])
                with self.assertRaisesRegex(ValueError, "owned"):
                    factory(gaussians, 64)
                self.assertEqual(created[0]._allocated_slots, 0)
        finally:
            original.close()
            for optimizer in created:
                optimizer.close()


if __name__ == "__main__":
    unittest.main()
