import math
import types
import unittest
import tempfile
from unittest import mock

import torch
import numpy as np

from strategies.tide_engine.gpu_resident_optimizer import GPUResidentAdam, OwnedResidentBlocks, TrustedSparseLocalIds
from strategies.tide_engine.gpu_working_set import GPUWorkingSet


COMPONENT_SPECS = GPUResidentAdam.COMPONENT_SPECS


class _Manager:
    def __init__(self, block_layout):
        self.set_layout(block_layout)

    def set_layout(self, block_layout):
        self.loaded_blocks = [block_id for block_id, _ in block_layout]
        self.block_to_gpu_slice = {
            block_id: block_slice for block_id, block_slice in block_layout
        }
        total_rows = max(block_slice.stop for _, block_slice in block_layout)
        self.local_to_global_idx = torch.arange(total_rows, device="cuda")


class _Gaussians:
    def __init__(self, manager, params, columns_lr, betas=(0.9, 0.999), eps=1e-8):
        self.gpu_working_set_manager = manager
        for name, attr_name, _, _ in COMPONENT_SPECS:
            setattr(self, attr_name, torch.nn.Parameter(params[name].clone()))
        self.optimizer = types.SimpleNamespace(
            columns_lr=torch.tensor(columns_lr, dtype=torch.float32),
            param_groups=[{"betas": betas, "eps": eps}],
        )

    def parameter_values(self):
        return {
            name: getattr(self, attr_name).detach().clone()
            for name, attr_name, _, _ in COMPONENT_SPECS
        }


def _random_params(rows, seed):
    generator = torch.Generator(device="cuda").manual_seed(seed)
    return {
        name: torch.randn((rows, width), generator=generator, device="cuda")
        for name, _, width, _ in COMPONENT_SPECS
    }


def _random_grads(rows, seed):
    generator = torch.Generator(device="cuda").manual_seed(seed)
    return {
        name: torch.randn((rows, width), generator=generator, device="cuda")
        for name, _, width, _ in COMPONENT_SPECS
    }


def _reference_step(
    params,
    state,
    block_layout,
    local_ids,
    grads,
    batch_size,
    columns_lr,
    betas,
    eps,
):
    beta1, beta2 = betas
    for block_id, block_slice in block_layout:
        selected = (local_ids >= block_slice.start) & (local_ids < block_slice.stop)
        positions = torch.nonzero(selected, as_tuple=False).flatten()
        if positions.numel() == 0:
            continue
        rows = local_ids[positions] - block_slice.start
        row_count = block_slice.stop - block_slice.start
        block_state = state.get(block_id)
        if block_state is None:
            block_state = {
                "step": 0,
                "exp_avg": {
                    name: torch.zeros((row_count, width), device="cuda")
                    for name, _, width, _ in COMPONENT_SPECS
                },
                "exp_avg_sq": {
                    name: torch.zeros((row_count, width), device="cuda")
                    for name, _, width, _ in COMPONENT_SPECS
                },
            }
            state[block_id] = block_state
        block_state["step"] += 1
        step = block_state["step"]
        bias1 = 1.0 - beta1**step
        denom_scale = math.sqrt(1.0 - beta2**step)

        for name, _, _, group_index in COMPONENT_SPECS:
            grad = grads[name][positions] / float(batch_size)
            avg = block_state["exp_avg"][name][rows]
            avg_sq = block_state["exp_avg_sq"][name][rows]
            avg = avg * beta1 + grad * (1.0 - beta1)
            avg_sq = avg_sq * beta2 + grad.square() * (1.0 - beta2)
            block_state["exp_avg"][name][rows] = avg
            block_state["exp_avg_sq"][name][rows] = avg_sq
            update = avg / (avg_sq.sqrt() / denom_scale + eps)
            params[name][local_ids[positions]] -= update * (columns_lr[group_index] / bias1)


class GPUResidentAdamAllocationTest(unittest.TestCase):
    def test_initial_allocation_matches_actual_resident_blocks(self):
        block_size = 4
        optimizer = GPUResidentAdam(
            batch_size=1,
            block_size=block_size,
            capacity_blocks=0,
            device="cpu",
        )

        optimizer.set_resident_blocks([10, 20, 30])

        expected_bytes = 3 * block_size * GPUResidentAdam.TOTAL_WIDTH * 2 * 4
        self.assertEqual(optimizer._allocated_slots, 3)
        self.assertEqual(optimizer.get_stats()["allocated_state_bytes"], expected_bytes)

    def test_planner_capacity_does_not_control_optimizer_allocation(self):
        import ast
        from pathlib import Path

        path = Path(__file__).resolve().parents[1] / "strategies/tide_engine/engine.py"
        definition = next(node for node in ast.parse(path.read_text()).body
                          if isinstance(node, ast.FunctionDef)
                          and node.name == "get_gpu_resident_optimizer")
        namespace = {"math": math, "GPUResidentAdam": GPUResidentAdam}
        exec(compile(ast.Module(body=[definition], type_ignores=[]), str(path), "exec"), namespace)

        args = types.SimpleNamespace(
            gaussian_block_size=4096,
            paper_resident_capacity_blocks=8192,
        )
        gaussians = types.SimpleNamespace(args=args)
        optimizer = types.SimpleNamespace(
            batch_size=32,
            block_size=4096,
            capacity_blocks=0,
        )

        with mock.patch.dict(namespace, GPUResidentAdam=mock.Mock(return_value=optimizer)):
            optimizer_cls = namespace["GPUResidentAdam"]
            first = namespace["get_gpu_resident_optimizer"](gaussians, batch_size=32)
            optimizer_cls.assert_called_once_with(
                batch_size=32,
                block_size=4096,
                capacity_blocks=0,
                device="cuda",
            )

            args.paper_resident_capacity_blocks = 16384
            second = namespace["get_gpu_resident_optimizer"](gaussians, batch_size=32)

        self.assertIs(first, second)
        optimizer_cls.assert_called_once()


class _CpuManager:
    def __init__(self, block_layout):
        self.set_layout(block_layout)

    def set_layout(self, block_layout):
        self.loaded_blocks = [block_id for block_id, _ in block_layout]
        self.block_to_gpu_slice = {
            block_id: block_slice for block_id, block_slice in block_layout
        }
        total_rows = max(block_slice.stop for _, block_slice in block_layout)
        self.local_to_global_idx = torch.arange(total_rows, device="cpu")


class GPUResidentAdamPersistentStateTest(unittest.TestCase):
    def test_cpu_state_cache_restores_evicted_block_state(self):
        block_size = 4
        manager = _CpuManager([(10, slice(0, block_size))])
        params = {
            name: torch.zeros((block_size, width), dtype=torch.float32)
            for name, _, width, _ in COMPONENT_SPECS
        }
        gaussians = _Gaussians(
            manager,
            params,
            columns_lr=[0.01, 0.01, 0.01, 0.01, 0.01, 0.01],
        )
        optimizer = GPUResidentAdam(
            batch_size=1,
            block_size=block_size,
            capacity_blocks=1,
            device="cpu",
        )
        optimizer.enable_cpu_state_cache()
        optimizer.set_resident_blocks([10])

        local_ids = torch.arange(block_size, dtype=torch.long)
        gradients = {
            name: torch.ones((block_size, width), dtype=torch.float32)
            for name, _, width, _ in COMPONENT_SPECS
        }
        first = optimizer.step(
            iteration=1,
            gaussians=gaussians,
            sparse_grad_local_ids=local_ids,
            sparse_grad_components=gradients,
        )
        self.assertEqual(first["cold_rows"], block_size)

        first_slot = optimizer._block_to_slot[10]
        first_avg = {
            name: optimizer._exp_avg[name]
            .view(optimizer._allocated_slots, block_size, width)[first_slot, :]
            .clone()
            for name, _, width, _ in COMPONENT_SPECS
        }

        manager.set_layout([(20, slice(0, block_size))])
        optimizer.set_resident_blocks([20])
        stats_after_eviction = optimizer.get_stats()
        self.assertEqual(stats_after_eviction["persistent_state_saves"], 1)
        self.assertEqual(stats_after_eviction["persistent_state_misses"], 2)

        manager.set_layout([(10, slice(0, block_size))])
        optimizer.set_resident_blocks([10])
        restored = optimizer.get_stats()
        self.assertEqual(restored["persistent_state_hits"], 1)
        self.assertEqual(restored["persistent_state_restores"], 1)
        self.assertGreater(restored["persistent_state_bytes"], 0)
        self.assertEqual(optimizer._slot_steps[optimizer._block_to_slot[10]], 1)

        second = optimizer.step(
            iteration=2,
            gaussians=gaussians,
            sparse_grad_local_ids=local_ids,
            sparse_grad_components=gradients,
        )
        self.assertEqual(second["cold_rows"], 0)
        second_slot = optimizer._block_to_slot[10]
        self.assertEqual(optimizer._slot_steps[second_slot], 2)
        for name, _, width, _ in COMPONENT_SPECS:
            actual = optimizer._exp_avg[name].view(
                optimizer._allocated_slots, block_size, width
            )[second_slot, :]
            torch.testing.assert_close(actual, first_avg[name] * 0.9 + 0.1)


    def test_ssd_state_cache_restores_evicted_block_state(self):
        block_size = 4
        manager = _CpuManager([(10, slice(0, block_size))])
        params = {
            name: torch.zeros((block_size, width), dtype=torch.float32)
            for name, _, width, _ in COMPONENT_SPECS
        }
        gaussians = _Gaussians(
            manager,
            params,
            columns_lr=[0.01, 0.01, 0.01, 0.01, 0.01, 0.01],
        )
        gradients = {
            name: torch.ones((block_size, width), dtype=torch.float32)
            for name, _, width, _ in COMPONENT_SPECS
        }
        with tempfile.TemporaryDirectory() as temporary:
            optimizer = GPUResidentAdam(
                batch_size=1,
                block_size=block_size,
                capacity_blocks=1,
                device="cpu",
            )
            optimizer.enable_ssd_state_cache(temporary)
            optimizer.set_resident_blocks([10])
            optimizer.step(
                iteration=1,
                gaussians=gaussians,
                sparse_grad_local_ids=torch.arange(block_size, dtype=torch.long),
                sparse_grad_components=gradients,
            )
            first_slot = optimizer._block_to_slot[10]
            first_avg = {
                name: optimizer._exp_avg[name]
                .view(optimizer._allocated_slots, block_size, width)[first_slot, :]
                .clone()
                for name, _, width, _ in COMPONENT_SPECS
            }

            manager.set_layout([(20, slice(0, block_size))])
            optimizer.set_resident_blocks([20])
            optimizer.flush_persistent_state()
            self.assertEqual(optimizer.get_stats()["persistent_state_saves"], 1)

            manager.set_layout([(10, slice(0, block_size))])
            optimizer.set_resident_blocks([10])
            self.assertEqual(optimizer.get_stats()["persistent_state_hits"], 1)
            self.assertEqual(optimizer._slot_steps[optimizer._block_to_slot[10]], 1)
            for name, _, width, _ in COMPONENT_SPECS:
                actual = optimizer._exp_avg[name].view(
                    optimizer._allocated_slots, block_size, width
                )[optimizer._block_to_slot[10], :]
                torch.testing.assert_close(actual, first_avg[name])
            optimizer.close()


class _VersionedCpuManager(_CpuManager):
    def __init__(self, layout):
        self.layout_version = 0
        super().__init__(layout)

    def bump_layout_version(self):
        self.layout_version += 1
        return self.layout_version

    def set_layout(self, layout):
        super().set_layout(layout)
        self.bump_layout_version()


class PersistentSlotTest(unittest.TestCase):
    def test_only_changes_reassigned_slices_and_invalidates_lookup_lazily(self):
        manager = GPUWorkingSet.__new__(GPUWorkingSet)
        manager._layout_version = 0
        manager.loaded_blocks = []
        manager.num_blocks, manager.num_total, manager.block_size = 5, 17, 4
        manager.device = "cpu"
        manager._persistent_free_slots = [3, 2, 1, 0]
        manager._persistent_block_to_slot = {}
        manager.block_to_gpu_slice = {}
        self.assertEqual(manager._update_persistent_slots({0, 4, 2}, True), ([0, 2, 4], [0, 1, 2], 9))
        kept = manager.block_to_gpu_slice[2]
        self.assertEqual(manager.global_to_local(torch.tensor([0, 8, 16])).tolist(), [0, 4, 8])
        starts = manager._block_starts
        self.assertEqual(manager._update_persistent_slots({0, 2, 4}, True), ([], [], 9))
        self.assertIs(manager._block_starts, starts)
        self.assertEqual(manager._update_persistent_slots({1, 2}, True), ([1], [0, 2], 8))
        self.assertIsNone(manager._block_starts)
        self.assertIs(manager.block_to_gpu_slice[2], kept)
        self.assertEqual(manager.global_to_local(torch.tensor([0, 4, 8, 16])).tolist(), [-1, 0, 4, -1])
        self.assertEqual(manager._update_persistent_slots({2}, False), ([2], [0, 1], 4))
        self.assertEqual(manager._update_persistent_slots(set(), True), ([], [0], 0))


class IndexedAdamTest(unittest.TestCase):
    def compare_updates(self, device, clip):
        manager = _VersionedCpuManager([(10, slice(0, 4)), (20, slice(4, 7))])
        manager.local_to_global_idx = manager.local_to_global_idx.to(device)
        manager._persistent_slot_capacity = 2
        manager._persistent_block_to_slot = {10: 0, 20: 1}
        manager.block_size = 4
        rng = torch.Generator().manual_seed(318)
        params = {name: torch.randn((7, w), generator=rng).to(device)
                  for name, _, w, _ in COMPONENT_SPECS}
        models = [_Gaussians(manager, params, [0.01] * 6) for _ in range(2)]
        opts = [GPUResidentAdam(batch_size=3, block_size=4, device=device,
                                update_clip_lr_multiple=clip) for _ in range(2)]
        for opt in opts:
            self.addCleanup(opt.close)
            opt.set_resident_blocks([10, 20])
        active = torch.tensor([0, 2, 3, 4, 6], device=device)
        for step, indices in enumerate(([0, 3], [], [1], [0, 1, 2, 3, 4], [2, 4]), 1):
            rows = torch.tensor(indices, device=device, dtype=torch.long)
            grads = {name: torch.randn((5, w), generator=rng).to(device)
                     for name, _, w, _ in COMPONENT_SPECS}
            compact = {name: tensor.index_select(0, rows) for name, tensor in grads.items()}
            expected = opts[0].step(step, models[0], active.index_select(0, rows), compact)
            ids = TrustedSparseLocalIds.from_active_rows(active, rows, manager)
            result = opts[1].step(step, models[1], ids, grads)
            self.assertEqual(result, expected)
            self.assertEqual(opts[0]._slot_steps, opts[1]._slot_steps)
            for pair in ((models[0].parameter_values(), models[1].parameter_values()),
                         (opts[0]._exp_avg, opts[1]._exp_avg),
                         (opts[0]._exp_avg_sq, opts[1]._exp_avg_sq)):
                for name in grads:
                    torch.testing.assert_close(pair[0][name], pair[1][name], rtol=0, atol=0)
        before = list(opts[1]._slot_steps)
        bad = dict(grads, xyz=grads["xyz"][:-1])
        with self.assertRaisesRegex(RuntimeError, "source for xyz"):
            opts[1].step(6, models[1], ids, bad)
        manager.bump_layout_version()
        with self.assertRaisesRegex(RuntimeError, "invalid indexed"):
            opts[1].step(6, models[1], ids, grads)
        self.assertEqual(opts[1]._slot_steps, before)

    def test_cpu_matches_compact(self):
        for clip in (0.0, 0.2):
            self.compare_updates("cpu", clip)

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA for indexed Adam")
    def test_cuda_matches_compact(self):
        for clip in (0.0, 0.2):
            self.compare_updates("cuda", clip)


class ResidentComputePlaneTest(unittest.TestCase):
    def setUp(self):
        self.manager = _VersionedCpuManager([(10, slice(0, 4)), (20, slice(4, 7))])
        self.optimizer = GPUResidentAdam(block_size=4, device="cpu")
        self.optimizer.set_resident_blocks([10, 20])
        params = {name: torch.zeros((7, width)) for name, _, width, _ in COMPONENT_SPECS}
        self.model = _Gaussians(self.manager, params, [0.01] * 6)
        self.addCleanup(self.optimizer.close)

    def step(self, ids, **kwargs):
        tensor = ids.ids if isinstance(ids, TrustedSparseLocalIds) else ids
        return self.optimizer.step(1, self.model, ids, {
            name: torch.ones((tensor.numel(), width)) for name, _, width, _ in COMPONENT_SPECS
        }, **kwargs)

    def rows(self, ids=(0, 4)):
        return self.optimizer._working_set_state_rows(self.manager, torch.tensor(ids))

    def test_stable_admission_keeps_metadata_and_accounts_for_streaks(self):
        opt = self.optimizer
        fields = ("_block_to_slot", "_slot_to_block", "_slot_steps", "_free_slots",
                  "_slot_initialized", "_slot_row_counts", "_cpu_state_cache", "_cpu_state_lru")
        original = {key: getattr(opt, key) for key in fields}
        manager = mock.MagicMock()
        manager.claim.return_value = {}
        with mock.patch.object(opt, "_state_prefetch_manager", manager):
            opt.set_resident_blocks([20, 10], target_iteration=65)
        manager.claim.assert_called_once_with(65, [])
        manager.retire.assert_called_once_with(65)
        for key, value in original.items():
            self.assertIs(getattr(opt, key), value)
        self.assertEqual(opt._stats["mean_resident_streak"], 2)
        opt.set_resident_blocks([10, 30])
        opt.set_resident_blocks([])
        opt.set_resident_blocks([30])
        self.assertEqual(opt._stats["mean_resident_streak"], 7 / 4)

    def test_stable_admission_propagates_prefetch_error(self):
        manager = mock.MagicMock()
        manager.claim.side_effect = RuntimeError("prefetch failed")
        with mock.patch.object(self.optimizer, "_state_prefetch_manager", manager):
            with self.assertRaisesRegex(RuntimeError, "prefetch failed"):
                self.optimizer.set_resident_blocks([10, 20], target_iteration=65)
        manager.retire.assert_not_called()

    def test_owner_validation_is_shared_only_for_matching_static_table_and_rank(self):
        opt = self.optimizer
        owner = np.zeros(21, dtype=np.int32)
        owner.setflags(write=False)
        opt.state_mode = "resident_ssd_cache"
        opt.bind_block_owner(owner, 0)
        target = OwnedResidentBlocks(frozenset([10, 20]), owner, 0)
        with mock.patch.object(opt, "_validate_state_ownership", side_effect=AssertionError("rescanned")):
            opt.set_resident_blocks(target)
        for invalid in (-1, 21):
            with self.assertRaisesRegex(RuntimeError, "non-owner"):
                OwnedResidentBlocks(frozenset([invalid]), owner, 0)
        opt.bind_block_owner(owner, 1)
        with self.assertRaisesRegex(RuntimeError, "non-owner"):
            opt.set_resident_blocks(target)
        opt.bind_block_owner(np.ones(21, dtype=np.int32), 0)
        for ids in (target, [10, 20]):
            with self.assertRaisesRegex(RuntimeError, "non-owner"):
                opt.set_resident_blocks(ids)

    def test_layout_cache_reuses_tensors_and_invalidates_each_generation(self):
        self.rows()
        cached = self.optimizer._cached_working_set_layout
        with mock.patch.object(torch, "tensor", side_effect=AssertionError("layout upload")):
            self.optimizer._working_set_state_rows(self.manager, torch.arange(2))
        self.assertIs(cached, self.optimizer._cached_working_set_layout)
        version = self.optimizer._slot_map_version
        storage = self.optimizer._storage_version
        self.optimizer.set_resident_blocks([10, 20])
        self.optimizer._clear_slots([0])
        self.assertEqual(version, self.optimizer._slot_map_version)
        self.assertEqual(storage, self.optimizer._storage_version)

        # Same-capacity eviction/rebinding invalidates independently of manager generation.
        self.optimizer.set_resident_blocks([20, 30])
        self.manager.loaded_blocks = [30, 20]
        self.manager.block_to_gpu_slice = {30: slice(0, 4), 20: slice(4, 7)}
        self.rows()
        self.assertIsNot(cached, self.optimizer._cached_working_set_layout)
        self.assertEqual(storage, self.optimizer._storage_version)
        self.assertGreater(self.optimizer._slot_map_version, version)
        cached = self.optimizer._cached_working_set_layout

        # Tail length / prefetched-buffer switch / working-set growth publish versions.
        for layout in ([(30, slice(0, 3)), (20, slice(3, 7))],
                       [(20, slice(0, 3)), (30, slice(3, 7))],
                       [(20, slice(0, 4)), (30, slice(4, 8))]):
            self.manager.set_layout(layout)
            self.rows()
            self.assertIsNot(cached, self.optimizer._cached_working_set_layout)
            cached = self.optimizer._cached_working_set_layout
        self.optimizer._ensure_storage(5)
        self.rows()
        self.assertIsNot(cached, self.optimizer._cached_working_set_layout)
        self.assertGreater(self.optimizer._storage_version, storage)

        # Simulate clear followed by reload: even identical slices are a new layout.
        cached = self.optimizer._cached_working_set_layout
        self.manager.loaded_blocks.clear()
        self.manager.block_to_gpu_slice.clear()
        self.manager.bump_layout_version()
        with self.assertRaisesRegex(RuntimeError, "no resident blocks"):
            self.rows()
        self.manager.set_layout([(20, slice(0, 4)), (30, slice(4, 8))])
        self.rows()
        self.assertIsNot(cached, self.optimizer._cached_working_set_layout)

    def test_unversioned_stub_never_reuses_layout(self):
        manager = _CpuManager([(10, slice(0, 4))])
        ids = torch.arange(2)
        self.optimizer._working_set_state_rows(manager, ids)
        manager.set_layout([(20, slice(0, 4))])
        result = self.optimizer._working_set_state_rows(manager, ids)
        self.assertEqual(result[2], [20])
        self.assertIsNone(self.optimizer._cached_working_set_layout)

    def test_trusted_credential_skips_boolean_sync(self):
        ids = torch.tensor([0, 2, 4, 6])
        trusted = TrustedSparseLocalIds.from_sorted_unique(ids, self.manager)
        with mock.patch.object(torch.Tensor, "__bool__", side_effect=AssertionError("host sync")):
            self.step(trusted)
        self.assertEqual(self.optimizer._slot_steps[:2], [1, 1])

    def test_fixed_slot_lookup_matches_search_across_reassignments(self):
        rng = np.random.default_rng(75)
        self.manager.block_size = 4
        self.manager._persistent_slot_capacity = 8
        for _ in range(100):
            physical = dict(zip([10, 20], rng.choice(8, 2, replace=False).tolist()))
            layout = [(k, slice(i * 4, i * 4 + int(rng.integers(1, 5)))) for k, i in physical.items()]
            self.manager._persistent_block_to_slot = physical
            self.manager.set_layout(layout)
            rows = sorted(row for _, sl in layout for row in range(sl.start, sl.stop))
            ids = torch.tensor(rows[::2])
            expected = self.optimizer._working_set_state_rows(
                self.manager, ids, validate_mapping=True)
            with mock.patch.object(torch, "searchsorted", side_effect=AssertionError("binary search")):
                result = self.optimizer._working_set_state_rows(
                    self.manager, ids, assume_sorted_unique=True)
            for actual, reference in zip(result[:2], expected[:2]):
                self.assertTrue(torch.equal(actual, reference))
            self.assertEqual(result[2:], expected[2:])
        hole = min(set(range(8)) - set(physical.values()))
        with self.assertRaisesRegex(RuntimeError, "empty persistent slot"):
            self.optimizer._working_set_state_rows(
                self.manager, torch.tensor([4 * hole]), assume_sorted_unique=True)
        with self.assertRaisesRegex(RuntimeError, "not contained"):
            self.optimizer._working_set_state_rows(
                self.manager, torch.tensor([4 * hole]), validate_mapping=True)

    def test_invalid_credentials_fall_back_to_strict_public_validation(self):
        for values in ([2, 0], [0, 0]):
            with self.subTest(values=values):
                ids = torch.tensor(values)
                with self.assertRaisesRegex(ValueError, "sorted and unique"):
                    self.step(ids)
                with self.assertRaisesRegex(ValueError, "sorted and unique"):
                    self.optimizer._working_set_state_rows(self.manager, ids)
                credential = TrustedSparseLocalIds.from_sorted_unique(ids, self.manager)
                self.manager.bump_layout_version()
                with self.assertRaisesRegex(ValueError, "sorted and unique"):
                    self.step(credential)
                credential = TrustedSparseLocalIds(ids, -1, self.manager.layout_version,
                                                  ids.numel(), ids.data_ptr())
                with self.assertRaisesRegex(ValueError, "sorted and unique"):
                    self.step(ids, trusted_sparse_local_ids=credential)
        self.assertEqual(self.optimizer._slot_steps[:2], [0, 0])

    def test_metadata_pinned_fallback_high_water_and_latest_lr(self):
        original_empty = torch.empty
        def empty(*args, **kwargs):
            if kwargs.get("pin_memory"):
                raise RuntimeError("pin unavailable")
            return original_empty(*args, **kwargs)
        with mock.patch.object(torch, "empty", side_effect=empty), \
             mock.patch.object(torch.cuda, "is_available", return_value=True):
            self.step(torch.tensor([0, 4]))
        buffer = self.optimizer._metadata_cpu
        self.step(torch.tensor([0]))
        self.assertIs(buffer, self.optimizer._metadata_cpu)
        for block, step in ((10, 2), (20, 1)):
            slot = self.optimizer._block_to_slot[block]
            self.assertEqual(self.optimizer._slot_steps[slot], step)
            self.assertAlmostEqual(float(self.optimizer._bias_correction1[slot]), 1 - 0.9**step)
            self.assertAlmostEqual(float(self.optimizer._denom_scale[slot]), math.sqrt(1 - 0.999**step))
        for cols in (torch.ones(6), torch.ones(59), [1.] * 6, [1.] * 59):
            with mock.patch.object(torch, "tensor", side_effect=AssertionError("LR allocation")):
                self.assertEqual(self.optimizer._normalize_columns_lr(cols)["xyz"], 1.)
                cols[0] = 0.5
                self.assertEqual(self.optimizer._normalize_columns_lr(cols)["xyz"], 0.5)

    def test_checkpoint_immediately_after_step_preserves_bias_and_next_update(self):
        ids = torch.tensor([0, 4])
        self.step(ids)
        self.rows()
        with tempfile.TemporaryDirectory() as directory:
            exported = self.optimizer.export_persistent_state(directory)
            restored = GPUResidentAdam(block_size=4, device="cpu")
            self.addCleanup(restored.close)
            restored.restore_resident_checkpoint(exported["manifest"])
            self.assertGreater(restored._slot_map_version, 0)
            resumed = _Gaussians(self.manager, self.model.parameter_values(), [0.01] * 6)
            gradients = {name: torch.ones((2, width)) for name, _, width, _ in COMPONENT_SPECS}
            self.step(ids)
            restored.step(2, resumed, ids, gradients)
            for name, attr, _, _ in COMPONENT_SPECS:
                torch.testing.assert_close(getattr(resumed, attr), getattr(self.model, attr), rtol=0, atol=0)
            for block in (10, 20):
                slot = restored._block_to_slot[block]
                self.assertEqual(restored._slot_steps[slot], 2)
                self.assertAlmostEqual(float(restored._bias_correction1[slot]), 1 - 0.9**2)

    @staticmethod
    def _load_function(filename, name):
        import ast
        import typing
        from pathlib import Path
        path = Path(__file__).resolve().parents[1] / "strategies/tide_engine" / filename
        definition = next(node for node in ast.parse(path.read_text()).body
                          if isinstance(node, ast.FunctionDef) and node.name == name)
        namespace = dict(vars(typing), torch=torch)
        exec(compile(ast.Module(body=[definition], type_ignores=[]), str(path), "exec"), namespace)
        return namespace[name]

    def test_engine_mapping_rebuild_bumps_only_after_replacement(self):
        ensure = self._load_function("engine.py", "ensure_local_to_global_mapping")
        self.manager.block_size = 4
        self.manager.device = torch.device("cpu")
        self.manager.local_to_global_idx = None
        before = self.manager.layout_version
        mapping = ensure(self.model, 100)
        self.assertEqual(mapping.tolist(), [40, 41, 42, 43, 80, 81, 82])
        self.assertEqual(self.manager.layout_version, before + 1)
        self.assertIs(ensure(self.model, 100), mapping)
        self.assertEqual(self.manager.layout_version, before + 1)

    def test_prefetched_buffer_activation_invalidates_existing_layout_cache(self):
        activate = self._load_function("runtime.py", "activate_paper_prefetched_buffer")
        self.rows()
        cached = self.optimizer._cached_working_set_layout
        active = types.SimpleNamespace(
            **self.model.parameter_values(), local_to_global_idx=torch.arange(7),
            loaded_blocks=[20, 10], filters_local=[], resident_blocks=[20, 10],
            streamed_blocks=[], evicted_blocks=[],
            block_to_local_slice={20: slice(0, 3), 10: slice(3, 7)},
        )
        self.manager.num_total = 100
        activate(self.model, types.SimpleNamespace(active_buffer=active), lambda *a, **k: None)
        rows = self.rows()
        self.assertIsNot(cached, self.optimizer._cached_working_set_layout)
        self.assertEqual(rows[2], [20, 10])

    def test_step_then_background_quantized_eviction_and_restore_preserves_clock(self):
        from tests.test_state_extent_optimizer import FakeExtentCache
        optimizer = GPUResidentAdam(block_size=4, device="cpu")
        self.addCleanup(optimizer.close)
        cache = FakeExtentCache()
        optimizer.enable_state_extent(cache, quantization="int8", qtile_size=512)
        optimizer.set_resident_blocks([10, 20])
        gradients = {name: torch.ones((2, width)) for name, _, width, _ in COMPONENT_SPECS}
        ids = torch.tensor([0, 4])
        optimizer.step(1, self.model, ids, gradients)
        optimizer.set_resident_blocks([])
        optimizer.flush_persistent_state()
        self.assertEqual(cache.peek_block_state(10)["step"], 1)
        self.assertEqual(cache.peek_block_state(20)["step"], 1)
        optimizer.set_resident_blocks([10, 20])
        optimizer.step(2, self.model, ids, gradients)
        for block in (10, 20):
            slot = optimizer._block_to_slot[block]
            self.assertEqual(optimizer._slot_steps[slot], 2)
            self.assertAlmostEqual(float(optimizer._bias_correction1[slot]), 1 - 0.9**2)
            self.assertAlmostEqual(float(optimizer._denom_scale[slot]), math.sqrt(1 - 0.999**2))


@unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
class GPUResidentAdamTest(unittest.TestCase):
    def setUp(self):
        torch.cuda.set_device(0)
        self.block_size = 4
        self.batch_size = 3
        self.columns_lr = [0.01, 0.02, 0.03, 0.04, 0.05, 0.06]
        self.betas = (0.9, 0.999)
        self.eps = 1e-15
        self.optimizer = GPUResidentAdam(
            batch_size=self.batch_size,
            block_size=self.block_size,
            capacity_blocks=2,
            device="cuda",
        )
        self.reference_state = {}

    def assert_parameters_close(self, gaussians, reference):
        for name, actual in gaussians.parameter_values().items():
            torch.testing.assert_close(actual, reference[name], rtol=2e-5, atol=2e-6)

    def run_step(self, gaussians, reference, local_ids, grads, iteration):
        stats = self.optimizer.step(
            iteration=iteration,
            gaussians=gaussians,
            sparse_grad_local_ids=local_ids,
            sparse_grad_components=grads,
        )
        layout = [
            (block_id, gaussians.gpu_working_set_manager.block_to_gpu_slice[block_id])
            for block_id in gaussians.gpu_working_set_manager.loaded_blocks
        ]
        _reference_step(
            reference,
            self.reference_state,
            layout,
            local_ids,
            grads,
            self.batch_size,
            self.columns_lr,
            self.betas,
            self.eps,
        )
        self.assert_parameters_close(gaussians, reference)
        return stats

    def test_matches_reference_across_retention_eviction_and_readmission(self):
        first_layout = [(10, slice(0, 4)), (20, slice(4, 7))]
        manager = _Manager(first_layout)
        initial = _random_params(7, seed=10)
        gaussians = _Gaussians(
            manager, initial, self.columns_lr, betas=self.betas, eps=self.eps
        )
        reference = {name: value.clone() for name, value in initial.items()}
        self.optimizer.set_resident_blocks([10, 20])

        local_ids = torch.tensor([0, 2, 4, 6], device="cuda")
        stats = self.run_step(
            gaussians, reference, local_ids, _random_grads(4, seed=20), iteration=1
        )
        self.assertEqual(stats, {"updated_blocks": 2, "updated_block_ids": [10, 20], "touched_rows": 4, "cold_rows": 4})

        local_ids = torch.tensor([1, 4, 5], device="cuda")
        stats = self.run_step(
            gaussians, reference, local_ids, _random_grads(3, seed=21), iteration=2
        )
        self.assertEqual(stats, {"updated_blocks": 2, "updated_block_ids": [10, 20], "touched_rows": 3, "cold_rows": 0})

        # Block 20 remains resident but moves to another local slice; block 30 is cold.
        second_layout = [(20, slice(0, 3)), (30, slice(3, 7))]
        manager.set_layout(second_layout)
        second_params = _random_params(7, seed=11)
        for name, attr_name, _, _ in COMPONENT_SPECS:
            setattr(gaussians, attr_name, torch.nn.Parameter(second_params[name].clone()))
        reference = {name: value.clone() for name, value in second_params.items()}
        self.reference_state.pop(10)
        self.optimizer.set_resident_blocks([20, 30])
        local_ids = torch.tensor([0, 2, 3, 6], device="cuda")
        stats = self.run_step(
            gaussians, reference, local_ids, _random_grads(4, seed=22), iteration=3
        )
        self.assertEqual(stats, {"updated_blocks": 2, "updated_block_ids": [20, 30], "touched_rows": 4, "cold_rows": 2})

        # Re-admitting block 10 must not recover the state discarded above.
        third_layout = [(10, slice(0, 4))]
        manager.set_layout(third_layout)
        third_params = _random_params(4, seed=12)
        for name, attr_name, _, _ in COMPONENT_SPECS:
            setattr(gaussians, attr_name, torch.nn.Parameter(third_params[name].clone()))
        reference = {name: value.clone() for name, value in third_params.items()}
        self.reference_state.clear()
        self.optimizer.set_resident_blocks([10])
        local_ids = torch.tensor([0, 3], device="cuda")
        stats = self.run_step(
            gaussians, reference, local_ids, _random_grads(2, seed=23), iteration=4
        )
        self.assertEqual(stats, {"updated_blocks": 1, "updated_block_ids": [10], "touched_rows": 2, "cold_rows": 2})

        aggregate = self.optimizer.get_stats()
        self.assertEqual(aggregate["cold_restarts"], 4)
        self.assertEqual(aggregate["state_evictions"], 3)
        self.assertEqual(aggregate["resident_state_blocks"], 1)


if __name__ == "__main__":
    unittest.main()
