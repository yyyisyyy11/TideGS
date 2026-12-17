import ast
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, Iterable, Sequence
import unittest
from unittest.mock import patch

from strategies.tide_engine.distributed_metrics import (
    GRAD_ZERO_VALUE_FIELDS,
)

try:
    import torch
except ModuleNotFoundError:
    torch = None


ENGINE_PATH = (
    Path(__file__).resolve().parents[1]
    / "strategies"
    / "tide_engine"
    / "distributed_engine.py"
)


def _gradient_zero_stats(*args, **kwargs):
    from strategies.tide_engine.gradient_sparsity import (
        profile_gradient_sparsity,
    )

    return profile_gradient_sparsity(*args, **kwargs)


def _load_touched_component_rows():
    from strategies.tide_engine.gradient_sparsity import (
        touched_component_rows,
    )

    return touched_component_rows


def _load_local_ids_for_blocks():
    tree = ast.parse(ENGINE_PATH.read_text(encoding="utf-8"))
    function = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name == "_local_ids_for_blocks"
    )
    module = ast.Module(body=[function], type_ignores=[])
    ast.fix_missing_locations(module)
    namespace = {"Iterable": Iterable, "torch": torch}
    exec(compile(module, str(ENGINE_PATH), "exec"), namespace)
    return namespace["_local_ids_for_blocks"]


def _load_gradient_zero_helpers():
    tree = ast.parse(ENGINE_PATH.read_text(encoding="utf-8"))
    names = {
        "_mark_projection_cull_survivors",
        "_merge_owner_tile_survivors",
    }
    nodes = []
    for node in tree.body:
        if isinstance(node, (ast.Assign, ast.FunctionDef)):
            targets = (
                [target.id for target in node.targets if isinstance(target, ast.Name)]
                if isinstance(node, ast.Assign)
                else [node.name]
            )
            if any(name in names for name in targets):
                nodes.append(node)
    module = ast.Module(body=nodes, type_ignores=[])
    ast.fix_missing_locations(module)
    namespace = {
        "Dict": Dict,
        "torch": torch,
    }
    exec(compile(module, str(ENGINE_PATH), "exec"), namespace)
    return (
        namespace["_mark_projection_cull_survivors"],
        namespace["_merge_owner_tile_survivors"],
    )


@unittest.skipIf(torch is None, "torch is unavailable")
class DistributedOwnerActiveRowsTest(unittest.TestCase):
    def test_bulk_index_with_gaps_and_short_middle_slot(self):
        local_ids = _load_local_ids_for_blocks()
        manager = SimpleNamespace(device="cpu", block_to_gpu_slice={
            3: slice(0, 4), 5: slice(8, 9), 1: slice(12, 16), 2: slice(20, 24),
        })
        for blocks, expected in [
            ([], []), ([8], []), ([1, 5, 3, 1], [0, 1, 2, 3, 8, 12, 13, 14, 15]),
            ([1, 2], [12, 13, 14, 15, 20, 21, 22, 23]),
            (frozenset({1, 3, 5}), [0, 1, 2, 3, 8, 12, 13, 14, 15]),
        ]:
            with patch.object(torch, "arange", wraps=torch.arange) as calls:
                rows = local_ids(manager, blocks)
                self.assertEqual(rows.tolist(), expected)
                self.assertLessEqual(calls.call_count, 1)

    def test_block_rows_follow_persistent_slot_order(self):
        local_ids_for_blocks = _load_local_ids_for_blocks()
        manager = SimpleNamespace(
            device=torch.device("cpu"),
            block_to_gpu_slice={
                1: slice(4, 8),
                2: slice(0, 4),
            },
        )

        rows = local_ids_for_blocks(manager, [1, 2, 1, 99])

        torch.testing.assert_close(
            rows,
            torch.arange(8, dtype=torch.long),
            rtol=0,
            atol=0,
        )

    def test_gradient_rows_include_nonzero_and_nonfinite_components(self):
        _touched_component_rows = _load_touched_component_rows()

        gradient = {
            "xyz": torch.tensor(
                [[1.0, 0.0], [0.0, 0.0], [float("nan"), 0.0], [0.0, 0.0]]
            ),
            "opacity": torch.tensor([[0.0], [0.0], [0.0], [-2.0]]),
        }
        gradient_rows = _touched_component_rows(
            gradient, 4, torch.device("cpu")
        )
        torch.testing.assert_close(
            gradient_rows,
            torch.tensor([0, 2, 3], dtype=torch.long),
            rtol=0,
            atol=0,
        )

    def test_implicit_float_nonzero_matches_explicit_mask(self):
        touched = _load_touched_component_rows()
        for dtype in (torch.float64, torch.float32, torch.float16, torch.bfloat16, torch.uint8):
            for width in (1, 3, 4, 45):
                values = torch.zeros((width, 10), dtype=dtype).T
                if values.is_floating_point():
                    values[:7, 0] = torch.tensor([float("nan"), float("inf"), -float("inf"),
                                                 0., -0., torch.finfo(dtype).tiny, -1], dtype=dtype)
                else:
                    values[:2, 0] = 1
                expected = torch.any(values != 0, dim=1).nonzero().flatten()
                actual = touched({"x": values}, 10, torch.device("cpu"))
                self.assertTrue(torch.equal(actual, expected))

    def test_empty_owner_ignores_collective_sentinel_row(self):
        _touched_component_rows = _load_touched_component_rows()

        sentinel = {
            "opacity": torch.tensor([[float("nan")]]),
        }
        rows = _touched_component_rows(sentinel, 0, torch.device("cpu"))
        self.assertEqual(int(rows.numel()), 0)

    def test_nonempty_owner_rejects_wrong_component_shape(self):
        _touched_component_rows = _load_touched_component_rows()

        with self.assertRaisesRegex(RuntimeError, "invalid leading rows"):
            _touched_component_rows(
                {"xyz": torch.zeros((2, 3))},
                3,
                torch.device("cpu"),
            )

    def test_projection_cull_gradient_zero_stats_are_exact_and_row_grouped(self):
        mark_survivors, _ = _load_gradient_zero_helpers()
        mask = torch.zeros((4,), dtype=torch.bool)
        mark_survivors(
            mask,
            {
                "_tide_owner_projection_survivor_mask": torch.tensor(
                    [True, False, True, True]
                ),
            },
            active_count=4,
        )
        self.assertEqual(mask.tolist(), [True, False, True, True])

        components = {
            "xyz": torch.tensor([
                [0.0, 0.0, 0.0],
                [5.0, 5.0, 5.0],
                [1e-9, 0.0, 0.0],
                [1.0, 1.0, 1.0],
            ]),
            "opacity": torch.tensor([[0.0], [5.0], [0.0], [1.0]]),
            "scaling": torch.tensor([
                [0.0, 0.0, 0.0],
                [5.0, 5.0, 5.0],
                [0.0, 2.0, 0.0],
                [1.0, 1.0, 1.0],
            ]),
            "rotation": torch.tensor([
                [0.0, 0.0, 0.0, 0.0],
                [5.0, 5.0, 5.0, 5.0],
                [0.0, 0.0, 0.0, 3.0],
                [1.0, 1.0, 1.0, 1.0],
            ]),
            "features_dc": torch.tensor([
                [0.0, 0.0, 0.0],
                [5.0, 5.0, 5.0],
                [0.0, 0.0, 0.0],
                [1.0, 1.0, 1.0],
            ]),
            "features_rest": torch.stack([
                torch.zeros((15, 3)),
                torch.full((15, 3), 5.0),
                torch.cat([torch.ones(4), torch.zeros(41)]).reshape(15, 3),
                torch.ones((15, 3)),
            ]),
        }

        profile = _gradient_zero_stats(
            components,
            mask,
            prefix="projection_cull",
            active_sh_degree=3,
            near_zero_threshold=1e-8,
            sample_rows=2,
            chunk_rows=2,
            include_sample_count=True,
            include_active=False,
        )
        stats = profile["stats"]
        self.assertEqual(stats["projection_cull_unique_gaussians"], 3)
        self.assertEqual(stats["projection_cull_parameter_elements"], 177)
        self.assertEqual(stats["projection_cull_zero_gradient_elements"], 111)
        self.assertEqual(stats["projection_cull_nonfinite_gradient_elements"], 0)
        self.assertEqual(stats["projection_cull_all_zero_gradient_gaussians"], 1)
        self.assertEqual(stats["raw_sampled_gaussians"], 2)
        self.assertEqual(stats["projection_cull_xyz_zero_gradient_elements"], 5)
        self.assertEqual(stats["projection_cull_features_rest_zero_gradient_elements"], 86)
        self.assertEqual(stats["projection_cull_abs_le_1em10_gradient_elements"], 111)
        self.assertEqual(stats["projection_cull_abs_le_1em8_gradient_elements"], 112)
        self.assertEqual(stats["projection_cull_xyz_abs_le_1em8_gradient_elements"], 6)
        self.assertEqual(stats["projection_cull_zero_gradient_elements_0_gaussians"], 1)
        self.assertEqual(stats["projection_cull_zero_gradient_elements_52_gaussians"], 1)
        self.assertEqual(stats["projection_cull_zero_gradient_elements_59_gaussians"], 1)
        self.assertEqual(stats["projection_cull_near_zero_elements_0_gaussians"], 1)
        self.assertEqual(stats["projection_cull_near_zero_elements_53_gaussians"], 1)
        self.assertEqual(stats["projection_cull_near_zero_elements_59_gaussians"], 1)
        self.assertEqual(tuple(profile["sample_gradients"].shape), (2, 59))
        self.assertEqual(profile["sample_owner_rows"].tolist(), [0, 2])

    def test_empty_owner_tile_mask_ignores_collective_sentinel(self):
        _, merge_tile_survivors = _load_gradient_zero_helpers()
        survivors = torch.zeros((0,), dtype=torch.bool)
        counts = torch.zeros((5,), dtype=torch.long)

        merge_tile_survivors(
            survivors,
            counts,
            {
                "_tide_owner_tile_survivor_mask": torch.tensor([True]),
                "_tide_tile_mask_counts": torch.tensor([1, 1, 2, 2, 1]),
            },
            owner_active_rows=0,
            participation_rows=1,
            uses_sentinel=True,
        )

        self.assertEqual(int(survivors.numel()), 0)
        self.assertEqual(counts.tolist(), [0, 0, 0, 0, 0])

    def test_nonempty_owner_tile_mask_merges_rows_and_counts(self):
        _, merge_tile_survivors = _load_gradient_zero_helpers()
        survivors = torch.tensor([True, False, False])
        counts = torch.tensor([1, 1, 2, 1, 1], dtype=torch.long)

        merge_tile_survivors(
            survivors,
            counts,
            {
                "_tide_owner_tile_survivor_mask": torch.tensor(
                    [False, True, False]
                ),
                "_tide_tile_mask_counts": torch.tensor([3, 2, 5, 3, 2]),
            },
            owner_active_rows=3,
            participation_rows=3,
            uses_sentinel=False,
        )

        self.assertEqual(survivors.tolist(), [True, True, False])
        self.assertEqual(counts.tolist(), [4, 3, 7, 4, 3])

    def test_nonempty_owner_tile_mask_rejects_wrong_shape(self):
        _, merge_tile_survivors = _load_gradient_zero_helpers()
        with self.assertRaisesRegex(RuntimeError, "invalid shape"):
            merge_tile_survivors(
                torch.zeros((3,), dtype=torch.bool),
                torch.zeros((5,), dtype=torch.long),
                {
                    "_tide_owner_tile_survivor_mask": torch.tensor([True]),
                    "_tide_tile_mask_counts": torch.zeros((5,), dtype=torch.long),
                },
                owner_active_rows=3,
                participation_rows=3,
                uses_sentinel=False,
            )

    def test_projection_cull_gradient_zero_stats_handles_empty_owner(self):
        profile = _gradient_zero_stats(
            {},
            torch.zeros((0,), dtype=torch.bool),
            prefix="projection_cull",
            active_sh_degree=3,
            include_sample_count=True,
            include_active=False,
        )
        self.assertEqual(set(profile["stats"]), set(GRAD_ZERO_VALUE_FIELDS))
        self.assertEqual(sum(int(value) for value in profile["stats"].values()), 0)

    def test_projection_cull_gradient_sample_can_include_every_survivor(self):
        mask = torch.tensor([True, False, True])
        components = {
            name: torch.arange(3 * width, dtype=torch.float32).reshape(3, width)
            for name, width in {
                "xyz": 3,
                "opacity": 1,
                "scaling": 3,
                "rotation": 4,
                "features_dc": 3,
                "features_rest": 45,
            }.items()
        }

        profile = _gradient_zero_stats(
            components,
            mask,
            prefix="projection_cull",
            active_sh_degree=3,
            sample_rows=-1,
            include_sample_count=True,
            include_active=False,
        )

        self.assertEqual(profile["sample_owner_rows"].tolist(), [0, 2])
        self.assertEqual(tuple(profile["sample_gradients"].shape), (2, 59))


if __name__ == "__main__":
    unittest.main()
