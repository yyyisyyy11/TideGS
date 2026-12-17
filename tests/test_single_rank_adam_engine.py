import ast
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Tuple
import unittest
from unittest import mock

import torch


ENGINE_PATH = (
    Path(__file__).resolve().parents[1]
    / "strategies"
    / "tide_engine"
    / "engine.py"
)
RUNTIME_PATH = ENGINE_PATH.with_name("runtime.py")


def _source_tree(path=ENGINE_PATH):
    return ast.parse(path.read_text(encoding="utf-8"))


def _function_node(name, path=ENGINE_PATH):
    for node in _source_tree(path).body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name:
            return node
    raise AssertionError(f"Missing function {name}")


class SingleRankAdamEngineTest(unittest.TestCase):
    def test_next_resident_batch_uses_gradient_cameras(self):
        function = _function_node("resolve_next_resident_camera_ids", RUNTIME_PATH)
        schedule = mock.Mock(return_value=(None, SimpleNamespace(batch_indices=[11, 12, 11])))
        namespace = {
            "List": List, "Tuple": Tuple,
            "get_current_and_next_camera_batches": schedule,
        }
        exec(compile(ast.Module(body=[function], type_ignores=[]), str(RUNTIME_PATH), "exec"), namespace)
        result = namespace[function.name](
            training_schedule=[10, 11, 12], iteration=1,
            batch_size=3, schedule_ordering="trajectory",
        )
        self.assertEqual(result, ([11, 12, 11], [11, 12]))
        schedule.assert_called_once()

    def test_tile_filter_preserves_component_alignment_and_empty_batches(self):
        function = _function_node("_apply_tile_grad_filter")
        namespace = {"torch": torch, "Dict": Dict, "List": List, "Tuple": Tuple}
        exec(compile(ast.Module(body=[function], type_ignores=[]), str(ENGINE_PATH), "exec"), namespace)
        apply_filter = namespace[function.name]
        values = torch.arange(9, dtype=torch.float32).reshape(3, 3)
        inputs = dict(projection_local_ids=torch.tensor([2, 5, 9]),
                      projection_grad_components={"xyz": values})
        ids, components = apply_filter(**inputs, per_camera_tile_local_ids=[
            torch.tensor([9, 5]), torch.tensor([5]),
        ])
        torch.testing.assert_close(ids, torch.tensor([5, 9]))
        torch.testing.assert_close(components["xyz"], values[1:])
        ids, components = apply_filter(**inputs, per_camera_tile_local_ids=[])
        self.assertEqual(ids.numel(), 0)
        self.assertEqual(components["xyz"].shape, (0, 3))
        with self.assertRaisesRegex(RuntimeError, "outside projection rows"):
            apply_filter(**inputs, per_camera_tile_local_ids=[torch.tensor([6])])

    def test_single_rank_batch_metrics_include_nondefault_optimizer_rows(self):
        function = _function_node("clm_offload_train_one_batch")
        metrics_rows = [
            node
            for node in ast.walk(function)
            if isinstance(node, ast.Dict)
            and any(
                isinstance(key, ast.Constant)
                and key.value == "rank_gradient_active_blocks"
                for key in node.keys
            )
        ]
        self.assertEqual(len(metrics_rows), 1)
        keys = {
            key.value
            for key in metrics_rows[0].keys
            if isinstance(key, ast.Constant) and isinstance(key.value, str)
        }
        self.assertEqual(
            {
                "optimizer_algorithm",
                "optimizer_step",
                "owner_active_gaussians",
                "rank_gradient_active_blocks",
                "gradient_participation_rows",
                "optimizer_touched_rows",
                "updated_blocks",
            }.difference(keys),
            set(),
        )
        values = {
            key.value: value
            for key, value in zip(metrics_rows[0].keys, metrics_rows[0].values)
            if isinstance(key, ast.Constant) and isinstance(key.value, str)
        }
        for key in (
            "owner_active_gaussians",
            "gradient_participation_rows",
            "optimizer_touched_rows",
            "updated_blocks",
        ):
            self.assertFalse(
                isinstance(values[key], ast.Constant) and values[key].value == 0,
                f"{key} must come from live batch state",
            )
