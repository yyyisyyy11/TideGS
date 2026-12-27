"""Exercise the real Micro Pipeline engine/background adapter without CUDA/PyTorch."""

import ast
from pathlib import Path
from types import SimpleNamespace
import time
import unittest

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
ENGINE_PATH = ROOT / "strategies/tide_engine/distributed_engine.py"
BACKEND_PATH = ROOT / "strategies/tide_engine/gsplat_backend.py"


class FakeTensor:
    """Use array operations to preserve the adapter's tensor/value semantics."""

    def __init__(self, values):
        self.values = np.asarray(values, dtype=np.float32)
        self.shape = self.values.shape
        self.ndim = self.values.ndim

    def reshape(self, *shape):
        return FakeTensor(self.values.reshape(*shape))

    def expand(self, *shape):
        return FakeTensor(np.broadcast_to(self.values, shape))

    def contiguous(self):
        return FakeTensor(self.values.copy())

    def __getitem__(self, item):
        return FakeTensor(self.values[item])

    def transpose(self, first, second):
        return FakeTensor(self.values.swapaxes(first, second))


def stack(tensors, dim=0):
    return FakeTensor(np.stack([tensor.values for tensor in tensors], axis=dim))


class RenderProbe:
    """Record the external renderer boundary after all actual adapter logic."""

    def __init__(self):
        self.calls = []
        self.result = object()

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        return self.result


def load_functions(namespace, *, engine_source=None):
    """Compile complete production functions, including the nested Micro Pipeline submit."""
    engine = ast.parse(
        ENGINE_PATH.read_text(encoding="utf-8")
        if engine_source is None else engine_source
    )
    backend = ast.parse(BACKEND_PATH.read_text(encoding="utf-8"))
    micro_pipeline_submit = next(
        node for node in ast.walk(engine)
        if isinstance(node, ast.FunctionDef) and node.name == "_micro_pipeline_submit"
    )
    backend_functions = [
        node for node in backend.body
        if isinstance(node, ast.FunctionDef)
        and node.name in {"_stack_cameras", "distributed_rasterize", "distributed_rasterize_tensors"}
    ]
    for filename, functions in (
        (ENGINE_PATH, [node for node in engine.body if isinstance(node, ast.FunctionDef)
                       and node.name in {"_batch_render_inputs", "_transformed_leaves"}]
                      + [micro_pipeline_submit]),
        (BACKEND_PATH, backend_functions),
    ):
        module = ast.Module(body=[
            ast.ImportFrom(
                module="__future__",
                names=[ast.alias(name="annotations")],
                level=0,
            ),
            *functions,
        ], type_ignores=[])
        ast.fix_missing_locations(module)
        exec(compile(module, str(filename), "exec"), namespace)
    return namespace["_micro_pipeline_submit"], namespace["distributed_rasterize"]


def make_case(camera_count, background, *, missing_layout=False):
    cameras = [
        SimpleNamespace(
            world_view_transform=FakeTensor(np.eye(4) * (index + 1)),
            K=FakeTensor(np.eye(3) * (index + 1)),
        )
        for index in range(camera_count)
    ]
    micro_pipeline_probe, off_probe = RenderProbe(), RenderProbe()
    leaves = {"xyz": object(), "scaling": object(), "rotation": object(),
              "opacity": np.zeros((2, 1)), "features_dc": FakeTensor(np.zeros((2, 1, 3))),
              "features_rest": FakeTensor(np.zeros((2, 15, 3)))}
    gaussians = SimpleNamespace(active_sh_degree=2, scaling_activation=lambda x: x,
                                rotation_activation=lambda x: x, opacity_activation=lambda x: x)
    namespace = {
        "torch": SimpleNamespace(stack=stack, cat=lambda xs, dim: FakeTensor(
            np.concatenate([t.values for t in xs], axis=dim))),
        "microbatch": camera_count,
        "context": SimpleNamespace(micro_pipeline_native_runtime={"c1_camera_ids_only": True}),
        "batch_viewmats": stack([FakeTensor(np.zeros((4, 4)))] * camera_count +
                                [cam.world_view_transform.transpose(0, 1) for cam in cameras]),
        "batch_Ks": stack([FakeTensor(np.zeros((3, 3)))] * camera_count + [cam.K for cam in cameras]),
        "background": background,
        "gaussians": gaussians,
        "leaves": leaves,
        "debug_projection_input": lambda **kwargs: None,
        "micro_pipeline_layout": None if missing_layout else SimpleNamespace(
            microbatch_cameras=lambda index: ("global-viewmats", "global-Ks"),
            microbatch_centers=lambda index: ("centers", index),
            N_world=[32, 32],
            microbatch_C_world=[camera_count, camera_count],
        ),
        "micro_pipeline": SimpleNamespace(submit_projection=micro_pipeline_probe),
        "image_width": 12,
        "image_height": 8,
        "args": SimpleNamespace(radius_clip=0.25),
        "require_distributed_gsplat": lambda: SimpleNamespace(
            rasterization=off_probe
        ),
    }
    load_functions(namespace)
    namespace["sh_coefficients"], namespace["backgrounds"] = namespace["_batch_render_inputs"](
        leaves, background, camera_count)
    render_inputs = (*namespace["_transformed_leaves"](gaussians, leaves), namespace["sh_coefficients"])
    return namespace, cameras, micro_pipeline_probe, off_probe, render_inputs


class DistributedPipelineBackgroundTest(unittest.TestCase):
    def assert_background_matches_off(self, values):
        for camera_count in (1, 4):
            with self.subTest(camera_count=camera_count, values=values):
                background = None if values is None else FakeTensor(values)
                namespace, cameras, micro, off, render_inputs = make_case(
                    camera_count, background
                )
                submit, rasterize = namespace["_micro_pipeline_submit"], namespace["distributed_rasterize"]
                deadline = time.monotonic() + 60.0
                handle = submit(1, cameras, deadline=deadline)
                self.assertIs(handle, micro.result)
                self.assertEqual(micro.calls[0]["deadline"], deadline)
                self.assertFalse(micro.calls[0]["exchange_gaussian_ids"])
                self.assertEqual(micro.calls[0]["camera_centers"], ("centers", 1))
                rasterize(
                    means=namespace["leaves"]["xyz"],
                    scales=render_inputs[0],
                    quats=render_inputs[1],
                    opacities=render_inputs[2],
                    sh_coefficients=render_inputs[3],
                    cameras=cameras,
                    width=12,
                    height=8,
                    sh_degree=2,
                    background=background,
                    radius_clip=0.25,
                )
                self.assertEqual(len(micro.calls), 1)
                self.assertEqual(len(off.calls), 1)
                micro_pipeline_values, off_values = micro.calls[0], off.calls[0]
                if values is None:
                    self.assertIsNone(micro_pipeline_values["backgrounds"])
                    self.assertIsNone(off_values["backgrounds"])
                else:
                    expected = np.repeat([values], camera_count, axis=0)
                    self.assertEqual(micro_pipeline_values["backgrounds"].shape, (camera_count, 3))
                    np.testing.assert_array_equal(
                        micro_pipeline_values["backgrounds"].values,
                        off_values["backgrounds"].values,
                    )
                    np.testing.assert_allclose(
                        micro_pipeline_values["backgrounds"].values, expected
                    )
                    np.testing.assert_array_equal(background.values, values)
                for name in ("viewmats", "Ks"):
                    np.testing.assert_array_equal(
                        micro_pipeline_values[name].values, off_values[name].values
                    )
                for name in (
                    "means", "quats", "scales", "opacities", "colors",
                    "width", "height", "sh_degree", "radius_clip",
                ):
                    np.testing.assert_equal(micro_pipeline_values[name], off_values[name])
                submit(0, cameras, deadline=deadline)
                self.assertIs(micro.calls[1]["colors"], micro_pipeline_values["colors"])
                self.assertIs(micro.calls[1]["backgrounds"], micro_pipeline_values["backgrounds"])
                rasterize(**dict(
                    means=namespace["leaves"]["xyz"], scales=render_inputs[0], quats=render_inputs[1],
                    opacities=render_inputs[2], sh_coefficients=render_inputs[3], cameras=cameras,
                    width=12, height=8, sh_degree=2, background=namespace["backgrounds"],
                ))
                self.assertIs(off.calls[1]["backgrounds"], micro_pipeline_values["backgrounds"])

    def test_default_black_background_preserves_none(self):
        self.assert_background_matches_off(None)

    def test_white_background_matches_off(self):
        self.assert_background_matches_off([1.0, 1.0, 1.0])

    def test_custom_background_matches_off(self):
        self.assert_background_matches_off([0.125, 0.25, 0.75])

    def test_missing_layout_fails_before_renderer(self):
        namespace, cameras, micro, off, _ = make_case(
            4, None, missing_layout=True
        )
        submit = namespace["_micro_pipeline_submit"]
        with self.assertRaisesRegex(RuntimeError, "camera layout is not initialized"):
            submit(0, cameras, deadline=time.monotonic() + 60.0)
        self.assertEqual(micro.calls, [])
        self.assertEqual(off.calls, [])

    def test_shared_coefficients_allow_independent_backwards(self):
        try:
            import torch
        except ImportError:
            self.skipTest("requires PyTorch")
        ns = {"torch": torch}
        load_functions(ns)
        model = SimpleNamespace(scaling_activation=torch.exp,
                                rotation_activation=torch.nn.functional.normalize,
                                opacity_activation=torch.sigmoid)
        for device in (["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]):
            for n in (1, 7):
                rng = torch.Generator().manual_seed(102)
                source = {k: torch.randn(n, *shape, generator=rng).to(device) for k, shape in
                          dict(scaling=(3,), rotation=(4,), opacity=(1,), features_dc=(1, 3),
                               features_rest=(15, 3)).items()}
                if n == 1:
                    source["opacity"].fill_(-torch.inf)

                def gradients(shared):
                    leaves = {k: x.detach().requires_grad_() for k, x in source.items()}
                    for i, rows in enumerate(([0], [], [0, n - 1], [n - 1])):
                        if i == 0 or not shared:
                            sh, _ = ns["_batch_render_inputs"](leaves, None, 1)
                        inputs = (*ns["_transformed_leaves"](model, leaves), sh)
                        sum(t[rows].sin().sum() for t in inputs).backward()
                    return [leaf.grad for leaf in leaves.values()]

                for a, b in zip(gradients(False), gradients(True)):
                    self.assertTrue(torch.equal(a, b))


if __name__ == "__main__":
    unittest.main()
