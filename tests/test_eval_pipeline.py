"""Evaluation fast paths must retain per-view identity, metrics and depth order."""
import sys
from threading import Event, get_ident
from types import SimpleNamespace
import unittest
from unittest import mock

import torch

from strategies import base_engine as engine
from tools.eval_pipeline import prefetch_one, score_views
from utils.loss_utils import ssim


class InputPipelineTest(unittest.TestCase):
    def test_only_one_read_ahead_and_errors_appear_at_the_right_view(self):
        lookahead = Event()
        calls = []

        def load(index):
            calls.append(index)
            if index == 7:
                lookahead.set()
                raise OSError("bad frame")
            return index

        with prefetch_one([5, 7, 9], load) as stream:
            self.assertEqual(next(stream), 5)
            self.assertTrue(lookahead.wait(timeout=5))
            self.assertEqual(calls, [5, 7])
            with self.assertRaisesRegex(OSError, "bad frame"):
                next(stream)
        self.assertEqual(calls, [5, 7])

    def test_disabled_and_empty(self):
        with prefetch_one([], self.fail) as stream:
            self.assertEqual(list(stream), [])
        with prefetch_one([1], lambda _: get_ident(), enabled=False) as stream:
            self.assertEqual(list(stream), [get_ident()])

    @torch.no_grad()
    def test_per_image_metrics_preserve_order_and_tail(self):
        generator = torch.Generator().manual_seed(13)
        images = torch.rand(5, 3, 17, 21, generator=generator)
        views = [(i, x, x * i / 4) for i, x in enumerate(images)]
        reference = [(float((x-y).square().mean()), float(ssim(x[None], y[None])),
                      float((x-y).abs().mean())) for _, x, y in views]
        for batch in (1, 2, 5):
            metric = mock.Mock(side_effect=lambda x, y: (x-y).abs().mean((1, 2, 3), keepdim=True))
            results = list(score_views(views, batch, ssim, metric))
            self.assertEqual([row[0] for row in results], list(range(5)))
            self.assertEqual(metric.call_count, (5 + batch - 1) // batch)
            torch.testing.assert_close(torch.tensor([r[3:] for r in results]), torch.tensor(reference),
                                       atol=0 if batch == 1 else 2e-6, rtol=0)
            self.assertEqual(results[-1][3], 0.0)
        self.assertIsNone(next(score_views(views, 1, ssim, None))[-1])
        with self.assertRaisesRegex(ValueError, "metric batch"):
            list(score_views(views, 0, ssim, None))
        with self.assertRaisesRegex(ValueError, "shapes differ"):
            list(score_views([(0, images[0], images[0, :1])], 1, ssim, None))


def camera(device="cpu"):
    eye = torch.eye(4, device=device)
    K = torch.tensor([[32., 0., 16.], [0., 32., 16.], [0., 0., 1.]], device=device)
    return SimpleNamespace(image_width=32, image_height=32, create_k_on_gpu=lambda: K,
                           world_view_transform=eye,
                           FoVx=0.9272952180016122, FoVy=0.9272952180016122)


@mock.patch.object(engine.utils, "get_img_width", return_value=32)
@mock.patch.object(engine.utils, "get_img_height", return_value=32)
@mock.patch.object(engine.utils, "get_args", return_value=SimpleNamespace(
    radius_clip=0.0, projection_max_cameras_per_chunk=2))
class ProjectionTest(unittest.TestCase):
    def test_chunking_empty_views_and_no_dense_reprojection(self, *_):
        def packed(**kwargs):
            self.assertTrue(kwargs["packed"])
            cams = torch.tensor([0, 0]) if len(kwargs["Ks"]) == 2 else torch.tensor([0])
            n = len(cams)
            ids = torch.tensor([2, 0])[:n]
            return (None, cams, ids, torch.ones(n, 2, dtype=torch.int32), torch.ones(n, 2),
                    ids.float() + 1, torch.ones(n, 3), None)

        splat = mock.Mock()
        splat.fully_fused_projection.side_effect = packed
        splat.spherical_harmonics.return_value = torch.zeros(1, 2, 3)
        splat.isect_tiles.return_value = (None, None, None)
        splat.rasterize_to_pixels.return_value = (torch.ones(1, 32, 32, 3), None)
        xyz = torch.rand(3, 3)
        with mock.patch.dict(sys.modules, {"gsplat": splat}):
            projections = engine.calculate_filters([camera()] * 3, xyz, None, xyz, None,
                                                   return_projection=True)
            self.assertEqual([ids.tolist() for ids, _ in projections], [[2, 0], [], [2]])
            ids, projected = projections[0]
            self.assertEqual(projected[2].tolist(), [[3., 1.]])
            self.assertEqual(projections[1][1][1].shape, (1, 0, 2))
            image, _, _ = engine.pipeline_forward_one_step(
                torch.ones(2, 1), None, None, xyz[ids], torch.ones(2, 16, 3),
                camera(), None, SimpleNamespace(active_sh_degree=3), None, None,
                eval=True, eval_projection=projected)
            self.assertEqual(image.shape, (3, 32, 32))
            self.assertEqual(splat.fully_fused_projection.call_count, 2)
            self.assertIs(splat.isect_tiles.call_args.kwargs["depths"], projected[2])
            self.assertIs(splat.rasterize_to_pixels.call_args.kwargs["conics"], projected[3])
            wrong = camera()
            wrong.image_width = 31
            with self.assertRaisesRegex(ValueError, "matching camera"):
                engine.calculate_filters([wrong], xyz, None, xyz, None, return_projection=True)

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA and gsplat")
    @torch.no_grad()
    def test_packed_render_matches_original_cuda(self, *_):
        cam = camera("cuda")
        xyz = torch.tensor([[0., 0., 2.], [0., 0., -1.], [.1, .05, 2.5]], device="cuda")
        scales = torch.full_like(xyz, 0.08)
        rotation = torch.tensor([[1., 0., 0., 0.]], device="cuda").repeat(len(xyz), 1)
        filters, _, _ = engine.calculate_filters([cam], xyz, None, scales, rotation)
        (ids, projected), = engine.calculate_filters([cam], xyz, None, scales, rotation, return_projection=True)
        self.assertEqual(ids.tolist(), [0, 2])
        torch.testing.assert_close(ids, filters[0])
        args = (torch.full((2, 1), .7, device="cuda"), scales[ids], rotation[ids], xyz[ids],
                torch.ones(2, 16, 3, device="cuda"), cam, None, SimpleNamespace(active_sh_degree=0), None, None)
        original = engine.pipeline_forward_one_step(*args, eval=True)
        optimized = engine.pipeline_forward_one_step(*args, eval=True, eval_projection=projected)
        for actual, expected in zip(optimized, original):
            torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-6)
