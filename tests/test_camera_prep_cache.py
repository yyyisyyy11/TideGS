"""Exercise the actual preparation definitions without importing the training stack."""

import ast
from dataclasses import FrozenInstanceError, dataclass
import gc
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Optional
import unittest
from unittest.mock import Mock, patch
import weakref

import numpy as np

try:
    import torch
except ImportError:
    torch = None
HAS_TORCH = torch is not None
TRAIN_PATH = Path(__file__).resolve().parents[1] / "train_tidegs.py"


def load_preparation(backend):
    names = {"_CameraPrepEntry", "CameraPrepCache", "_prepare_camera_batch_on_gpu"}
    nodes = [node for node in ast.parse(TRAIN_PATH.read_text()).body
             if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name in names]
    namespace = {"__name__": __name__, "dataclass": dataclass,
                 "Optional": Optional, "torch": backend}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(TRAIN_PATH), "exec"), namespace)
    return SimpleNamespace(**{name: namespace[name] for name in names})


class FakeTensor:
    def __init__(self, values, dtype="float32", device="cpu", requires_grad=True):
        self.values = np.asarray(values, dtype=dtype)
        self.dtype = self.values.dtype
        self.device = SimpleNamespace(type=device)
        self.requires_grad = requires_grad
        self.cuda_calls = 0

    def detach(self):
        return FakeTensor(self.values, str(self.dtype), self.device.type, False)

    def cuda(self):
        self.cuda_calls += 1
        return FakeTensor(self.values.copy(), str(self.dtype), "cuda", self.requires_grad)

    def cpu(self):
        return FakeTensor(self.values, str(self.dtype), "cpu", self.requires_grad)

    def contiguous(self):
        return self

    def numpy(self):
        return self.values

    def transpose(self, a, b):
        return FakeTensor(self.values.swapaxes(a, b), str(self.dtype), self.device.type)

    def unsqueeze(self, dim):
        return FakeTensor(np.expand_dims(self.values, dim), str(self.dtype), self.device.type)


class Camera:
    def __init__(self, tensor, pose=0):
        self.tensor = tensor
        self.image_width, self.image_height = 64, 48
        self.FoVx, self.FoVy = 1.0, 0.8
        matrix = np.eye(4, dtype=np.float32)
        matrix[3, 0] = pose
        self.world_view_transform = tensor(matrix)
        self.full_proj_transform = tensor(matrix * 2)
        self.original_image_backup = tensor(np.zeros((3, 4, 4)))
        self.original_image = None
        self.create_k_on_gpu = Mock(side_effect=self._create_k)

    def _create_k(self):
        return self.tensor([[self.image_width / self.FoVx, 0, 0],
                            [0, self.image_height / self.FoVy, 0], [0, 0, 1]]).cuda()

    def update(self, dx, dy, dz):
        # Mutate both pose matrices in place, as an even stricter invalidation case.
        for matrix in (self.world_view_transform, self.full_proj_transform):
            if isinstance(matrix, FakeTensor):
                matrix.values[3, :3] += (dx, dy, dz)
            else:
                with torch.no_grad():
                    matrix[3, :3] += matrix.new_tensor([dx, dy, dz])


class CameraPrepCacheTest(unittest.TestCase):
    def setUp(self):
        self.tensor = lambda values, dtype="float32": FakeTensor(values, dtype)
        self.backend = SimpleNamespace(
            Tensor=FakeTensor, cuda=SimpleNamespace(current_device=lambda: 0),
            stack=Mock(side_effect=lambda tensors: FakeTensor(
                np.stack([t.values for t in tensors]), device="cuda")),
            inverse=Mock(side_effect=lambda batch: FakeTensor(
                np.linalg.inv(batch.values), device="cuda")),
            unbind=lambda batch, dim=0: tuple(FakeTensor(values, device="cuda")
                                             for values in batch.values),
        )
        self.install_preparation()

    def install_preparation(self):
        self.code = load_preparation(self.backend)
        self.cache = self.code.CameraPrepCache(namespace="train")
        self.prepare = self.code._prepare_camera_batch_on_gpu

    def camera(self, pose=0):
        return Camera(self.tensor, pose)

    def array(self, tensor):
        return tensor.detach().cpu().numpy()

    def test_micro_prep_omits_projection_upload_and_inverse_without_poisoning_cache(self):
        for _ in range(2):
            cam = self.camera(2)
            projection = cam.full_proj_transform
            self.prepare([cam], [5], self.cache, micro_only=True)
            self.assertIs(cam.full_proj_transform, projection)
            self.assertFalse(hasattr(cam, "camtoworlds"))
            self.assertIsNotNone(cam.K)
            self.assertIsNotNone(cam.original_image)
        self.assertEqual((self.cache.misses, self.cache.hits), (1, 1))
        self.backend.inverse.assert_not_called()
        full = self.camera(2)
        self.prepare([full], [5], self.cache)
        self.backend.inverse.assert_called_once()
        self.assertIsNotNone(full.camtoworlds)
        self.assertEqual(self.cache.misses, 2)

    def test_new_instances_hit_without_upload_inverse_or_intrinsics(self):
        first = self.camera(2)
        self.prepare([first], [7], self.cache)
        entry = next(iter(self.cache._entries.values()))
        second = self.camera(2)
        sources = [second.world_view_transform, second.full_proj_transform]
        with patch.object(type(sources[0]), "cuda", side_effect=AssertionError("matrix upload")):
            # The image upload is still mandatory and is independently mocked here.
            second.original_image_backup = SimpleNamespace(cuda=Mock(return_value=object()))
            self.backend.inverse.reset_mock()
            self.prepare([second], [7], self.cache)
        self.backend.inverse.assert_not_called()
        second.create_k_on_gpu.assert_not_called()
        second.original_image_backup.cuda.assert_called_once_with()
        for attr, field in (("world_view_transform", "world_view"),
                            ("full_proj_transform", "full_proj"), ("K", "K"),
                            ("camtoworlds", "camtoworlds")):
            self.assertIs(getattr(second, attr), getattr(entry, field))
            self.assertFalse(getattr(entry, field).requires_grad)
        self.assertEqual((second.uid, second.global_idx), (0, 7))
        self.assertEqual((self.cache.hits, self.cache.misses), (1, 1))
        with self.assertRaises(FrozenInstanceError):
            entry.K = None

    def test_in_place_update_invalidates_each_pose_matrix(self):
        camera = self.camera()
        old_key = self.cache.make_key(camera, 4, "cuda:0")
        self.prepare([camera], [4], self.cache)
        camera.update(1, 2, 3)
        self.assertNotEqual(old_key, self.cache.make_key(camera, 4, "cuda:0"))
        self.prepare([camera], [4], self.cache)
        self.assertEqual(self.backend.inverse.call_count, 2)
        self.assertEqual(camera.create_k_on_gpu.call_count, 2)
        for attr in ("world_view_transform", "full_proj_transform"):
            changed = self.camera()
            matrix = getattr(changed, attr)
            if isinstance(matrix, FakeTensor):
                matrix.values[0, 0] += 1
            else:
                with torch.no_grad():
                    matrix[0, 0] += 1
            self.assertNotEqual(old_key, self.cache.make_key(changed, 4, "cuda:0"))

    def test_intrinsics_dimensions_dtypes_device_and_namespace_isolation(self):
        base = self.camera()
        key = self.cache.make_key(base, 9, "cuda:0")
        self.prepare([base], [9], self.cache)
        variants = [("FoVx", 1.2), ("FoVy", 1.1), ("image_width", 65),
                    ("image_height", 49),
                    ("world_view_transform", self.tensor(np.eye(4), "float64")),
                    ("full_proj_transform", self.tensor(np.eye(4) * 2, "float64"))]
        for attr, value in variants:
            with self.subTest(attribute=attr):
                camera = self.camera()
                setattr(camera, attr, value)
                self.assertNotEqual(key, self.cache.make_key(camera, 9, "cuda:0"))
                self.prepare([camera], [9], self.cache)
                camera.create_k_on_gpu.assert_called_once_with()
        eval_cache = self.code.CameraPrepCache(namespace="eval")
        self.assertNotEqual(key, eval_cache.make_key(self.camera(), 9, "cuda:0"))
        camera = self.camera()
        self.prepare([camera], [9], eval_cache)
        camera.create_k_on_gpu.assert_called_once_with()
        self.assertNotEqual(key, self.cache.make_key(self.camera(), 9, "cuda:1"))
        self.assertNotEqual(key, self.cache.make_key(self.camera(), 10, "cuda:0"))

    def test_out_of_order_duplicates_and_mixed_hits_misses(self):
        self.prepare([self.camera(3), self.camera(1)], [3, 1], self.cache)
        self.backend.inverse.reset_mock()
        cameras = [self.camera(1), self.camera(5), self.camera(3), self.camera(5)]
        self.prepare(cameras, [1, 5, 3, 5], self.cache)
        self.backend.inverse.assert_called_once()
        batch = self.backend.inverse.call_args.args[0]
        self.assertEqual(self.array(batch).shape, (2, 4, 4))
        for uid, (camera, idx) in enumerate(zip(cameras, [1, 5, 3, 5])):
            self.assertEqual((camera.uid, camera.global_idx), (uid, idx))
            expected = np.eye(4)
            expected[0, 3] = -idx
            np.testing.assert_allclose(self.array(camera.camtoworlds)[0], expected)
            self.assertIsNotNone(camera.original_image)
        cameras[0].create_k_on_gpu.assert_not_called()
        cameras[2].create_k_on_gpu.assert_not_called()
        self.backend.inverse.reset_mock()
        self.prepare([self.camera(5), self.camera(5)], [5, 5], self.cache)
        self.backend.inverse.assert_not_called()

    def test_cache_does_not_retain_camera_or_images(self):
        camera = self.camera()
        self.prepare([camera], [1], self.cache)
        refs = [weakref.ref(value) for value in
                (camera, camera.original_image, camera.original_image_backup)]
        camera.original_image = None
        # Mock call histories are test-owned references, not cache references.
        self.backend.inverse.reset_mock()
        self.backend.stack.reset_mock()
        del camera
        gc.collect()
        self.assertTrue(all(ref() is None for ref in refs))
        self.assertEqual(len(self.cache._entries), 1)
        for entry in self.cache._entries.values():
            self.assertEqual(set(vars(entry)), {"world_view", "full_proj", "K", "camtoworlds"})

    def test_eviction_clear_and_zero_capacity(self):
        cache = self.code.CameraPrepCache(max_entries=1)
        first, second = self.camera(), self.camera(1)
        key = cache.make_key(first, 0, "cuda:0")
        self.prepare([first], [0], cache)
        self.prepare([second], [1], cache)
        self.assertEqual(len(cache._entries), 1)
        self.assertIsNone(cache.get(key))
        cache.clear()
        self.assertEqual((len(cache._entries), cache.hits, cache.misses), (0, 0, 0))
        cache = self.code.CameraPrepCache(max_entries=0)
        self.prepare([self.camera()], [0], cache)
        self.assertEqual(len(cache._entries), 0)

    def test_empty_mismatch_and_legacy_path(self):
        for cache in (None, self.cache):
            self.prepare([], [], cache)
            with self.assertRaisesRegex(RuntimeError, "Camera batch size mismatch"):
                self.prepare([self.camera()], [], cache)
        self.backend.inverse.assert_not_called()
        camera = self.camera(2)
        self.prepare([camera], [12])
        self.backend.inverse.assert_called_once()
        camera.create_k_on_gpu.assert_called_once_with()
        for attr in ("world_view_transform", "full_proj_transform", "K", "camtoworlds"):
            self.assertTrue(getattr(camera, attr).requires_grad)
        np.testing.assert_allclose(self.array(camera.camtoworlds)[0, 0, 3], -2)
        self.assertEqual((camera.uid, camera.global_idx), (0, 12))
        self.assertIsNotNone(camera.original_image)
        self.assertEqual((self.cache.hits, self.cache.misses), (0, 0))


@unittest.skipUnless(HAS_TORCH, "PyTorch is not installed")
class RealTorchCameraPrepCacheTest(CameraPrepCacheTest):
    """Run the same contracts with real tensor algebra; mock only CUDA transport."""

    def setUp(self):
        self.tensor = lambda values, dtype="float32": torch.tensor(
            np.asarray(values), dtype=getattr(torch, dtype), requires_grad=True)
        cuda_patch = patch.object(torch.Tensor, "cuda", lambda tensor: tensor.clone())
        cuda_patch.start()
        self.addCleanup(cuda_patch.stop)
        self.backend = SimpleNamespace(
            Tensor=torch.Tensor, cuda=SimpleNamespace(current_device=lambda: 0),
            stack=Mock(side_effect=torch.stack), inverse=Mock(side_effect=torch.inverse),
            unbind=torch.unbind,
        )
        self.install_preparation()


@unittest.skipUnless(HAS_TORCH, "PyTorch is not installed")
class PackedCameraMatricesTest(unittest.TestCase):
    def test_micro_pack_only_uploads_pose_and_k(self):
        from utils.camera_matrices import upload_matrices
        cams = [Camera(torch.tensor, p) for p in (1, 2)]
        for cam in cams:
            cam.intrinsics_values = lambda: np.eye(3, dtype=np.float32).tolist()
        widths = []
        with patch.object(torch.Tensor, "cuda", lambda t: widths.append(t.numel()) or t.clone()):
            upload_matrices(cams, micro_only=True)
        self.assertEqual(widths, [2 * (16 + 9)])

    def test_mixed_dtypes_and_noncontiguous_matrices(self):
        from utils.camera_matrices import upload_matrices

        cams = [Camera(torch.tensor, p) for p in (1, 2, 3)]
        for cam in cams:
            cam.intrinsics_values = lambda: [[2., 0., 1.], [0., 3., 1.], [0., 0., 1.]]
            cam.world_view_transform = cam.world_view_transform.t()
            cam.full_proj_transform = cam.full_proj_transform.double().t()
        expected = [(cam.world_view_transform.clone(), cam.full_proj_transform.clone(),
                     torch.tensor(cam.intrinsics_values())) for cam in cams]
        copied = []

        def transfer(tensor):
            copied.append((tensor.dtype, tensor.numel()))
            return tensor.clone()

        with patch.object(torch.Tensor, "cuda", transfer):
            upload_matrices(cams)
        self.assertCountEqual(copied, [(torch.float32, 3 * 25), (torch.float64, 3 * 16)])
        for cam, matrices in zip(cams, expected):
            for name, matrix in zip(("world_view_transform", "full_proj_transform", "K"), matrices):
                torch.testing.assert_close(getattr(cam, name), matrix, rtol=0, atol=0)
        cams[0].world_view_transform.zero_()
        torch.testing.assert_close(cams[1].world_view_transform, expected[1][0], rtol=0, atol=0)

    def test_packed_and_original_paths(self):
        module = ast.parse((TRAIN_PATH.parent/"scene/cameras.py").read_text())
        cls = next(n for n in module.body if isinstance(n, ast.ClassDef) and n.name == "Camera")
        nodes = [f for f in cls.body if isinstance(f, ast.FunctionDef) and f.name == "intrinsics_values"]
        ns = {"math": math}
        exec(compile(ast.Module(body=nodes, type_ignores=[]), "intrinsics", "exec"), ns)
        backend = load_preparation(torch)
        def camera(pose):
            cam = Camera(lambda v: torch.tensor(v, dtype=torch.float32), pose)
            cam.intrinsics_values = lambda: ns["intrinsics_values"](cam)
            cam.create_k_on_gpu = lambda: torch.tensor(cam.intrinsics_values()).cuda()
            return cam
        for device in (["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]):
            transfers = []
            upload = torch.Tensor.cuda
            def transfer(t):
                transfers.append(t.numel())
                return upload(t) if device == "cuda" else t.clone()
            packed, ref = backend.CameraPrepCache(), backend.CameraPrepCache()
            with patch.object(torch.Tensor, "cuda", transfer), \
                 patch.object(torch.cuda, "current_device", return_value=0), torch.no_grad():
                for ids, poses, misses in [([3, 2], [3, 2], 2), ([2, 2, 3], [2, 2, 3], 0),
                                            ([3, 2, 1], [9, 2, 1], 2), ([], [], 0)]:
                    a, b = [[camera(i) for i in poses] for _ in range(2)]
                    backend._prepare_camera_batch_on_gpu(a, ids, ref)
                    transfers.clear()
                    backend._prepare_camera_batch_on_gpu(b, ids, packed, batched_matrices=True)
                    self.assertEqual(transfers, ([41 * misses] if misses else []) + [48]*len(ids))
                    self.assertEqual((ref.hits, ref.misses), (packed.hits, packed.misses))
                    for old, new in zip(a, b):
                        self.assertEqual((old.uid,old.global_idx), (new.uid,new.global_idx))
                        for key in ("world_view_transform", "full_proj_transform", "K",
                                    "camtoworlds", "original_image"):
                            torch.testing.assert_close(getattr(old,key), getattr(new,key), rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
