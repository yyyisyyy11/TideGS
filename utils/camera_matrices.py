"""Pack only the pose and intrinsic matrices missing in the training cache."""
from collections import defaultdict

import torch


def upload_matrices(cameras, *, micro_only=False):
    groups = defaultdict(list)
    intrinsics = torch.tensor([cam.intrinsics_values() for cam in cameras], device="cpu")
    for cam, k in zip(cameras, intrinsics.unbind()):
        matrices = [("world_view_transform", cam.world_view_transform), ("K", k)]
        if not micro_only:
            matrices.append(("full_proj_transform", cam.full_proj_transform))
        for name, value in matrices:
            if value.device.type == "cpu":
                groups[value.dtype].append((cam, name, value))
            else:
                # A reused camera can already own GPU matrices after a pose update.
                setattr(cam, name, value.cuda())
    for group in groups.values():
        flat = torch.cat([matrix.reshape(-1) for _, _, matrix in group]).cuda()
        slices = flat.split([matrix.numel() for _, _, matrix in group])
        for (cam, name, original), view in zip(group, slices):
            setattr(cam, name, view.view(original.shape))
