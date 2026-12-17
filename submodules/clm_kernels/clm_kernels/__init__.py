from typing import NamedTuple
import torch.nn as nn
import torch
from clm_kernels._C import (
    set_signal,
    compute_cnt_h,
    extract_ffs,
    scatter_to_bit,
    send_shs2gpu_stream,
    send_shs2cpu_grad_buffer_stream,
    send_shs2gpu_stream_retention,
    send_shs2cpu_grad_buffer_stream_retention,
    fusedssim,
    fusedssim_backward,
    selective_adam_update,
    compute_sh_bwd_inplace,
    tile_contribution_mask as _tile_contribution_mask,
)
from typing import Optional

allowed_padding = ["same", "valid"]


class FusedSSIMMap(torch.autograd.Function):
    @classmethod
    def apply(cls, C1, C2, img1, img2, padding="same", train=True):
        # Capture caller grad mode before Function.apply disables it in forward.
        train = bool(train and torch.is_grad_enabled())
        return super().apply(C1, C2, img1, img2, padding, train)

    @staticmethod
    def forward(ctx, C1, C2, img1, img2, padding="same", train=True):
        # apply already captured the caller's grad mode; only evaluate the flag
        # here with grad enabled, without recording the forward computation.
        with torch.enable_grad():
            need_grad = bool(train and torch.is_grad_enabled() and (img1.requires_grad or img2.requires_grad))
        ssim_map, dm_dmu1, dm_dsigma1_sq, dm_dsigma12 = fusedssim(
            C1, C2, img1, img2, need_grad
        )

        if padding == "valid":
            ssim_map = ssim_map[:, :, 5:-5, 5:-5]

        ctx.need_grad = need_grad
        if need_grad:
            ctx.save_for_backward(img1.detach(), img2.detach(), dm_dmu1, dm_dsigma1_sq, dm_dsigma12)
        ctx.C1 = C1
        ctx.C2 = C2
        ctx.padding = padding

        return ssim_map

    @staticmethod
    def backward(ctx, opt_grad):
        if not ctx.need_grad:
            return None, None, None, None, None, None
        img1, img2, dm_dmu1, dm_dsigma1_sq, dm_dsigma12 = ctx.saved_tensors
        C1, C2, padding = ctx.C1, ctx.C2, ctx.padding
        dL_dmap = opt_grad
        if padding == "valid":
            dL_dmap = torch.zeros_like(img1)
            dL_dmap[:, :, 5:-5, 5:-5] = opt_grad
        grad = fusedssim_backward(
            C1, C2, img1, img2, dL_dmap, dm_dmu1, dm_dsigma1_sq, dm_dsigma12
        )
        return None, None, grad, None, None, None


def fused_ssim(img1, img2, padding="same", train=True):
    C1 = 0.01**2
    C2 = 0.03**2

    assert padding in allowed_padding

    map = FusedSSIMMap.apply(C1, C2, img1, img2, padding, train)
    return map.mean()


@torch.no_grad()
def spherical_harmonics_bwd_inplace(
    degrees_to_use: int,
    dirs: torch.Tensor,
    coeffs: torch.Tensor,
    v_coeffs: torch.Tensor,
    v_colors: torch.Tensor,
    masks: Optional[torch.Tensor] = None,
) -> torch.Tensor:

    num_bases = coeffs.shape[-2]
    v_dirs = compute_sh_bwd_inplace(
        num_bases,
        degrees_to_use,
        dirs,
        coeffs,
        v_coeffs,
        masks,
        v_colors,
        True,
    )
    return v_dirs


@torch.no_grad()
def tile_contribution_mask(
    means2d: torch.Tensor,
    conics: torch.Tensor,
    opacities: torch.Tensor,
    radii: torch.Tensor,
    image_width: int,
    image_height: int,
    tile_size: int = 16,
    alpha_threshold: float = 1.0 / 255.0,
):
    """Return per-projection keep and tile-count tensors."""

    projection_shape = means2d.shape[:-1]
    keep, candidates, contributing = _tile_contribution_mask(
        means2d.contiguous(),
        conics.contiguous(),
        opacities.contiguous(),
        radii.contiguous(),
        int(image_width),
        int(image_height),
        int(tile_size),
        float(alpha_threshold),
    )
    return tuple(value.reshape(projection_shape) for value in (
        keep,
        candidates,
        contributing,
    ))


__all__ = [
    "set_signal",
    "compute_cnt_h",
    "extract_ffs",
    "scatter_to_bit",
    "send_shs2gpu_stream",
    "send_shs2cpu_grad_buffer_stream",
    "send_shs2gpu_stream_retention",
    "send_shs2cpu_grad_buffer_stream_retention",
    "fused_ssim",
    "selective_adam_update",
    "spherical_harmonics_bwd_inplace",
    "tile_contribution_mask",
]
