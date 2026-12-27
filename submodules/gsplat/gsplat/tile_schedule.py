"""Optional TideGS tile-order diagnostics.

The Python path computes a deterministic heavy-first permutation.  The
patched rasterizer kernel consumes it as a block-to-tile mapping while
preserving the original depth order inside each tile.
"""

from __future__ import annotations

import torch


def tile_pair_counts(offsets: torch.Tensor, n_isects: int) -> torch.Tensor:
    """Return projection-pair counts for each tile."""

    if offsets.ndim < 2:
        raise ValueError("tile offsets must have at least two dimensions")
    flat = offsets.reshape(-1, offsets.shape[-2] * offsets.shape[-1])
    next_offsets = torch.empty_like(flat)
    if flat.shape[1] > 1:
        next_offsets[:, :-1] = flat[:, 1:]
    if flat.shape[0] > 1:
        next_offsets[:-1, -1] = flat[1:, 0]
    # Scalar assignment may stage a CPU scalar and synchronize during CUDA
    # graph capture. fill_ launches a device operation on the current stream.
    next_offsets[-1, -1].fill_(int(n_isects))
    counts = (next_offsets - flat).clamp_min(0)
    return counts.reshape(*offsets.shape)


def tile_pair_schedule(offsets: torch.Tensor, n_isects: int):
    """Return per-tile pair counts and stable descending-cost tile order."""

    counts = tile_pair_counts(offsets, n_isects)
    flat_counts = counts.reshape(-1, counts.shape[-2] * counts.shape[-1])
    try:
        order = torch.argsort(-flat_counts, dim=1, stable=True)
    except TypeError:
        # Older torch versions do not expose stable=.  The secondary tile id
        # keeps the fallback deterministic for equal costs.
        ids = torch.arange(
            flat_counts.shape[1], device=counts.device, dtype=torch.int64
        )
        score = (
            -flat_counts.to(dtype=torch.int64) * (flat_counts.shape[1] + 1)
            + ids
        )
        order = torch.argsort(score, dim=1)
    return counts, order.reshape(*offsets.shape[:-2], -1)


__all__ = ["tile_pair_counts", "tile_pair_schedule"]
