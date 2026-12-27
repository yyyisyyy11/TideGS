"""Version-gated gsplat entry points used by the distributed TideGS path."""

from __future__ import annotations

import importlib
import inspect
import sys
from functools import lru_cache
from typing import Dict, Iterable, Tuple

import torch


MIN_DISTRIBUTED_GSPLAT = (1, 5, 3)
PACKED_DISTRIBUTED_FIX = "image_ids = camera_ids"
PROJECTION_TIMING_FIX = "_tide_projection_events"
OWNER_PROJECTION_SURVIVOR_FIX = "_tide_owner_projection_survivor_mask"
TILE_CONTRIBUTION_FIXES = (
    "_tide_owner_tile_survivor_mask",
    "_tide_tile_contribution_mask",
    "_tide_original_projection_radii",
    "_tide_radius_mask",
)
TILE_SCHEDULE_MODES = ("off", "heavy_first")
PARTIAL_GRADIENT_FIX = "_tide_begin_partial_gradient_metrics"
PARTIAL_GRADIENT_CONTEXT = "_tide_partial_gradient_context"

# Strong references prevent identity reuse and support unhashable test doubles.
_distributed_gsplat_state = None
_rasterization_source_cache = None


def _rasterization_source_state(rasterization_fn):
    global _rasterization_source_cache
    cached = _rasterization_source_cache
    if cached is not None and rasterization_fn is cached[0]:
        return cached[1]
    try:
        source = inspect.getsource(rasterization_fn)
    except (OSError, TypeError) as exc:
        source = exc
    _rasterization_source_cache = (rasterization_fn, source)
    return source


def _version_tuple(value: str) -> Tuple[int, ...]:
    parts = []
    for token in str(value).split("."):
        digits = "".join(character for character in token if character.isdigit())
        if not digits:
            break
        parts.append(int(digits))
    return tuple(parts)


def _require_packed_distributed_fix(gsplat, version: Tuple[int, ...]) -> None:
    if version[:3] != (1, 5, 3):
        return
    source = _rasterization_source_state(gsplat.rasterization)
    if isinstance(source, (OSError, TypeError)):
        return
    if PACKED_DISTRIBUTED_FIX not in source:
        raise RuntimeError(
            "gsplat 1.5.3 has an unsafe packed distributed rasterization path. "
            "Run `python tools/patch_gsplat_distributed_packed.py` in the TideGS "
            "environment before launching distributed training."
        )


def _require_projection_timing_fix(gsplat) -> None:
    source = _rasterization_source_state(gsplat.rasterization)
    if isinstance(source, (OSError, TypeError)):
        raise RuntimeError(
            "Detailed TideGS metrics require inspectable gsplat rasterization source"
        ) from source
    if PROJECTION_TIMING_FIX not in source:
        raise RuntimeError(
            "Detailed TideGS metrics require the gsplat projection timing patch. "
            "Run `python tools/patch_gsplat_distributed_packed.py` in the TideGS "
            "environment before launching training."
        )


def _require_owner_projection_survivor_fix(gsplat) -> None:
    source = _rasterization_source_state(gsplat.rasterization)
    if isinstance(source, (OSError, TypeError)):
        raise RuntimeError(
            "Gradient-zero profiling requires inspectable gsplat rasterization source"
        ) from source
    if OWNER_PROJECTION_SURVIVOR_FIX not in source:
        raise RuntimeError(
            "Gradient-zero profiling requires the gsplat owner-survivor patch. "
            "Run `python tools/patch_gsplat_distributed_packed.py` in the TideGS "
            "environment before launching training."
        )


def _require_tile_contribution_fix(gsplat) -> None:
    source = _rasterization_source_state(gsplat.rasterization)
    if isinstance(source, (OSError, TypeError)):
        raise RuntimeError(
            "Tile-contribution masking requires inspectable gsplat rasterization source"
        ) from source
    if any(marker not in source for marker in TILE_CONTRIBUTION_FIXES):
        raise RuntimeError(
            "Tile-contribution masking requires the gsplat tile-mask patch. "
            "Run `python tools/patch_gsplat_distributed_packed.py` in the TideGS "
            "environment before launching training."
        )


def _require_partial_gradient_fix(gsplat) -> None:
    source = _rasterization_source_state(gsplat.rasterization)
    if isinstance(source, (OSError, TypeError)):
        raise RuntimeError(
            "Partial-gradient metrics require inspectable gsplat rasterization source"
        ) from source
    if PARTIAL_GRADIENT_FIX not in source or PARTIAL_GRADIENT_CONTEXT not in source:
        raise RuntimeError(
            "Partial-gradient metrics require the gsplat receive-side hook patch. "
            "Run `python tools/patch_gsplat_distributed_packed.py` in the TideGS "
            "environment before launching training."
        )


def begin_partial_gradient_metrics(
    *,
    means2d: torch.Tensor,
    depths: torch.Tensor,
    conics: torch.Tensor,
    opacity: torch.Tensor,
    features: torch.Tensor,
    valid_mask: torch.Tensor | None = None,
) -> Dict[str, object]:
    """Register receive-side row hooks without retaining gradient tensors.

    The tensors passed by the patched gsplat function are the five projected
    record buffers exchanged by distributed packed rendering.  A single
    boolean vector records whether any receive-side field has a non-zero row
    gradient.  ``valid_mask`` is derived from post-projection radii and removes
    padding/sentinel records from the denominator.
    """

    tensors = {
        "means2d": means2d,
        "depths": depths,
        "conics": conics,
        "opacity": opacity,
        "features": features,
    }
    first = next((value for value in tensors.values() if torch.is_tensor(value)), None)
    if first is None or first.ndim == 0:
        raise RuntimeError("gsplat receive-side partial-gradient tensors are invalid")
    rows = int(first.shape[0])
    for name, value in tensors.items():
        if not torch.is_tensor(value) or value.ndim == 0 or int(value.shape[0]) != rows:
            raise RuntimeError(
                "gsplat receive-side partial-gradient tensor shape mismatch: "
                f"{name}={getattr(value, 'shape', None)}, rows={rows}"
            )

    valid = torch.ones((rows,), dtype=torch.bool, device=first.device)
    for value in tensors.values():
        valid &= torch.isfinite(value.reshape(rows, -1)).all(dim=1)
    if valid_mask is None:
        # Keep the fallback useful for direct callers that do not have radii.
        # The patched gsplat path always supplies a radii-derived mask.
        opacity_flat = opacity.reshape(rows, -1)
        valid &= opacity_flat.abs().sum(dim=1) != 0
    else:
        if (
            not torch.is_tensor(valid_mask)
            or valid_mask.ndim == 0
            or int(valid_mask.shape[0]) != rows
        ):
            raise RuntimeError(
                "gsplat receive-side partial-gradient validity mask shape mismatch: "
                f"mask={getattr(valid_mask, 'shape', None)}, rows={rows}"
            )
        valid &= valid_mask.to(device=first.device, dtype=torch.bool).reshape(
            rows, -1
        ).all(dim=1)
    valid = valid.detach()
    nonzero_rows = torch.zeros((rows,), dtype=torch.bool, device=first.device)
    registered = 0
    context: Dict[str, object] = {
        "valid_rows": valid,
        "nonzero_rows": nonzero_rows,
        "registered": 0,
        "consumed": False,
    }

    def hook(gradient):
        if gradient is None:
            return gradient
        dense = gradient.to_dense() if gradient.is_sparse else gradient
        if dense.ndim == 0 or int(dense.shape[0]) != rows:
            raise RuntimeError(
                "gsplat receive-side partial-gradient hook returned an invalid "
                f"shape: {tuple(dense.shape)} for rows={rows}"
            )
        row_nonzero = torch.any(dense.reshape(rows, -1) != 0, dim=1)
        nonzero_rows.logical_or_(row_nonzero)
        return gradient

    for value in tensors.values():
        if value.requires_grad:
            value.register_hook(hook)
            registered += 1
    if registered == 0:
        raise RuntimeError(
            "gsplat receive-side partial-gradient tensors do not require gradients"
        )
    context["registered"] = registered
    return context


def consume_partial_gradient_metrics(meta) -> Tuple[int, int]:
    """Read and release one rasterization's receive-side row counters."""

    if not isinstance(meta, dict):
        raise RuntimeError("gsplat did not return rasterization metadata")
    context = meta.get(PARTIAL_GRADIENT_CONTEXT)
    if not isinstance(context, dict):
        raise RuntimeError(
            "gsplat did not return the receive-side partial-gradient context"
        )
    if bool(context.get("consumed", False)):
        raise RuntimeError("receive-side partial-gradient context was consumed twice")
    valid = context.get("valid_rows")
    nonzero = context.get("nonzero_rows")
    if (
        not torch.is_tensor(valid)
        or valid.dtype != torch.bool
        or not torch.is_tensor(nonzero)
        or nonzero.dtype != torch.bool
        or valid.shape != nonzero.shape
    ):
        raise RuntimeError("invalid gsplat partial-gradient counter tensors")
    # .item() synchronizes the stream after all backward hooks have run.
    total = int(valid.sum().item())
    all_zero = int((valid & ~nonzero).sum().item())
    if all_zero > total:
        raise RuntimeError(
            f"invalid partial-gradient counters: all_zero={all_zero} total={total}"
        )
    context["consumed"] = True
    return total, all_zero


def require_distributed_gsplat():
    global _distributed_gsplat_state
    gsplat = sys.modules.get("gsplat") or importlib.import_module("gsplat")
    rasterization = getattr(gsplat, "rasterization", None)
    raw_version = getattr(gsplat, "__version__", "0")
    cached = _distributed_gsplat_state
    if (
        cached is not None
        and gsplat is cached[0]
        and rasterization is cached[1]
        and raw_version == cached[2]
    ):
        return gsplat

    version = _version_tuple(raw_version)
    if version < MIN_DISTRIBUTED_GSPLAT:
        expected = ".".join(str(value) for value in MIN_DISTRIBUTED_GSPLAT)
        raise RuntimeError(
            f"Distributed TideGS requires gsplat>={expected}; found "
            f"{getattr(gsplat, '__version__', 'unknown')} at {getattr(gsplat, '__file__', 'unknown')}"
        )
    signature = inspect.signature(rasterization)
    if "distributed" not in signature.parameters:
        raise RuntimeError("Installed gsplat.rasterization has no distributed parameter")
    _require_packed_distributed_fix(gsplat, version)
    _distributed_gsplat_state = (gsplat, rasterization, raw_version)
    return gsplat


def _clear_distributed_gsplat_cache():
    global _distributed_gsplat_state, _rasterization_source_cache
    _distributed_gsplat_state = None
    _rasterization_source_cache = None


require_distributed_gsplat.cache_clear = _clear_distributed_gsplat_cache


@lru_cache(maxsize=1)
def require_gsplat_cuda_backend():
    """Load or JIT-build gsplat's CUDA extension in the current process."""
    require_distributed_gsplat()
    from gsplat.cuda._backend import _C

    if _C is None:
        raise RuntimeError("gsplat CUDA backend is unavailable")
    return _C


@lru_cache(maxsize=2)
def supports_fixed_shape_cuda_graph(pipeline_mode: str = "off") -> bool:
    """Check the local pixel boundary, never assume packed projection is capturable."""
    try:
        backend = require_gsplat_cuda_backend()
        if not all(callable(getattr(backend, "rasterize_to_pixels_3dgs_" + stage, None))
                   for stage in ("fwd", "bwd")):
            return False
        if pipeline_mode == "micro":
            from gsplat.distributed_pipeline import DistributedRasterizationHandle as Handle
            return (
                "tide_pixel_fn" in inspect.signature(Handle.wait_and_render).parameters
                and "pixel_gradients" in inspect.signature(Handle.intermediate_backward).parameters
            )
        return "tide_pixel_fn" in inspect.signature(require_distributed_gsplat().rasterization).parameters
    except (ImportError, RuntimeError, AttributeError, TypeError, ValueError):
        return False


def prepare_distributed_gsplat(
    context,
    *,
    enable_timing: bool = False,
    enable_grad_zero_metrics: bool = False,
    enable_partial_grad_metrics: bool = False,
    tile_contribution_mode: str = "off",
    tile_alpha_threshold: float = 1.0 / 255.0,
    tile_schedule: str = "heavy_first",
) -> None:
    """Serialize first-time CUDA extension setup across local ranks."""
    gsplat = require_distributed_gsplat()
    torch._tide_gsplat_detailed_metrics = bool(enable_timing)
    torch._tide_gsplat_grad_zero_metrics = bool(enable_grad_zero_metrics)
    torch._tide_partial_grad_metrics = bool(enable_partial_grad_metrics)
    torch._tide_partial_grad_metrics_sample = False
    torch._tide_begin_partial_gradient_metrics = begin_partial_gradient_metrics
    tile_contribution_mode = str(tile_contribution_mode).lower()
    tile_schedule = str(tile_schedule).lower()
    if tile_schedule not in TILE_SCHEDULE_MODES:
        raise ValueError(
            f"tile_schedule must be one of {TILE_SCHEDULE_MODES}; got {tile_schedule!r}"
        )
    torch._tide_tile_contribution_mode = tile_contribution_mode
    torch._tide_tile_alpha_threshold = float(tile_alpha_threshold)
    # The patched pinned gsplat kernels consume this policy when building a
    # stable tile permutation.  ``off`` keeps the original launch order.
    torch._tide_tile_schedule = tile_schedule
    if tile_contribution_mode != "off":
        from clm_kernels import tile_contribution_mask

        torch._tide_tile_contribution_mask = tile_contribution_mask
    if enable_timing:
        _require_projection_timing_fix(gsplat)
    if enable_grad_zero_metrics:
        _require_owner_projection_survivor_fix(gsplat)
    if enable_partial_grad_metrics:
        _require_partial_gradient_fix(gsplat)
    if tile_contribution_mode != "off":
        _require_tile_contribution_fix(gsplat)
    for loader_rank in range(context.world_size):
        error = None
        if context.rank == loader_rank:
            try:
                backend = require_gsplat_cuda_backend()
                if (
                    tile_schedule == "heavy_first"
                    and int(getattr(backend, "TIDE_TILE_SCHEDULE_ABI_VERSION", 0)) < 1
                ):
                    raise RuntimeError(
                        "heavy_first tile scheduling requires rebuilding the "
                        "pinned gsplat CUDA extension. To use the old extension, "
                        "pass --tide_tile_schedule off."
                    )
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
        error = context.broadcast_object(error, src=loader_rank)
        if error is not None:
            raise RuntimeError(
                f"gsplat CUDA backend setup failed on rank {loader_rank}: {error}"
            )


def projection_elapsed_ms(meta) -> float:
    events = meta.get(PROJECTION_TIMING_FIX) if isinstance(meta, dict) else None
    if events is None:
        return 0.0
    if not isinstance(events, (tuple, list)) or len(events) != 2:
        raise RuntimeError("gsplat returned an invalid TideGS projection event pair")
    start_event, end_event = events
    end_event.synchronize()
    elapsed_ms = float(start_event.elapsed_time(end_event))
    if elapsed_ms < 0.0:
        raise RuntimeError(f"gsplat returned negative projection time: {elapsed_ms}")
    return elapsed_ms


def _stack_cameras(cameras: Iterable[object]):
    cameras = list(cameras)
    if not cameras:
        raise ValueError("Distributed rasterization requires at least one local camera")
    viewmats = torch.stack(
        [camera.world_view_transform.transpose(0, 1) for camera in cameras], dim=0
    )
    intrinsics = torch.stack([camera.K for camera in cameras], dim=0)
    return cameras, viewmats, intrinsics


def distributed_rasterize(
    *,
    means: torch.Tensor,
    quats: torch.Tensor,
    scales: torch.Tensor,
    opacities: torch.Tensor,
    sh_coefficients: torch.Tensor,
    cameras,
    width: int,
    height: int,
    sh_degree: int,
    background: torch.Tensor | None,
    radius_clip: float = 0.0,
    tide_pixel_fn=None,
):
    cameras, viewmats, intrinsics = _stack_cameras(cameras)
    backgrounds = background
    if background is not None and background.shape != (len(cameras), 3):
        backgrounds = background.reshape(1, 3).expand(len(cameras), 3).contiguous()
    return distributed_rasterize_tensors(
        means=means,
        quats=quats,
        scales=scales,
        opacities=opacities,
        sh_coefficients=sh_coefficients,
        viewmats=viewmats,
        Ks=intrinsics,
        width=width,
        height=height,
        sh_degree=sh_degree,
        backgrounds=backgrounds,
        radius_clip=radius_clip,
        tide_pixel_fn=tide_pixel_fn,
    )


def distributed_rasterize_tensors(
    *,
    means: torch.Tensor,
    quats: torch.Tensor,
    scales: torch.Tensor,
    opacities: torch.Tensor,
    sh_coefficients: torch.Tensor,
    viewmats: torch.Tensor,
    Ks: torch.Tensor,
    width: int,
    height: int,
    sh_degree: int,
    backgrounds: torch.Tensor | None,
    radius_clip: float = 0.0,
    distributed: bool = True,
    tide_pixel_fn=None,
):
    """Keep data-dependent projection and sorting outside the local pixel graph."""

    gsplat = require_distributed_gsplat()
    if viewmats.ndim != 3 or viewmats.shape[-2:] != (4, 4):
        raise ValueError("viewmats must have shape [C, 4, 4]")
    if Ks.ndim != 3 or Ks.shape[-2:] != (3, 3):
        raise ValueError("Ks must have shape [C, 3, 3]")
    if viewmats.shape[0] != Ks.shape[0]:
        raise ValueError("viewmats and Ks camera counts must match")
    if backgrounds is not None and backgrounds.shape != (viewmats.shape[0], 3):
        raise ValueError("backgrounds must have shape [C, 3]")
    raster_kwargs = dict(
        means=means,
        quats=quats,
        scales=scales,
        opacities=opacities,
        colors=sh_coefficients,
        viewmats=viewmats,
        Ks=Ks,
        width=int(width),
        height=int(height),
        near_plane=0.01,
        far_plane=1e10,
        radius_clip=float(radius_clip),
        sh_degree=int(sh_degree),
        packed=True,
        backgrounds=backgrounds,
        sparse_grad=False,
        distributed=bool(distributed),
    )
    if tide_pixel_fn is not None:
        raster_kwargs["tide_pixel_fn"] = tide_pixel_fn
    return gsplat.rasterization(**raster_kwargs)


def distributed_rasterization_pipeline(
    *,
    compute_stream=None,
    comm_stream=None,
    buffer_count: int = 2,
    capture_timeline: bool = False,
    enable_timing: bool = True,
    comm_worker=None,
    batch_index: int = 0,
    deadline=None,
):
    """Return the optional TideGS P/C1 pipeline from the pinned gsplat tree."""

    gsplat = require_distributed_gsplat()
    factory = getattr(gsplat, "distributed_rasterization_pipeline", None)
    if factory is None:
        raise RuntimeError(
            "The pinned gsplat tree does not provide the TideGS P/C1 pipeline"
        )
    kwargs = dict(
        compute_stream=compute_stream,
        comm_stream=comm_stream,
        buffer_count=int(buffer_count),
        capture_timeline=bool(capture_timeline),
        comm_worker=comm_worker,
        batch_index=int(batch_index),
        deadline=deadline,
    )
    # The pinned factory forwards **kwargs; inspect its actual constructor.
    target = getattr(
        inspect.getmodule(factory), "DistributedRasterizationPipeline", factory
    )
    try:
        parameters = inspect.signature(target).parameters
    except (TypeError, ValueError):
        parameters = {}
    timing = parameters.get("enable_timing")
    if (
        timing is not None and timing.kind != inspect.Parameter.POSITIONAL_ONLY
    ) or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in parameters.values()):
        kwargs["enable_timing"] = bool(enable_timing)
    return factory(**kwargs)


def prepare_distributed_camera_layout(*, means, viewmats, Ks, microbatch, participation_rows=None):
    """Gather one batch of camera metadata for the Micro Pipeline."""

    require_distributed_gsplat()
    from gsplat.distributed_pipeline import prepare_batch_camera_layout

    return prepare_batch_camera_layout(
        means=means,
        viewmats=viewmats,
        Ks=Ks,
        microbatch=int(microbatch),
        participation_rows=participation_rows,
    )
