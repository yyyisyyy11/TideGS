"""Gaussian-sharded, synchronously stepped TideGS batch execution."""

from __future__ import annotations

from .phase_clock import phase, timed_phase

from dataclasses import dataclass, field
import threading
import time
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch
from utils import scaling_diag as diag
import torch.nn as nn

import utils.general_utils as utils
from strategies.base_engine import torch_compiled_loss
from utils.distributed import DistributedContext
from utils.pipeline_mode import normalize_pipeline_mode
from utils.tide_trace import tide_range

from .distributed_plan import DistributedBatchPlan
from .micro_pipeline_schedule import MICRO_PIPELINE_SCHEDULE_VERSION, run_micro_pipeline_windows
from .distributed_metrics import (
    GRAD_METRIC_VALUE_FIELDS,
    cuda_event_offset_ms,
    cuda_interval_union_ms,
    get_distributed_metrics_writer,
)
from .gradient_sparsity import (
    build_gradient_sparsity_records,
    collect_gradient_sparsity,
    touched_component_rows as _touched_component_rows,
)
from .gradient_schema import GRADIENT_COMPONENTS as _LEAF_NAMES
from .gpu_resident_optimizer import OwnedResidentBlocks, TrustedSparseLocalIds
from .engine import get_gpu_resident_optimizer
from .gsplat_backend import (
    consume_partial_gradient_metrics,
    PROJECTION_TIMING_FIX,
    distributed_rasterize,
    distributed_rasterization_pipeline,
    prepare_distributed_camera_layout,
    projection_elapsed_ms,
    supports_fixed_shape_cuda_graph,
)
from .cuda_graph import FixedShapeCudaGraphCache, PixelGraphStep
from .pair_capacity import INT32_PAIR_LIMIT, choose_safe_microbatch, projection_pair_upper_bound
from .tile_schedule import tile_load_summary
from strategies.tide_engine.optimizer_clock import _positive_index, optimizer_step_from_iteration


class PlanStatePrefetchDispatcher:
    """Only enqueue plan hints; never initialize CUDA or fetch state here.

    The planner can finish before the first optimizer exists. Keep those
    bounded N+1 requests until admission creates it on the training thread.
    """

    def __init__(self, gaussians):
        self.gaussians = gaussians
        self._lock = threading.Lock()
        self._pending = {}

    def _dispatch(self, operation, target_iteration, predicted, current_plan_resident,
                  current_iteration=None):
        with self._lock:
            optimizer = getattr(self.gaussians, "_paper_gpu_resident_optimizer", None)
            payload = (int(target_iteration), tuple(sorted(set(map(int, predicted)))),
                       tuple(sorted(set(map(int, current_plan_resident)))))
            if optimizer is None:
                self._pending[(int(target_iteration), operation)] = (payload, current_iteration)
                return
            method = getattr(optimizer, operation, None)
            if callable(method):
                if operation == "request_state_prefetch":
                    method(*payload, current_iteration=current_iteration)
                else:
                    method(*payload)

    def request(self, *, target_iteration, predicted, current_plan_resident,
                current_iteration):
        self._dispatch("request_state_prefetch", target_iteration, predicted,
                       current_plan_resident, current_iteration)

    def reconcile(self, *, target_iteration, actual_resident, current_plan_resident):
        self._dispatch("reconcile_state_prefetch", target_iteration, actual_resident,
                       current_plan_resident)

    def optimizer_ready(self, optimizer):
        with self._lock:
            pending, self._pending = self._pending, {}
            for (_target, operation), (payload, source_iteration) in pending.items():
                method = getattr(optimizer, operation, None)
                if callable(method):
                    if operation == "request_state_prefetch":
                        method(*payload, current_iteration=source_iteration)
                    else:
                        method(*payload)


def state_prefetch_dispatcher(gaussians):
    """Called on the training thread before starting any plan worker."""
    dispatcher = getattr(gaussians, "_tide_state_prefetch_dispatcher", None)
    if dispatcher is None:
        dispatcher = PlanStatePrefetchDispatcher(gaussians)
        gaussians._tide_state_prefetch_dispatcher = dispatcher
    return dispatcher


@dataclass
class DistributedResidentState:
    resident: Set[int] = field(default_factory=set)
    block_versions: Dict[int, int] = field(default_factory=dict)
    gpu_dirty_versions: Dict[int, int] = field(default_factory=dict)
    pending_commit_versions: Dict[int, int] = field(default_factory=dict)
    dirty_origin_iterations: Dict[int, int] = field(default_factory=dict)
    _lock: threading.RLock = field(
        default_factory=threading.RLock,
        repr=False,
        compare=False,
    )

    def dirty_blocks(self) -> List[int]:
        with self._lock:
            return sorted(self.gpu_dirty_versions)

    def mark_dirty_blocks(
        self,
        block_ids: Iterable[int],
        *,
        iteration: int,
    ) -> None:
        with self._lock:
            for raw_block_id in block_ids:
                block_id = int(raw_block_id)
                version = int(self.block_versions.get(block_id, 0)) + 1
                self.block_versions[block_id] = version
                self.gpu_dirty_versions[block_id] = version
                self.dirty_origin_iterations[block_id] = int(iteration)

    def mark_blocks_written_back(self, block_ids: Iterable[int]) -> None:
        with self._lock:
            for raw_block_id in block_ids:
                block_id = int(raw_block_id)
                self.gpu_dirty_versions.pop(block_id, None)
                self.pending_commit_versions.pop(block_id, None)
                self.dirty_origin_iterations.pop(block_id, None)

    def set_resident_versions(
        self,
        block_ids: Iterable[int],
        versions: Dict[int, int],
    ) -> None:
        with self._lock:
            for raw_block_id in block_ids:
                block_id = int(raw_block_id)
                if (
                    block_id not in self.gpu_dirty_versions
                    and block_id not in self.pending_commit_versions
                ):
                    self.block_versions[block_id] = int(versions.get(block_id, 0))

    def versions_for_blocks(self, block_ids: Iterable[int]) -> Dict[int, int]:
        with self._lock:
            return {
                int(block_id): int(self.block_versions.get(int(block_id), 0))
                for block_id in block_ids
            }

    def latest_dirty_iteration(self, block_ids: Iterable[int]):
        with self._lock:
            origins = {
                self.dirty_origin_iterations[int(block_id)]
                for block_id in block_ids
                if int(block_id) in self.dirty_origin_iterations
            }
        return next(iter(origins)) if len(origins) == 1 else None

    def origins_for_blocks(self, block_ids: Iterable[int]) -> Dict[int, int]:
        with self._lock:
            return {
                int(block_id): int(self.dirty_origin_iterations[int(block_id)])
                for block_id in block_ids
                if int(block_id) in self.dirty_origin_iterations
            }

    def begin_writeback(self, block_ids: Iterable[int]) -> Dict[int, int]:
        with self._lock:
            versions = {}
            for raw_block_id in block_ids:
                block_id = int(raw_block_id)
                if block_id not in self.gpu_dirty_versions:
                    continue
                version = int(self.gpu_dirty_versions.pop(block_id))
                self.pending_commit_versions[block_id] = version
                versions[block_id] = version
            return versions

    def cancel_writeback(self, block_versions: Dict[int, int]) -> None:
        with self._lock:
            for block_id, version in block_versions.items():
                if self.pending_commit_versions.get(int(block_id)) == int(version):
                    self.pending_commit_versions.pop(int(block_id), None)
                    current_dirty = self.gpu_dirty_versions.get(int(block_id))
                    if current_dirty is None or int(current_dirty) < int(version):
                        self.gpu_dirty_versions[int(block_id)] = int(version)

    def complete_writeback(
        self,
        block_ids: Iterable[int],
        block_versions: Dict[int, int],
    ) -> None:
        with self._lock:
            for raw_block_id in block_ids:
                block_id = int(raw_block_id)
                version = int(
                    block_versions.get(
                        block_id,
                        self.pending_commit_versions.get(block_id, -1),
                    )
                )
                if self.pending_commit_versions.get(block_id) == version:
                    self.pending_commit_versions.pop(block_id, None)
                    if block_id not in self.gpu_dirty_versions:
                        self.dirty_origin_iterations.pop(block_id, None)


def _resident_state(gaussians) -> DistributedResidentState:
    state = getattr(gaussians, "_tide_distributed_resident_state", None)
    if state is None:
        state = DistributedResidentState()
        gaussians._tide_distributed_resident_state = state
    return state


def _flush_blocks(storage_adapter, manager, state, block_ids: Sequence[int], *, transfer_bytes=None,
                  paired_extent=False) -> int:
    selected = sorted(
        set(int(block_id) for block_id in block_ids).intersection(
            state.dirty_blocks()
        )
    )
    if not selected:
        return 0
    block_versions = state.versions_for_blocks(selected)
    with tide_range("tide.cpu.resident.evict.stage"):
        payload = manager.stage_updated_blocks(
            selected,
            block_versions=block_versions,
            block_origin_iterations=state.origins_for_blocks(selected),
        )
    if payload is None or set(payload.block_ids) != set(selected):
        staged = [] if payload is None else list(payload.block_ids)
        if payload is not None:
            payload.release()
        raise RuntimeError(f"Distributed writeback incomplete: expected={selected[:8]} staged={staged[:8]}")
    if transfer_bytes is not None:
        transfer_bytes["xfer_param_evict_d2h_bytes"] += int(payload.packed_cpu.nbytes)
    pending_versions = state.begin_writeback(selected)
    reserved = False
    try:
        if paired_extent:
            storage_adapter.cache.begin_extent_writeback(pending_versions)
            reserved = True
        with tide_range("tide.cpu.resident.evict.submit"):
            staged = storage_adapter.submit_cache_writeback(
                payload,
                bounds_managed_externally=True,
                on_complete=state.complete_writeback,
                on_error=state.cancel_writeback,
            )
    except Exception:
        state.cancel_writeback(pending_versions)
        if reserved:
            storage_adapter.cache.cancel_extent_writeback()
        payload.release()
        raise
    if staged != len(selected):
        raise RuntimeError(
            f"Distributed writeback staged {staged}/{len(selected)} blocks"
        )
    return len(selected)


def _bind_working_set(gaussians, gpu_tensors: Dict[str, torch.Tensor]) -> None:
    gaussians._xyz = nn.Parameter(gpu_tensors["xyz"].requires_grad_(True))
    gaussians._scaling = nn.Parameter(gpu_tensors["scaling"].requires_grad_(True))
    gaussians._rotation = nn.Parameter(gpu_tensors["rotation"].requires_grad_(True))
    gaussians._opacity = nn.Parameter(gpu_tensors["opacity"].requires_grad_(True))
    gaussians._features_dc = nn.Parameter(gpu_tensors["features_dc"].requires_grad_(True))
    gaussians._features_rest = nn.Parameter(gpu_tensors["features_rest"].requires_grad_(True))
    manager = gaussians.gpu_working_set_manager
    manager.gpu_xyz = gaussians._xyz
    manager.gpu_scaling = gaussians._scaling
    manager.gpu_rotation = gaussians._rotation
    manager.gpu_opacity = gaussians._opacity
    manager.gpu_features_dc = gaussians._features_dc
    manager.gpu_features_rest = gaussians._features_rest


def _local_ids_for_blocks(manager, block_ids: Iterable[int]) -> torch.Tensor:
    block_slices = []
    unique = block_ids if isinstance(block_ids, (set, frozenset)) else set(map(int, block_ids))
    for block_id in unique:
        local_slice = manager.block_to_gpu_slice.get(block_id)
        if local_slice is not None:
            block_slices.append((int(local_slice.start), local_slice))
    block_slices.sort(key=lambda item: item[0])

    if not block_slices:
        return torch.empty((0,), dtype=torch.long, device=manager.device)
    starts = [start for start, _ in block_slices]
    lengths = [int(span.stop) - start for start, span in block_slices]
    shortest = min(lengths)
    if shortest < 0:
        raise ValueError("Invalid working-set slice")
    if shortest == max(lengths):
        bases = torch.tensor(starts, device=manager.device, dtype=torch.long)
        rows = torch.arange(lengths[0], device=manager.device, dtype=torch.long)
        return (bases[:, None] + rows).flatten()

    # A short final scene block can occupy any physical slot. Expand the
    # correction from dense index to physical row, with no device size read.
    total = 0
    for i, length in enumerate(lengths):
        starts[i] -= total
        total += length
    offsets, counts = torch.tensor([starts, lengths], device=manager.device, dtype=torch.long)
    rows = torch.repeat_interleave(offsets, counts, output_size=total)
    return rows.add_(torch.arange(total, device=manager.device, dtype=torch.long))


def _active_leaves(gaussians, active_local_ids: torch.Tensor) -> Dict[str, torch.Tensor]:
    specs = {
        "xyz": gaussians._xyz,
        "scaling": gaussians._scaling,
        "rotation": gaussians._rotation,
        "opacity": gaussians._opacity,
        "features_dc": gaussians._features_dc,
        "features_rest": gaussians._features_rest,
    }
    return {
        name: tensor.detach().index_select(0, active_local_ids).contiguous().requires_grad_(True)
        for name, tensor in specs.items()
    }


def _zero_opacity_sentinel_leaves(gaussians) -> Dict[str, torch.Tensor]:
    """Return one collective-only Gaussian that contributes exactly zero opacity."""

    specs = {
        "xyz": gaussians._xyz,
        "opacity": gaussians._opacity,
        "scaling": gaussians._scaling,
        "rotation": gaussians._rotation,
        "features_dc": gaussians._features_dc,
        "features_rest": gaussians._features_rest,
    }
    leaves = {}
    for name, tensor in specs.items():
        value = tensor.detach().new_zeros((1, *tensor.shape[1:]))
        if name == "opacity":
            value.fill_(-torch.inf)
        elif name == "rotation":
            value.reshape(1, -1)[:, 0] = 1.0
        leaves[name] = value.contiguous().requires_grad_(True)
    return leaves


def _batch_render_inputs(leaves, background, microbatch):
    # Cat and reshape backward depend only on shapes. Neither retains an
    # activation tensor that would be released by the first microbatch.
    coefficients = torch.cat(
        [leaves["features_dc"], leaves["features_rest"]], dim=1
    ).reshape(-1, 16, 3)
    backgrounds = None
    if background is not None:
        backgrounds = background.reshape(1, 3).expand(microbatch, 3).contiguous()
    return coefficients, backgrounds


def _transformed_leaves(gaussians, leaves: Dict[str, torch.Tensor]):
    # Each backward releases its own saved tensors for these nonlinearities.
    scales = gaussians.scaling_activation(leaves["scaling"])
    rotations = gaussians.rotation_activation(leaves["rotation"])
    opacities = gaussians.opacity_activation(leaves["opacity"]).squeeze(-1)
    return scales, rotations, opacities


def _camera_global_ids(cameras) -> List[int]:
    result = []
    for camera in cameras or []:
        if not hasattr(camera, "global_idx"):
            raise ValueError("Distributed cameras must expose global_idx")
        result.append(int(camera.global_idx))
    return result


def _error_description(error: Optional[BaseException]) -> Optional[str]:
    if error is None:
        return None
    return f"{type(error).__name__}: {error}"


@timed_phase("wall_rank_sync_ms")
def _synchronize_rank_errors(
    context: DistributedContext,
    *,
    phase: str,
    error: Optional[BaseException],
    group=None,
    row_count=None,
):
    # A peer may be stuck in a CUDA-to-CPU split conversion inside C1 and
    # never reach this Gloo checkpoint. Publish failure independently first.
    controller = getattr(context, "micro_pipeline_error_controller", None) if group is not None else None
    if controller is not None and error is not None:
        controller.fail(phase, error)
    payload = {
        "rank": int(context.rank),
        "error": _error_description(error),
    }
    if row_count is not None:
        payload["rows"] = int(row_count)
    gather = getattr(context, "gather_phase_status", context.all_gather_object)
    if controller is not None:
        with controller.operation(phase):
            statuses = gather(payload, group=group)
    elif group is None:
        statuses = gather(payload)
    else:
        statuses = gather(payload, group=group)
    failures = [
        f"rank={status.get('rank', index)} {status['error']}"
        for index, status in enumerate(statuses)
        if status.get("error")
    ]
    if not failures:
        return [status["rows"] for status in statuses] if row_count is not None else None
    synchronized = RuntimeError(
        f"Distributed TideGS {phase} failed: " + "; ".join(failures)
    )
    if error is not None:
        raise synchronized from error
    raise synchronized


def _batch_contract_static_config(args, local_count):
    """Keep one value-keyed validated configuration on its owning args."""

    import hashlib

    algorithm = str(getattr(args, "paper_optimizer_algorithm", "adam")).lower()
    batch_size = int(args.bsz)
    raw_microbatch = int(getattr(args, "tide_camera_microbatch", local_count))
    raw_mode = str(getattr(args, "tide_forward_pipeline", "off")).strip().lower()
    pipeline_mode = "micro" if raw_mode == "pc1" else raw_mode
    buffers = int(getattr(args, "tide_pipeline_buffer_count", 2))
    # Different overflow settings could send peers into different numbers of
    # NCCL exchanges even when the requested camera schedules match.
    config = (algorithm, batch_size, raw_microbatch,
              pipeline_mode, buffers if pipeline_mode == "micro" else None,
              int(getattr(args, "tide_pair_capacity", 0) or 0),
              str(getattr(args, "tide_pair_overflow_policy", "eager_split")).lower())
    cached = getattr(args, "_tide_batch_contract_static_cache", None)
    if cached is not None and cached[0] == config:
        return cached
    if algorithm != "adam":
        raise ValueError(f"Unsupported resident optimizer: {algorithm!r}")
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")
    normalize_pipeline_mode(raw_mode)
    if pipeline_mode == "micro" and buffers < 2:
        raise ValueError("Micro Pipeline buffer_count must be at least 2")
    digest = int.from_bytes(
        hashlib.blake2b(repr(config).encode("utf-8"), digest_size=8).digest(),
        "little", signed=True,
    )
    args._tide_batch_contract_static_cache = (config, digest)
    return config, digest


def _batch_contract_schedule_digest(global_s1):
    """Hash length-delimited schedules as fixed little-endian signed int64."""

    import hashlib
    import struct

    values = (len(global_s1), *global_s1)
    return int.from_bytes(
        hashlib.blake2b(struct.pack(f"<{len(values)}q", *values), digest_size=8).digest(),
        "little", signed=True,
    )


def _validate_distributed_batch_contract(
    *,
    args,
    batched_cameras,
    plan: DistributedBatchPlan,
    context: DistributedContext,
    optimizer_step: Optional[int],
) -> Tuple[str, int, int]:
    local_error = None
    contract = None
    try:
        config, static_digest = _batch_contract_static_config(args, len(batched_cameras))
        (algorithm, batch_size, microbatch,
         pipeline_mode, effective_buffers, pair_capacity, pair_policy) = config
        expected_step = optimizer_step_from_iteration(int(plan.iteration), batch_size)
        if optimizer_step is not None:
            optimizer_step = _positive_index(optimizer_step, "optimizer_step")
        if optimizer_step is not None and optimizer_step != expected_step:
            raise ValueError("optimizer_step disagrees with the iteration-derived step")
        optimizer_step = expected_step
        s1_ids = _camera_global_ids(batched_cameras)
        expected_s1 = [int(value) for value in plan.rank_s1_camera_ids[context.rank]]
        if s1_ids != expected_s1:
            raise ValueError(
                f"rank {context.rank} S1 camera schedule mismatch: "
                f"actual={s1_ids}, expected={expected_s1}"
            )
        if microbatch <= 0 or not s1_ids or len(s1_ids) % microbatch:
            raise ValueError(
                "Distributed local S1 count must be positive and divisible by "
                "tide_camera_microbatch"
            )
        contract = {
            "algorithm": algorithm,
            "iteration": int(plan.iteration),
            "optimizer_step": optimizer_step,
            "s1_count": len(s1_ids),
            "microbatch": microbatch,
            "pipeline_mode": pipeline_mode,
            "pipeline_buffer_count": effective_buffers,
            "pair_capacity": pair_capacity,
            "pair_overflow_policy": pair_policy,
            "global_s1": tuple(int(value) for value in plan.global_s1_camera_ids),
        }
        schedule_digest = _batch_contract_schedule_digest(contract["global_s1"])
        row = [0, static_digest, int(plan.iteration), int(optimizer_step),
               len(s1_ids), int(microbatch),
               len(contract["global_s1"]), schedule_digest]
        # Catch unrepresentable metadata before any rank enters the collective.
        import struct
        struct.pack("<8q", *row)
    except BaseException as error:
        local_error = error
        row = [1] + [0] * 7

    if hasattr(context, "all_gather_plan_int64"):
        with phase('wall_rank_sync_ms'):
            rows = context.all_gather_plan_int64(row)
        if not (any(r[0] != 0 for r in rows) or any(r != rows[0] for r in rows[1:])):
            return algorithm, optimizer_step, microbatch
    with phase('wall_rank_sync_ms'):
        statuses = context.all_gather_object(
            {
                "rank": int(context.rank),
                "error": _error_description(local_error),
                "contract": contract,
            }
        )
    failures = [
        f"rank={status.get('rank', index)} {status['error']}"
        for index, status in enumerate(statuses)
        if status.get("error")
    ]
    if failures:
        synchronized = RuntimeError(
            "Distributed TideGS batch contract failed: " + "; ".join(failures)
        )
        if local_error is not None:
            raise synchronized from local_error
        raise synchronized
    reference = statuses[0]["contract"]
    if any(status["contract"] != reference for status in statuses[1:]):
        raise RuntimeError(
            "Distributed ranks disagree on camera counts, optimizer or pipeline schedule: "
            f"{[status['contract'] for status in statuses]}"
        )
    return (
        str(contract["algorithm"]),
        int(contract["optimizer_step"]),
        int(contract["microbatch"]),
    )


def _mark_projection_cull_survivors(
    survivor_mask: torch.Tensor,
    meta: Dict[str, object],
    active_count: int,
) -> None:
    """Union pre-all-to-all projection survivors into owner-local rows."""

    if int(active_count) == 0:
        return
    owner_mask = meta.get("_tide_owner_projection_survivor_mask")
    if not torch.is_tensor(owner_mask):
        raise RuntimeError(
            "Gradient-zero profiling requires gsplat owner projection survivor mask"
        )
    owner_mask = owner_mask.reshape(-1)
    if owner_mask.dtype != torch.bool or owner_mask.numel() != int(active_count):
        raise RuntimeError(
            "gsplat owner projection survivor mask has invalid shape or dtype: "
            f"expected=({int(active_count)},) bool, "
            f"actual={tuple(owner_mask.shape)} {owner_mask.dtype}"
        )
    survivor_mask |= owner_mask


def _merge_owner_tile_survivors(
    survivor_mask: torch.Tensor,
    tile_counts: torch.Tensor,
    meta: Dict[str, object],
    *,
    owner_active_rows: int,
    participation_rows: int,
    uses_sentinel: bool,
) -> None:
    """Union real owner rows while excluding collective-only sentinels."""

    owner_mask = meta.get("_tide_owner_tile_survivor_mask")
    expected_rows = participation_rows if uses_sentinel else owner_active_rows
    if (
        not torch.is_tensor(owner_mask)
        or owner_mask.dtype != torch.bool
        or owner_mask.numel() != expected_rows
    ):
        raise RuntimeError(
            "gsplat owner tile-survivor mask has invalid shape or dtype"
        )
    counts = meta.get("_tide_tile_mask_counts")
    if (
        not torch.is_tensor(counts)
        or counts.dtype != torch.long
        or counts.numel() != 5
    ):
        raise RuntimeError("gsplat tile-mask counters have invalid shape or dtype")
    if uses_sentinel:
        if owner_active_rows != 0:
            raise RuntimeError("tile-mask sentinel requires an empty owner rank")
        return
    survivor_mask |= owner_mask.reshape(-1)
    tile_counts.add_(counts.reshape(-1))


@timed_phase("wall_bounds_retention_ms")
def _sync_bounds(
    *,
    context: DistributedContext,
    storage_adapter,
    manager,
    updated_blocks: Sequence[int],
) -> None:
    local_error = None
    # Exact 64-bit IDs and six FP32 bounds, exchanged as opaque CPU bytes.
    record_type = np.dtype([("id", np.int64), ("bounds", np.float32, (6,))])
    records = np.empty(0, dtype=record_type)
    try:
        with tide_range("tide.cpu.bounds.gpu_submit"):
            pending = manager.stage_block_bounds(list(updated_blocks))
        if pending is not None:
            with tide_range("tide.wait.bounds.d2h"):
                block_ids, bounds = pending.wait()
            with tide_range("tide.cpu.bounds.serialize"):
                if torch.is_tensor(bounds):
                    bounds = bounds.detach().cpu().numpy()
                bounds = np.asarray(bounds, dtype=np.float32)
                if bounds.shape != (len(block_ids), 6):
                    raise ValueError("Invalid local block bounds shape")
                records = np.empty(len(block_ids), dtype=record_type)
                records["id"] = block_ids
                records["bounds"] = bounds
        packed = torch.from_numpy(records.view(np.uint8).reshape(-1, record_type.itemsize))
    except BaseException as error:
        local_error = error
    with tide_range("tide.comm.bounds.prepare_status"):
        sizes = _synchronize_rank_errors(
            context,
            phase="bounds preparation",
            error=local_error,
            row_count=len(records),
        )
    with tide_range("tide.comm.bounds.gather"), phase('wall_rank_sync_ms'):
        # Only rank 0 performs global visibility queries and saves global bounds.
        # Other ranks keep their own updated blocks current.
        gathered = context.gather_packed_rows_to_rank0(packed, sizes)
    local_error = None
    try:
        with tide_range("tide.cpu.bounds.apply"):
            if gathered.size(0):
                merged = gathered.numpy().view(record_type).reshape(-1)
                storage_adapter.update_block_bounds(merged["id"], merged["bounds"])
    except BaseException as error:
        local_error = error
    with tide_range("tide.comm.bounds.apply_status"):
        _synchronize_rank_errors(
            context,
            phase="bounds application",
            error=local_error,
        )


@timed_phase("wall_micro_exec_ms")
def train_distributed_tide_batch(
    *,
    gaussians,
    scene,
    batched_cameras,
    optimizer_step=None,
    background,
    storage_adapter,
    plan: DistributedBatchPlan,
    context: DistributedContext,
    phase_clock=None,
    metrics_holder=None,
):
    del scene
    args = gaussians.args
    iteration = int(plan.iteration)
    transfer_bytes = {"xfer_param_evict_d2h_bytes": 0}
    metrics_writer = get_distributed_metrics_writer(gaussians, context)
    timeline_enabled = bool(metrics_writer.enabled and metrics_writer.detailed_timeline_enabled)
    optimizer_algorithm, optimizer_step, microbatch = _validate_distributed_batch_contract(
        args=args,
        batched_cameras=batched_cameras,
        plan=plan,
        context=context,
        optimizer_step=optimizer_step,
    )
    if timeline_enabled:
        torch.cuda.reset_peak_memory_stats()

    manager = gaussians.gpu_working_set_manager
    cache = storage_adapter.cache
    setup_error = None
    participation_rows = 0
    try:
        cache.set_foreground_iteration(iteration)
        cache_before = cache.get_io_counters()
        state = _resident_state(gaussians)
        target_resident = frozenset(
            int(value) for value in plan.rank_resident_blocks[context.rank]
        )
        ordered_resident = sorted(target_resident)
        state_target = ordered_resident
        if str(getattr(args, "paper_resident_selection_policy", "")) == "passthrough_active_set":
            if (set(plan.global_active_blocks) != set(plan.global_resident_blocks) or
                    target_resident != set(plan.rank_active_blocks[context.rank])):
                raise RuntimeError("Uncapped plan omitted active blocks or retained inactive blocks")
        if str(getattr(args, "paper_optimizer_state_mode", "resident_blocks")).lower() == "resident_ssd_cache":
            state_target = OwnedResidentBlocks(
                target_resident, np.asarray(getattr(args, "_tide_block_owner", [])), int(context.rank)
            )
        evicted = state.resident - target_resident
        paired_extent = isinstance(state_target, OwnedResidentBlocks) and bool(
            getattr(args, "paper_optimizer_state_extent", True)
        )
        with phase('wall_param_evict_submit_ms'):
            with tide_range("tide.cpu.resident.evict"):
                staged = _flush_blocks(storage_adapter, manager, state, sorted(evicted),
                                       transfer_bytes=transfer_bytes, paired_extent=paired_extent)

        with phase('wall_param_load_ms'):
            with tide_range("tide.cpu.resident.load"):
                gpu_tensors, retention_stats = manager.load_visible_blocks_with_retention(
                    visible_block_ids=ordered_resident,
                    active_blocks_ram=None,
                    enable_retention=bool(state.resident),
                    unified_params=None,
                    block_reader=gaussians._block_reader,
                    allow_gpu_hotspots=True,
                    capture_timeline=timeline_enabled,
                )
        # H2D/unpack is submitted on the persistent load stream.  Make the
        # training stream wait exactly once before exposing the tensors to
        # autograd; this preserves the old data dependency while allowing the
        # CPU planner and SSD->RAM hint to run concurrently.
        ready_event = retention_stats.get("ready_event")
        if ready_event is not None:
            torch.cuda.current_stream(manager.device).wait_event(ready_event)
        with phase('wall_param_load_ms'):
            with tide_range("tide.cpu.resident.bind"):
                bind_started = diag.start()
                _bind_working_set(gaussians, gpu_tensors)
                cache_versions = storage_adapter.cache.get_block_versions(ordered_resident)
                state.set_resident_versions(target_resident, cache_versions)
                state.resident = target_resident
                storage_adapter.bind_resident_writeback(state, manager)
                diag.end("param.bind", bind_started)

        with tide_range("tide.cpu.resident.active_leaves"):
            optimizer = get_gpu_resident_optimizer(gaussians, int(args.bsz))
            optimizer._state_transfer_timeline_enabled = metrics_writer.timeline_enabled
            optimizer._state_transfer_summary_enabled = metrics_writer.summary_enabled
            if optimizer._state_prefetch_manager is not None:
                optimizer._state_prefetch_manager.capture_spans = metrics_writer.timeline_enabled
            dispatcher = getattr(gaussians, "_tide_state_prefetch_dispatcher", None)
            if dispatcher is not None:
                dispatcher.optimizer_ready(optimizer)
            optimizer.set_resident_blocks(
                state_target, target_iteration=iteration, defer_restore_wait=True,
                phase_clock=phase_clock
            )
            if staged and paired_extent:
                cache.finish_extent_snapshots()
            admission_ready = getattr(optimizer, "state_prefetch_admission_ready", None)
            if callable(admission_ready):
                admission_ready(iteration)
            active_blocks = target_resident.intersection(plan.rank_active_blocks[context.rank])
            active_local_ids = _local_ids_for_blocks(manager, active_blocks)
            owner_active_rows = int(active_local_ids.numel())
            owner_rows_plan = getattr(plan, "rank_owner_active_rows", None)
            if owner_rows_plan is not None and owner_active_rows != int(
                owner_rows_plan[context.rank]
            ):
                raise RuntimeError(
                    f"rank {context.rank} owner active row mismatch: "
                    f"actual={owner_active_rows}, planned={owner_rows_plan[context.rank]}"
                )
            uses_sentinel = owner_active_rows == 0
            leaves = (
                _zero_opacity_sentinel_leaves(gaussians)
                if uses_sentinel
                else _active_leaves(gaussians, active_local_ids)
            )
            sh_coefficients, backgrounds = _batch_render_inputs(leaves, background, microbatch)
            participation_rows = int(leaves["xyz"].shape[0])
            participation_plan = getattr(plan, "rank_participation_rows", None)
            if participation_plan is not None and participation_rows != int(
                participation_plan[context.rank]
            ):
                raise RuntimeError(
                    f"rank {context.rank} collective participation row mismatch: "
                    f"actual={participation_rows}, "
                    f"planned={participation_plan[context.rank]}"
                )
    except BaseException as error:
        setup_error = error
    sync_compute_ready_mono_ns = time.monotonic_ns()
    pipeline_mode = normalize_pipeline_mode(getattr(args, "tide_forward_pipeline", "off"))
    args.tide_forward_pipeline = pipeline_mode
    with tide_range("tide.comm.resident.status"):
        participation_by_rank = _synchronize_rank_errors(
            context,
            phase="resident preparation",
            error=setup_error,
            row_count=participation_rows,
        )

    requested_microbatch = int(microbatch)
    # The resident-status collective already returns each rank's row count.
    # Batch validation made the camera count and capacity policy identical.
    global_participation_rows = max(participation_by_rank)
    try:
        configured_capacity = int(getattr(args, "tide_pair_capacity", 0) or 0)
        projection_limit = min(configured_capacity or INT32_PAIR_LIMIT, INT32_PAIR_LIMIT)
        safe_microbatch, pair_overflow = choose_safe_microbatch(
            local_camera_count=len(batched_cameras),
            requested_microbatch=requested_microbatch,
            participation_rows=global_participation_rows,
            world_size=int(context.world_size),
            pair_capacity=projection_limit,
            policy=str(getattr(args, "tide_pair_overflow_policy", "eager_split")),
        )
        if safe_microbatch is None:
            # Even one view exceeds the optional fixed buffer. Use the dynamic
            # eager path for one camera per rank. The int32 limit still applies.
            projection_limit = INT32_PAIR_LIMIT
            safe_microbatch = 1
        microbatch = int(safe_microbatch)
        pair_upper_bound = projection_pair_upper_bound(
            participation_rows=global_participation_rows,
            local_cameras=microbatch,
            world_size=int(context.world_size),
        )
        if pair_upper_bound > projection_limit:
            raise OverflowError(
                "packed projection exceeds int32 even with one camera per rank: "
                f"pairs={pair_upper_bound} capacity={projection_limit}"
            )
    except (ValueError, OverflowError) as error:
        raise RuntimeError(
            "Distributed TideGS projection pair capacity resolution failed: "
            f"{type(error).__name__}: {error}"
        ) from error
    if backgrounds is not None and microbatch != requested_microbatch:
        backgrounds = backgrounds[:microbatch]

    image_width = int(utils.get_img_width())
    image_height = int(utils.get_img_height())
    microbatch_count = len(batched_cameras) // microbatch
    detached_losses = []
    projection_event_pairs = []
    forward_ranges = []
    loss_ranges = []
    backward_ranges = []
    probe_device = leaves["xyz"].device
    micro_pipeline = None
    micro_pipeline_nccl_stream = None
    micro_pipeline_layout = None
    micro_pipeline_error_group = getattr(context, "error_group", None)
    micro_pipeline_error_controller = getattr(context, "micro_pipeline_error_controller", None)
    micro_pipeline_records = []

    def _micro_pipeline_run(phase, function, *positional, **keywords):
        if micro_pipeline_error_controller is None:
            raise RuntimeError("Micro Pipeline requires an initialized CPU error controller")
        with micro_pipeline_error_controller.operation(phase):
            return function(*positional, **keywords)

    if pipeline_mode == "micro":
        with tide_range("tide.cpu.micro.worker.prepare"):
            existing_worker = getattr(context, "pipeline_comm_worker", None)
            if existing_worker is None:
                micro_pipeline_nccl_stream = torch.cuda.Stream(
                    device=probe_device,
                    priority=int(getattr(args, "tide_nccl_stream_priority", -1)),
                )
            else:
                micro_pipeline_nccl_stream = existing_worker.comm_stream
            micro_pipeline_worker = context.ensure_pipeline_comm_worker(
                buffer_count=int(getattr(args, "tide_pipeline_buffer_count", 2)),
                comm_stream=micro_pipeline_nccl_stream,
                require_tile_mask=(
                    str(getattr(args, "tide_tile_contribution_mode", "off")).lower() != "off"
                ),
            )
            micro_pipeline_nccl_stream = micro_pipeline_worker.comm_stream
            micro_pipeline = distributed_rasterization_pipeline(
                compute_stream=torch.cuda.current_stream(leaves["xyz"].device),
                comm_stream=micro_pipeline_nccl_stream,
                buffer_count=int(getattr(args, "tide_pipeline_buffer_count", 2)),
                capture_timeline=timeline_enabled,
                enable_timing=bool(metrics_writer.enabled),
                comm_worker=micro_pipeline_worker,
                batch_index=iteration,
            )
        layout_error = None
        batch_viewmats = None
        batch_Ks = None
        try:
            with tide_range("tide.cpu.micro.layout.local"):
                batch_viewmats = torch.stack(
                    [camera.world_view_transform.transpose(0, 1) for camera in batched_cameras],
                    dim=0,
                )
                batch_Ks = torch.stack([camera.K for camera in batched_cameras], dim=0)
                if batch_viewmats.ndim != 3 or batch_viewmats.shape[-2:] != (4, 4):
                    raise ValueError("Micro Pipeline camera viewmats must have shape [C,4,4]")
                if batch_Ks.ndim != 3 or batch_Ks.shape[-2:] != (3, 3):
                    raise ValueError("Micro Pipeline camera intrinsics must have shape [C,3,3]")
                if (
                    batch_viewmats.device != leaves["xyz"].device
                    or batch_Ks.device != leaves["xyz"].device
                ):
                    raise ValueError("Micro Pipeline camera tensors must be on the Gaussian CUDA device")
        except BaseException as error:
            layout_error = error
            micro_pipeline.abort()
        with tide_range("tide.comm.micro.layout_status"):
            _synchronize_rank_errors(
                context,
                phase="S1 Micro Pipeline local camera layout preparation",
                error=layout_error,
                group=getattr(context, "error_group", None),
            )
        layout_error = None
        try:
            with tide_range("tide.comm.micro.layout"):
                micro_pipeline_layout = _micro_pipeline_run(
                    "Micro Pipeline batch camera layout", prepare_distributed_camera_layout,
                    means=leaves["xyz"],
                    viewmats=batch_viewmats,
                    Ks=batch_Ks,
                    microbatch=microbatch,
                    participation_rows=participation_by_rank,
                )
        except BaseException as error:
            layout_error = error
            micro_pipeline.abort()
        with tide_range("tide.comm.micro.layout_status"):
            _synchronize_rank_errors(
                context,
                phase="S1 Micro Pipeline batch camera layout collective",
                error=layout_error,
                group=getattr(context, "error_group", None),
            )
    grad_zero_sample_due = metrics_writer.should_write_grad_zero(optimizer_step)
    partial_grad_sample_due = metrics_writer.should_write_partial_grad(optimizer_step)
    torch._tide_partial_grad_metrics_sample = bool(partial_grad_sample_due)
    partial_records_total = 0
    partial_records_all_zero = 0
    tile_contribution_mode = str(
        getattr(args, "tide_tile_contribution_mode", "off")
    ).lower()
    tile_alpha_threshold = float(
        getattr(args, "tide_tile_alpha_threshold", 1.0 / 255.0)
    )
    cuda_graph_mode = str(getattr(args, "tide_cuda_graph", "off")).lower()
    graph_fixed_shape_supported = (
        supports_fixed_shape_cuda_graph(pipeline_mode) if cuda_graph_mode != "off" else False
    )
    graph_cache = getattr(gaussians, "_tide_cuda_graph_cache", None)
    if (
        not isinstance(graph_cache, FixedShapeCudaGraphCache)
        or bool(graph_cache.enabled) != (cuda_graph_mode != "off")
    ):
        graph_cache = FixedShapeCudaGraphCache(enabled=cuda_graph_mode != "off")
        gaussians._tide_cuda_graph_cache = graph_cache
    graph_capture_allowed = (
        cuda_graph_mode == "render_loss_backward"
        and graph_fixed_shape_supported
        and not metrics_writer.enabled
        and not grad_zero_sample_due
        and not partial_grad_sample_due
        and not pair_overflow
    )
    if graph_cache.enabled and not graph_capture_allowed:
        graph_cache.eager_count += microbatch_count

    def pixel_step(cameras):
        if not graph_capture_allowed:
            return None
        return PixelGraphStep(
            graph_cache, active_rows=owner_active_rows,
            sh_degree=gaussians.active_sh_degree, pair_limit=projection_limit,
            targets=[camera.original_image for camera in cameras],
            loss_fn=torch_compiled_loss,
        )

    tile_pair_counts_for_metrics = []

    def record_tile_schedule(meta) -> None:
        if (
            not metrics_writer.enabled
            or str(getattr(args, "tide_tile_schedule", "heavy_first")).lower()
            != "heavy_first"
        ):
            return
        counts = meta.get("_tide_tile_pair_counts") if isinstance(meta, dict) else None
        if torch.is_tensor(counts) and counts.numel():
            tile_pair_counts_for_metrics.append(counts.detach().reshape(-1))

    projection_cull_survivor_mask = (
        torch.zeros((owner_active_rows,), dtype=torch.bool, device=probe_device)
        if grad_zero_sample_due
        else None
    )
    tile_survivor_mask = (
        torch.zeros((owner_active_rows,), dtype=torch.bool, device=probe_device)
        if grad_zero_sample_due
        else None
    )
    tile_mask_counts = (
        torch.zeros((5,), dtype=torch.long, device=probe_device)
        if grad_zero_sample_due
        else None
    )
    slot_capacity_blocks = int(
        retention_stats.get("gpu_slot_capacity_blocks", 0)
    )

    def camera_uids(cameras) -> List[int]:
        if cameras is None:
            return []
        return [
            int(getattr(camera, "uid", getattr(camera, "global_idx", -1)))
            for camera in cameras
        ]

    def debug_projection_input(
        *,
        phase: str,
        microbatch_index: int,
        cameras,
        scales: torch.Tensor,
        opacities: torch.Tensor,
    ) -> None:
        local_cameras = int(len(cameras))
        global_cameras = local_cameras * int(context.world_size)
        pair_upper_bound = participation_rows * global_cameras
        if pair_upper_bound > projection_limit:
            raise RuntimeError(
                "gsplat packed projection pair capacity exceeded: "
                f"rank={context.rank} phase={phase} "
                f"gaussians={participation_rows} "
                f"global_cameras={global_cameras} pairs={pair_upper_bound} "
                f"capacity={projection_limit}"
            )
        if int(optimizer_step) > 1 or microbatch_index != 0:
            return
        free_bytes, total_bytes = torch.cuda.mem_get_info(probe_device)
        with torch.no_grad():
            finite_xyz = bool(torch.isfinite(leaves["xyz"]).all().item())
            finite_scales = bool(torch.isfinite(scales).all().item())
            finite_opacities = bool(torch.isfinite(opacities).all().item())
            scale_min = float(scales.min().item())
            scale_max = float(scales.max().item())
            opacity_min = float(opacities.min().item())
            opacity_max = float(opacities.max().item())
        print(
            "[GSPROJ INPUT] "
            f"rank={context.rank} step={optimizer_step} phase={phase} "
            f"microbatch={microbatch_index} local_cameras={local_cameras} "
            f"global_cameras={global_cameras} active_blocks={len(active_blocks)} "
            f"resident_blocks={len(target_resident)} gaussians={participation_rows} "
            f"pair_upper_bound={pair_upper_bound} "
            f"finite_xyz={int(finite_xyz)} finite_scales={int(finite_scales)} "
            f"finite_opacities={int(finite_opacities)} "
            f"scale_range=[{scale_min:.9g},{scale_max:.9g}] "
            f"opacity_range=[{opacity_min:.9g},{opacity_max:.9g}] "
            f"allocated_gib={torch.cuda.memory_allocated(probe_device) / (1 << 30):.3f} "
            f"reserved_gib={torch.cuda.memory_reserved(probe_device) / (1 << 30):.3f} "
            f"free_gib={free_bytes / (1 << 30):.3f} "
            f"total_gib={total_bytes / (1 << 30):.3f} "
            f"camera_uids={camera_uids(cameras)}",
            flush=True,
        )

    def write_memory_point(
        *,
        phase: str,
        microbatch_index: int | None = None,
        cameras=None,
        error: BaseException | None = None,
    ) -> None:
        if not timeline_enabled:
            return
        point = {
            "active_gaussians": owner_active_rows,
            "collective_participation_gaussians": participation_rows,
            "uses_zero_opacity_sentinel": int(uses_sentinel),
            "rank_active_blocks": int(len(active_blocks)),
            "rank_resident_blocks": int(len(target_resident)),
            "gpu_slot_capacity_blocks": slot_capacity_blocks,
        }
        try:
            free_bytes, total_bytes = torch.cuda.mem_get_info(probe_device)
            point.update(
                {
                    "cuda_allocated_bytes": int(
                        torch.cuda.memory_allocated(probe_device)
                    ),
                    "cuda_reserved_bytes": int(
                        torch.cuda.memory_reserved(probe_device)
                    ),
                    "cuda_peak_allocated_bytes": int(
                        torch.cuda.max_memory_allocated(probe_device)
                    ),
                    "cuda_peak_reserved_bytes": int(
                        torch.cuda.max_memory_reserved(probe_device)
                    ),
                    "cuda_free_bytes": int(free_bytes),
                    "cuda_total_bytes": int(total_bytes),
                }
            )
        except Exception as snapshot_error:
            # Never hide the original CUDA OOM because a diagnostic query
            # itself failed after the allocator entered an error state.
            point["snapshot_error"] = (
                f"{type(snapshot_error).__name__}: {snapshot_error}"
            )
        if error is not None:
            point["status"] = "oom"
            point["error_type"] = type(error).__name__
            point["error_message"] = str(error)
        metrics_writer.write_memory_point(
            iteration=iteration,
            phase=phase,
            microbatch_index=microbatch_index,
            microbatch_count=microbatch_count,
            camera_uids=camera_uids(cameras),
            **point,
        )

    write_memory_point(phase="batch_start")

    if pipeline_mode == "micro":
        def _micro_pipeline_submit(microbatch_index: int, cameras, *, deadline):
            if micro_pipeline_layout is None:
                raise RuntimeError("Micro Pipeline batch camera layout is not initialized")
            scales, rotations, opacities = _transformed_leaves(gaussians, leaves)
            debug_projection_input(
                phase="gradient",
                microbatch_index=microbatch_index,
                cameras=cameras,
                scales=scales,
                opacities=opacities,
            )
            global_viewmats, global_Ks = micro_pipeline_layout.microbatch_cameras(
                microbatch_index
            )
            start = microbatch_index * microbatch
            handle = micro_pipeline.submit_projection(
                microbatch_index=microbatch_index,
                deadline=deadline,
                exchange_gaussian_ids=not context.micro_pipeline_native_runtime["c1_camera_ids_only"],
                means=leaves["xyz"],
                quats=rotations,
                scales=scales,
                opacities=opacities,
                colors=sh_coefficients,
                viewmats=batch_viewmats[start:start + microbatch],
                Ks=batch_Ks[start:start + microbatch],
                viewmats_global=global_viewmats,
                Ks_global=global_Ks,
                camera_centers=micro_pipeline_layout.microbatch_centers(microbatch_index),
                width=image_width,
                height=image_height,
                sh_degree=int(gaussians.active_sh_degree),
                backgrounds=backgrounds,
                near_plane=0.01,
                far_plane=1e10,
                radius_clip=float(getattr(args, "radius_clip", 0.0)),
                eps2d=0.3,
                tile_size=16,
                rasterize_mode="classic",
                N_world=micro_pipeline_layout.N_world,
                C_world=micro_pipeline_layout.microbatch_C_world,
            )
            return handle

        # Compile the actual Loss forward/backward for each camera shape on
        # independent leaves before measured Micro Pipeline stages. Gaussian .grad and
        # optimizer state are untouched. Subsequent batches reuse this cache.
        warmup_keys = getattr(gaussians, "_tide_micro_pipeline_loss_warmup_keys", set())
        with micro_pipeline_error_controller.operation("Micro Pipeline Loss shape warmup"):
            for camera in batched_cameras:
                target = camera.original_image
                key = (
                    image_height, image_width, str(probe_device),
                    leaves["xyz"].dtype, tuple(target.shape), target.dtype,
                    tuple(target.stride()),
                )
                if key in warmup_keys:
                    continue
                warmup_image = torch.zeros(
                    (3, image_height, image_width), device=probe_device,
                    dtype=leaves["xyz"].dtype, requires_grad=True,
                )
                warmup_loss = torch_compiled_loss(warmup_image, target)
                torch.autograd.grad(warmup_loss, warmup_image)
                warmup_done = torch.cuda.Event()
                warmup_done.record(micro_pipeline.compute_stream)
                warmup_done.synchronize()
                warmup_keys.add(key)
                del warmup_image, warmup_loss, warmup_done
        gaussians._tide_micro_pipeline_loss_warmup_keys = warmup_keys
        if timeline_enabled:
            torch.cuda.reset_peak_memory_stats()

        def _project_window_item(item, *, deadline):
            microbatch_index, cameras = item
            handle = _micro_pipeline_submit(microbatch_index, cameras, deadline=deadline)
            handle.start_forward_exchange(deadline=deadline)
            return handle

        def _image_window_item(item, handle, *, deadline):
            microbatch_index, cameras = item
            write_memory_point(
                phase="before_forward", microbatch_index=microbatch_index,
                cameras=cameras,
            )
            forward_submit_ns = time.perf_counter_ns() if timeline_enabled else None
            forward_start = handle.state["projection_start"]
            step = pixel_step(cameras)
            if step is None:
                rendered, _, meta = handle.wait_and_render(deadline=deadline)
            else:
                rendered, _, meta = handle.wait_and_render(deadline=deadline, tide_pixel_fn=step)
            record_tile_schedule(meta)
            forward_ranges.append(
                (forward_start, handle.render_done, forward_submit_ns, cameras)
            )
            projection_events = meta.get(PROJECTION_TIMING_FIX)
            if projection_events is not None:
                projection_event_pairs.append(projection_events)
            if grad_zero_sample_due:
                _mark_projection_cull_survivors(
                    projection_cull_survivor_mask, meta, owner_active_rows,
                )
                if tile_contribution_mode == "off":
                    tile_survivor_mask.copy_(projection_cull_survivor_mask)
                else:
                    _merge_owner_tile_survivors(
                        tile_survivor_mask, tile_mask_counts, meta,
                        owner_active_rows=owner_active_rows,
                        participation_rows=participation_rows,
                        uses_sentinel=uses_sentinel,
                    )
            if step is not None and step.gradients is not None:
                detached_losses.extend(step.losses)
                handle.intermediate_backward(
                    None, deadline=deadline, rgb_only=True, pixel_gradients=step.gradients,
                )
                return
            loss_start = torch.cuda.Event(enable_timing=True) if metrics_writer.enabled else None
            loss_end = torch.cuda.Event(enable_timing=True) if metrics_writer.enabled else None
            loss_submit_ns = time.perf_counter_ns() if timeline_enabled else None
            if metrics_writer.enabled:
                loss_start.record(micro_pipeline.compute_stream)
            with tide_range(
                f"Tide:S1:MB{microbatch_index}:Loss"
                f"|rank={context.rank},batch={iteration},slot={handle.slot},"
                f"tid={threading.get_native_id()},schedule={MICRO_PIPELINE_SCHEDULE_VERSION}"
            ):
                micro_losses = [
                    torch_compiled_loss(
                        rendered[local_index].permute(2, 0, 1).contiguous(),
                        camera.original_image,
                    )
                    for local_index, camera in enumerate(cameras)
                ]
            if metrics_writer.enabled:
                loss_end.record(micro_pipeline.compute_stream)
            loss_ranges.append((loss_start, loss_end, loss_submit_ns, cameras))
            detached_losses.extend(loss.detach() for loss in micro_losses)
            write_memory_point(
                phase="after_forward", microbatch_index=microbatch_index,
                cameras=cameras,
            )
            # This differentiation stops at independent C1 image leaves. Only
            # G below can accumulate into the shared Gaussian parameter leaves.
            handle.intermediate_backward(
                torch.stack(micro_losses).sum(), deadline=deadline, rgb_only=True,
            )

        def _final_window_item(item, handle, *, deadline):
            microbatch_index, cameras = item
            handle.final_backward(deadline=deadline)
            record = handle.snapshot()
            backward_ranges.append((
                record["intermediate_start"], record.get("final_end"),
                record.get("intermediate_submit_ns"), cameras,
            ))
            write_memory_point(
                phase="after_backward", microbatch_index=microbatch_index,
                cameras=cameras,
            )
            # Timing snapshots contain CUDA events and scalars, never tensors
            # from the completed projection or image computation graphs.
            micro_pipeline_records.append((record, cameras, microbatch_index))

        try:
            with torch.cuda.stream(micro_pipeline.compute_stream):
                run_micro_pipeline_windows(
                    [
                        (index, batched_cameras[start:start + microbatch])
                        for index, start in enumerate(
                            range(0, len(batched_cameras), microbatch)
                        )
                    ],
                    buffer_count=micro_pipeline.buffer_count,
                    controller=micro_pipeline_error_controller,
                    project=_project_window_item,
                    image_backward=_image_window_item,
                    final_backward=_final_window_item,
                )
        except BaseException as error:
            micro_pipeline.abort()
            micro_pipeline_error_controller.fail("Micro Pipeline fixed-window execution", error)
            raise

        drain_error = None
        try:
            _micro_pipeline_run("Micro Pipeline drain", micro_pipeline.drain)
        except BaseException as error:
            drain_error = error
            micro_pipeline.abort()
        _synchronize_rank_errors(
            context,
            phase="S1 Micro Pipeline drain",
            error=drain_error,
            group=micro_pipeline_error_group,
        )
        micro_pipeline.close()

    off_starts = () if pipeline_mode == "micro" else range(0, len(batched_cameras), microbatch)
    for microbatch_index, start in enumerate(off_starts):
        cameras = batched_cameras[start:start + microbatch]
        render_inputs = None
        local_error = None
        try:
            render_inputs = _transformed_leaves(gaussians, leaves)
        except BaseException as error:
            local_error = error
        _synchronize_rank_errors(
            context,
            phase=f"S1 microbatch {microbatch_index} render preparation",
            error=local_error,
        )
        scales, rotations, opacities = render_inputs

        local_error = None
        try:
            write_memory_point(
                phase="before_forward",
                microbatch_index=microbatch_index,
                cameras=cameras,
            )
            debug_projection_input(
                phase="gradient",
                microbatch_index=microbatch_index,
                cameras=cameras,
                scales=scales,
                opacities=opacities,
            )
            forward_submit_ns = time.perf_counter_ns() if timeline_enabled else None
            forward_start = torch.cuda.Event(enable_timing=True) if metrics_writer.enabled else None
            forward_end = torch.cuda.Event(enable_timing=True) if metrics_writer.enabled else None
            if metrics_writer.enabled:
                forward_start.record()
            step = pixel_step(cameras)
            with tide_range("tide.cpu.projection.submit"):
                rendered, _, meta = distributed_rasterize(
                    tide_pixel_fn=step,
                    means=leaves["xyz"],
                    quats=rotations,
                    scales=scales,
                    opacities=opacities,
                    sh_coefficients=sh_coefficients,
                    cameras=cameras,
                    width=image_width,
                    height=image_height,
                    sh_degree=gaussians.active_sh_degree,
                    background=backgrounds,
                    radius_clip=float(getattr(args, "radius_clip", 0.0)),
                )
            record_tile_schedule(meta)
            if metrics_writer.enabled:
                forward_end.record()
            forward_ranges.append(
                (forward_start, forward_end, forward_submit_ns, cameras)
            )
            loss_start = torch.cuda.Event(enable_timing=True) if metrics_writer.enabled else None
            loss_end = torch.cuda.Event(enable_timing=True) if metrics_writer.enabled else None
            if metrics_writer.enabled:
                loss_start.record()
            if step is not None and step.gradients is not None:
                micro_losses = step.losses
            else:
                micro_losses = [
                    torch_compiled_loss(
                        rendered[local_index].permute(2, 0, 1).contiguous(), camera.original_image
                    )
                    for local_index, camera in enumerate(cameras)
                ]
            if metrics_writer.enabled:
                loss_end.record()
            loss_ranges.append(
                (loss_start, loss_end, forward_submit_ns, cameras)
            )

            projection_events = meta.get(PROJECTION_TIMING_FIX)
            if projection_events is not None:
                projection_event_pairs.append(projection_events)
            if grad_zero_sample_due:
                _mark_projection_cull_survivors(
                    projection_cull_survivor_mask,
                    meta,
                    owner_active_rows,
                )
                if tile_contribution_mode == "off":
                    tile_survivor_mask.copy_(projection_cull_survivor_mask)
                else:
                    _merge_owner_tile_survivors(
                        tile_survivor_mask,
                        tile_mask_counts,
                        meta,
                        owner_active_rows=owner_active_rows,
                        participation_rows=participation_rows,
                        uses_sentinel=uses_sentinel,
                    )
            detached_losses.extend(loss.detach() for loss in micro_losses)
            write_memory_point(
                phase="after_forward",
                microbatch_index=microbatch_index,
                cameras=cameras,
            )
        except BaseException as error:
            local_error = error
            if isinstance(error, torch.OutOfMemoryError):
                write_memory_point(
                    phase="oom",
                    microbatch_index=microbatch_index,
                    cameras=cameras,
                    error=error,
                )
        _synchronize_rank_errors(
            context,
            phase=f"S1 microbatch {microbatch_index} forward",
            error=local_error,
        )

        local_error = None
        try:
            backward_submit_ns = time.perf_counter_ns() if timeline_enabled else None
            backward_start = torch.cuda.Event(enable_timing=True) if metrics_writer.enabled else None
            backward_end = torch.cuda.Event(enable_timing=True) if metrics_writer.enabled else None
            if metrics_writer.enabled:
                backward_start.record()
            if step is not None and step.gradients is not None:
                step.backward()
            else:
                torch.stack(micro_losses).sum().backward()
            if partial_grad_sample_due:
                partial_total, partial_all_zero = consume_partial_gradient_metrics(meta)
                partial_records_total += int(partial_total)
                partial_records_all_zero += int(partial_all_zero)
            if metrics_writer.enabled:
                backward_end.record()
            backward_ranges.append(
                (backward_start, backward_end, backward_submit_ns, cameras)
            )
            write_memory_point(
                phase="after_backward",
                microbatch_index=microbatch_index,
                cameras=cameras,
            )
        except BaseException as error:
            local_error = error
            if isinstance(error, torch.OutOfMemoryError):
                write_memory_point(
                    phase="oom",
                    microbatch_index=microbatch_index,
                    cameras=cameras,
                    error=error,
                )
        _synchronize_rank_errors(
            context,
            phase=f"S1 microbatch {microbatch_index} backward",
            error=local_error,
        )
        del (
            rendered,
            meta,
            step,
            micro_losses,
            scales,
            rotations,
            opacities,
            render_inputs,
        )

    del sh_coefficients, backgrounds
    if not detached_losses:
        raise RuntimeError("Distributed TideGS produced no local losses")

    sparse_error = None
    grad_zero_record = None
    grad_sample_payload = None
    try:
        with tide_range("tide.cpu.gradient.sparse_prepare"):
            owner_grad_components = {
                name: (
                    torch.zeros_like(leaves[name])
                    if leaves[name].grad is None
                    else leaves[name].grad
                )
                for name in _LEAF_NAMES
            }
            if grad_zero_sample_due:
                with tide_range("tide.cpu.gradient.sparsity_sample"):
                    grad_profile = collect_gradient_sparsity(
                        owner_grad_components,
                        projection_cull_survivor_mask,
                        tile_survivor_mask,
                        active_sh_degree=int(gaussians.active_sh_degree),
                        tile_mode=tile_contribution_mode,
                        tile_counts=tile_mask_counts,
                        near_zero_threshold=metrics_writer.grad_near_zero_threshold,
                        sample_rows=metrics_writer.grad_sample_rows,
                        chunk_rows=metrics_writer.grad_stats_chunk_rows,
                    )
                    grad_zero_record, grad_sample_payload = build_gradient_sparsity_records(
                        grad_profile,
                        GRAD_METRIC_VALUE_FIELDS,
                        active_local_ids,
                        tile_survivor_mask,
                        iteration=iteration,
                        optimizer_step=optimizer_step,
                        active_sh_degree=int(gaussians.active_sh_degree),
                        near_zero_threshold=metrics_writer.grad_near_zero_threshold,
                        tile_mode=tile_contribution_mode,
                        tile_alpha_threshold=tile_alpha_threshold,
                    )
            gradient_active = (
                grad_profile["touched_rows"]
                if grad_zero_sample_due
                else _touched_component_rows(
                    owner_grad_components,
                    owner_active_rows,
                    active_local_ids.device,
                )
            )
            trusted_gradient_local = TrustedSparseLocalIds.from_active_rows(
                active_local_ids, gradient_active, manager)
            if isinstance(trusted_gradient_local, TrustedSparseLocalIds):
                sparse_grad_components = owner_grad_components
            else:
                sparse_grad_components = {
                    name: grad.index_select(0, gradient_active).contiguous()
                    for name, grad in owner_grad_components.items()
                }
            del owner_grad_components
    except BaseException as error:
        sparse_error = error
    _synchronize_rank_errors(
        context,
        phase="sparse gradient preparation",
        error=sparse_error,
    )
    if grad_zero_sample_due:
        with tide_range("tide.cpu.gradient.sample_emit"):
            metrics_writer.write_grad_zero(grad_zero_record)
            metrics_writer.write_grad_sample(grad_sample_payload)
    if partial_grad_sample_due:
        metrics_writer.write_partial_grad(
            iteration=iteration,
            optimizer_step=optimizer_step,
            partial_records_total=partial_records_total,
            partial_records_all_zero=partial_records_all_zero,
        )

    with phase('wall_opt_step_ms'):
        optimizer_start = torch.cuda.Event(enable_timing=True) if metrics_writer.enabled else None
        optimizer_end = torch.cuda.Event(enable_timing=True) if metrics_writer.enabled else None
        if metrics_writer.enabled:
            optimizer_start.record()
        step_error = None
        try:
            with tide_range(f"Tide:S1:Optimizer:{optimizer_algorithm}"):
                step_stats = optimizer.step(
                    iteration=iteration,
                    gaussians=gaussians,
                    sparse_grad_local_ids=trusted_gradient_local,
                    sparse_grad_components=sparse_grad_components,
                )
        except BaseException as error:
            step_error = error
    sync_step_done_mono_ns = time.monotonic_ns()
    if metrics_writer.enabled:
        optimizer_end.record()
    _synchronize_rank_errors(
        context,
        phase="Adam optimizer step",
        error=step_error,
    )
    gaussians._tide_global_optimizer_step = optimizer_step
    updated_blocks = list(step_stats.get("updated_block_ids", []))
    with tide_range("tide.cpu.writeback.mark_dirty"):
        state.mark_dirty_blocks(updated_blocks, iteration=iteration)
    _sync_bounds(
        context=context,
        storage_adapter=storage_adapter,
        manager=manager,
        updated_blocks=updated_blocks,
    )
    retention_error = None
    try:
        with phase('wall_bounds_retention_ms'):
            with tide_range("tide.cpu.retention.prepare"):
                manager.prepare_for_retention()
            # Gloo phase checks do not fence CUDA. Wait on the producer of the
            # optimizer timing events and bounds mirror, even on an empty rank.
            with tide_range("tide.wait.retention.stream"):
                torch.cuda.current_stream(manager.device).synchronize()
    except BaseException as error:
        retention_error = error
    with tide_range("tide.comm.retention.status"):
        _synchronize_rank_errors(
            context,
            phase="retention preparation",
            error=retention_error,
        )

    with phase('wall_bounds_retention_ms'):
        h2d_events = retention_stats.get("h2d_events")
        h2d_ms = (
            float(h2d_events[0].elapsed_time(h2d_events[1]))
            if metrics_writer.enabled and h2d_events is not None
            else 0.0
        )
        cache_after = cache.get_io_counters()
        # Read worker-owned error counters without walking the SSD state index.
        optimizer_state_stats = optimizer.get_light_error_counts()
        take_prefetch_metrics = getattr(optimizer, "take_state_prefetch_metrics", None)
        state_prefetch_metrics = (
            dict(take_prefetch_metrics(iteration) or {})
            if callable(take_prefetch_metrics) and optimizer._state_prefetch_manager is not None else {}
        )
        metrics_writer.write_state_prefetch_timeline(optimizer)

        async_plan_metrics = {}
        async_plan_handle = getattr(gaussians, "_tide_async_plan_handle", None)
        if async_plan_handle is not None:
            peek = getattr(async_plan_handle, "metrics_if_ready", None)
            if callable(peek):
                async_plan_metrics = dict(peek() or {})

    def cache_delta(name):
        return float(cache_after.get(name, 0)) - float(cache_before.get(name, 0))

    # ``block_reader.read_batch`` covers RAM-cache lookup and CPU packing in
    # addition to any storage wait.  Record that full foreground path
    # separately from direct SSD misses and waits for an N+1 prefetch to
    # become cache-ready.
    ssd_urgent_read_ms = cache_delta("urgent_storage_read_time") * 1000.0
    prefetch_inflight_wait_ms = cache_delta("inflight_wait_time") * 1000.0

    event_offsets = {}
    projection_ms = forward_ms = loss_ms = backward_ms = 0.0
    optimizer_ms = train_ms = 0.0
    c2_wait_ms = micro_pipeline_wait_ms = 0.0
    micro_pipeline_metadata_ms = micro_pipeline_payload_ms = micro_pipeline_render_ms = 0.0
    backward_stage_ms = dict.fromkeys(
        ("IntermediateGrad", "C2", "FinalGrad", "AccumulateGrad"), 0.0
    )
    if metrics_writer.enabled:
        with phase('wall_bounds_retention_ms'), tide_range("tide.cpu.metrics.cuda_timing"):
            projection_ms = sum(
                projection_elapsed_ms({PROJECTION_TIMING_FIX: events})
                for events in projection_event_pairs
            )
            loss_ms = sum(float(start.elapsed_time(end)) for start, end, _, _ in loss_ranges)
            optimizer_ms = float(optimizer_start.elapsed_time(optimizer_end))
            if pipeline_mode != "micro":
                forward_ms = sum(float(start.elapsed_time(end)) for start, end, _, _ in forward_ranges)
                backward_ms = sum(float(start.elapsed_time(end)) for start, end, _, _ in backward_ranges)
                train_ms = forward_ms + loss_ms + backward_ms + optimizer_ms
            else:
                for record, _, _ in micro_pipeline_records:
                    timing = micro_pipeline.timing_from_snapshot(record, fields=(
                        "c2_wait_ms", "c1_wait_ms", "c1_metadata_ms", "c1_payload_ms", "render_ms",
                    ))
                    c2_wait_ms += timing.get("c2_wait_ms", 0.0)
                    micro_pipeline_wait_ms += timing.get("c1_wait_ms", 0.0)
                    micro_pipeline_metadata_ms += timing.get("c1_metadata_ms", 0.0)
                    micro_pipeline_payload_ms += timing.get("c1_payload_ms", 0.0)
                    micro_pipeline_render_ms += timing.get("render_ms", 0.0)
                gpu_anchor = micro_pipeline_records[0][0]["projection_start"]
                forward_ms = cuda_interval_union_ms(
                    gpu_anchor, [(s, e) for s, e, _, _ in forward_ranges], offsets=event_offsets)
                backward_ms = cuda_interval_union_ms(
                    gpu_anchor, [(s, e) for s, e, _, _ in backward_ranges], offsets=event_offsets)
                explicit_stages = {
                    "IntermediateGrad": ("intermediate_start", "intermediate_end"),
                    "C2": ("c2_payload_start", "c2_payload_end"),
                    "FinalGrad": ("final_start", "final_end"),
                }
                for stage in backward_stage_ms:
                    if stage == "AccumulateGrad" and not timeline_enabled:
                        # This stage has no standalone event outside MicrobatchTrace.
                        backward_stage_ms[stage] = None
                        continue
                    explicit = explicit_stages.get(stage)
                    backward_stage_ms[stage] = cuda_interval_union_ms(
                        gpu_anchor,
                        [
                            (span["start_event"], span["end_event"])
                            for record, _, _ in micro_pipeline_records
                            for span in record.get("backward_trace", [])
                            if span["stage"] == stage and span["complete"]
                        ] + [
                            (record[explicit[0]], record[explicit[1]])
                            for record, _, _ in micro_pipeline_records
                            if explicit is not None
                            and record.get(explicit[0]) is not None
                            and record.get(explicit[1]) is not None
                        ],
                        offsets=event_offsets,
                    )
                # Forward request intervals overlap in Micro Pipeline. Adding them (and then
                # adding backward again) overstates covered training time.
                train_ms = cuda_interval_union_ms(
                    gpu_anchor,
                    [(entry[0], entry[1]) for ranges in (
                        forward_ranges, loss_ranges, backward_ranges,
                    ) for entry in ranges] + [(optimizer_start, optimizer_end)],
                    offsets=event_offsets,
                )
    if timeline_enabled:
        with tide_range("tide.cpu.metrics.timeline_emit"):
            anchor_event = None
            anchor_host_ns = None
            if pipeline_mode == "micro" and micro_pipeline_records:
                anchor_record = micro_pipeline_records[0][0]
                anchor_event = anchor_record.get("projection_start")
                anchor_host_ns = int(anchor_record.get("projection_submit_ns", 0))
            elif forward_ranges:
                anchor_event = forward_ranges[0][0]
                anchor_host_ns = int(forward_ranges[0][2] or 0)

            def _event_span(start_event, end_event):
                if anchor_event is None or start_event is None or end_event is None:
                    return None
                try:
                    start_ns = anchor_host_ns + round(
                        cuda_event_offset_ms(anchor_event, start_event, event_offsets) * 1e6
                    )
                    end_ns = anchor_host_ns + round(
                        cuda_event_offset_ms(anchor_event, end_event, event_offsets) * 1e6
                    )
                    return start_ns, end_ns
                except RuntimeError:
                    return None

            def _write_cuda_ranges(name, lane, ranges, detail=None):
                for microbatch_index, (start_event, end_event, _, cameras) in enumerate(
                    ranges
                ):
                    span = _event_span(start_event, end_event)
                    if span is None:
                        continue
                    metrics_writer.write_timeline_event(
                        name=(
                            name(microbatch_index)
                            if callable(name)
                            else name
                        ),
                        lane=lane,
                        start_ns=span[0],
                        end_ns=span[1],
                        iteration=iteration,
                        timing_source="cuda_event_relative_to_batch_anchor",
                        detail=detail,
                        microbatch_index=microbatch_index,
                        microbatch_count=microbatch_count,
                        camera_uids=camera_uids(cameras),
                        thread_id=threading.get_native_id(),
                        thread_role="main",
                        pipeline_mode=pipeline_mode,
                        batch_index=iteration,
                        schedule_version=(MICRO_PIPELINE_SCHEDULE_VERSION if pipeline_mode == "micro" else "off"),
                        pipeline_buffer_slot=(
                            microbatch_index % micro_pipeline.buffer_count
                            if pipeline_mode == "micro" else None
                        ),
                        slot=(
                            microbatch_index % micro_pipeline.buffer_count
                            if pipeline_mode == "micro" else None
                        ),
                        communication_sequence=-1,
                    )

            def _write_cuda_event(
                *,
                name,
                lane,
                start_event,
                end_event,
                detail=None,
                **fields,
            ):
                span = _event_span(start_event, end_event)
                if span is None:
                    return
                metrics_writer.write_timeline_event(
                    name=name,
                    lane=lane,
                    start_ns=span[0],
                    end_ns=span[1],
                    iteration=iteration,
                    timing_source="cuda_event_relative_to_batch_anchor",
                    detail=detail,
                    **fields,
                )

            if pipeline_mode == "micro":
                for record, cameras, microbatch_index in micro_pipeline_records:
                    spans = (
                        ("Projection", "gpu", record.get("projection_start"), record.get("projection_end")),
                        ("C1:Wait", "nccl", record.get("c1_wait_start"), record.get("c1_wait_end")),
                        ("C1:Metadata", "nccl", record.get("metadata_start"), record.get("metadata_end")),
                        ("C1:Payload", "nccl", record.get("payload_start"), record.get("payload_end")),
                        ("Render", "gpu", record.get("render_start"), record.get("render_done")),
                        ("IntermediateGrad", "gpu", record.get("intermediate_start"), record.get("intermediate_end")),
                        ("C2:Wait", "nccl", record.get("c2_wait_start"), record.get("c2_wait_end")),
                        ("C2:Payload", "nccl", record.get("c2_payload_start"), record.get("c2_payload_end")),
                        ("FinalGrad", "gpu", record.get("final_start"), record.get("final_end")),
                    )
                    for suffix, lane, start_event, end_event in spans:
                        span = _event_span(start_event, end_event)
                        if span is None:
                            continue
                        comm_stage = suffix.split(":", 1)[0]
                        worker_span = next((
                            value for value in record.get("cpu_trace", [])
                            if value.get("name") == f"{comm_stage}:Worker"
                        ), {})
                        metrics_writer.write_timeline_event(
                            name=f"Tide:S1:MB{microbatch_index}:{suffix}",
                            lane=lane,
                            start_ns=span[0],
                            end_ns=span[1],
                            iteration=iteration,
                            timing_source="cuda_event_relative_to_batch_anchor",
                            microbatch_index=microbatch_index,
                            microbatch_count=microbatch_count,
                            pipeline_buffer_slot=int(record["pipeline_buffer_slot"]),
                            pipeline_mode=pipeline_mode,
                            batch_index=iteration,
                            slot=int(record["pipeline_buffer_slot"]),
                            schedule_version=MICRO_PIPELINE_SCHEDULE_VERSION,
                            thread_id=worker_span.get("thread_id", threading.get_native_id()),
                            thread_role="comm" if worker_span else "main",
                            stream_id=int((micro_pipeline_nccl_stream if worker_span
                                           else micro_pipeline.compute_stream).cuda_stream),
                            communication_sequence=worker_span.get("communication_sequence", -1),
                            camera_uids=camera_uids(cameras),
                            stage=suffix,
                            scope="stage",
                        )
                    for cpu_span in record.get("cpu_trace", []):
                        fields = dict(cpu_span)
                        name = fields.pop("name")
                        start_ns = fields.pop("start_ns")
                        end_ns = fields.pop("end_ns")
                        fields.update(
                            microbatch_index=microbatch_index,
                            pipeline_buffer_slot=int(record["pipeline_buffer_slot"]),
                            schedule_version=MICRO_PIPELINE_SCHEDULE_VERSION,
                        )
                        metrics_writer.write_timeline_event(
                            name=f"Tide:S1:MB{microbatch_index}:{name}", lane="cpu",
                            start_ns=start_ns, end_ns=end_ns, iteration=iteration, **fields,
                        )
                    for node_index, node_span in enumerate(record.get("backward_trace", [])):
                        if not node_span["complete"]:
                            continue
                        _write_cuda_event(
                            name=f"Tide:S1:MB{microbatch_index}:{node_span['stage']}",
                            lane="nccl" if node_span["stage"] == "C2" else "gpu",
                            start_event=node_span["start_event"],
                            end_event=node_span["end_event"],
                            microbatch_index=microbatch_index,
                            microbatch_count=microbatch_count,
                            camera_uids=camera_uids(cameras),
                            stage=node_span["stage"],
                            scope="autograd_node",
                            node_index=node_index,
                            node_name=node_span["node_name"],
                            stream_id=node_span["stream_id"],
                            timing_kind=node_span["timing_kind"],
                            thread_id=node_span.get("thread_id"),
                            thread_role=node_span.get("thread_role", "autograd"),
                            pipeline_mode=pipeline_mode,
                            batch_index=iteration,
                            slot=int(record["pipeline_buffer_slot"]),
                            pipeline_buffer_slot=int(record["pipeline_buffer_slot"]),
                            communication_sequence=-1,
                            schedule_version=MICRO_PIPELINE_SCHEDULE_VERSION,
                            detail=("includes_collective_readiness_wait"
                                    if node_span["stage"] == "C2" else None),
                        )
                _write_cuda_ranges(
                    lambda index: f"Tide:S1:MB{index}:Loss",
                    "gpu",
                    loss_ranges,
                )
            else:
                _write_cuda_ranges(
                    "gaussian_cull_forward",
                    "gpu",
                    forward_ranges,
                    detail="includes_projection_cull",
                )
                _write_cuda_ranges("Loss", "gpu", loss_ranges)
            if pipeline_mode != "micro":
                _write_cuda_ranges("Backward", "gpu", backward_ranges)
            _write_cuda_event(
                name=(f"Tide:S1:Optimizer:{optimizer_algorithm}"
                      if pipeline_mode == "micro" else optimizer_algorithm),
                lane="gpu",
                start_event=optimizer_start,
                end_event=optimizer_end,
                stage="Optimizer",
                scope="batch",
            )
            h2d_events = retention_stats.get("h2d_events")
            if h2d_events is not None:
                _write_cuda_event(
                    name="gaussian_materialize_h2d",
                    lane="gpu",
                    start_event=h2d_events[0],
                    end_event=h2d_events[1],
                    bytes=int(retention_stats.get("h2d_bytes", 0)),
                    detail="h2d_plus_gpu_unpack",
                )
    optimizer_timing = optimizer.take_state_timing_deltas()
    tile_summary = tile_load_summary(
        torch.cat(tile_pair_counts_for_metrics).cpu().tolist()
        if tile_pair_counts_for_metrics else ()
    )
    metrics_row = {
        "iteration": iteration,
        **state_prefetch_metrics,
        "bg_state_target_iter": iteration,
        "optimizer_algorithm": optimizer_algorithm,
        "optimizer_step": optimizer_step,
        "local_cameras": len(batched_cameras),
        "requested_microbatch": int(requested_microbatch),
        "effective_microbatch": int(microbatch),
        "pair_upper_bound": int(pair_upper_bound),
        "pair_overflow_fallback": int(pair_overflow),
        "cuda_graph_mode": str(cuda_graph_mode),
        "cuda_graph_fixed_shape_supported": int(graph_fixed_shape_supported),
        "cuda_graph_capture_count": int(graph_cache.capture_count),
        "cuda_graph_replay_count": int(graph_cache.replay_count),
        "cuda_graph_eager_count": int(graph_cache.eager_count),
        "cuda_graph_capture_failures": int(graph_cache.capture_failures),
        **tile_summary,
        "cap_uncapped_active_set": int(str(getattr(args, "paper_resident_selection_policy", "")) == "passthrough_active_set"),
        "cap_global_blocks": int(args.paper_resident_capacity_blocks),
        "cap_per_rank_blocks": 0,
        "blk_rank_active_missing": len(plan.rank_active_blocks[context.rank]) - len(active_blocks),
        "blk_rank_inactive_resident": len(target_resident) - len(active_blocks),
        "cap_opt_slot_blocks": int(getattr(optimizer, "_allocated_slots", 0)),
        "mem_cuda_alloc_bytes": int(torch.cuda.memory_allocated(probe_device)),
        "mem_cuda_reserved_bytes": int(torch.cuda.memory_reserved(probe_device)),
        "mem_cuda_peak_alloc_bytes": int(torch.cuda.max_memory_allocated(probe_device)),
        "mem_cuda_peak_reserved_bytes": int(torch.cuda.max_memory_reserved(probe_device)),
        "blk_global_active": len(plan.global_active_blocks),
        "blk_global_resident": len(plan.global_resident_blocks),
        "blk_global_active_resident": (
            plan.active_resident_count if plan.active_resident_count is not None
            else len(set(plan.global_active_blocks).intersection(plan.global_resident_blocks))
        ),
        "blk_pred_stream_in": int(plan.predicted_stream_in_blocks),
        "blk_pred_missing": plan.prediction_missing_blocks,
        "blk_pred_extra": plan.prediction_extra_blocks,
        "blk_pred_replanned": int(plan.prediction_replanned),
        "bg_plan_resolution": plan.plan_resolution,
        "bg_plan_repair_ms": float(plan.prediction_repair_ms),
        "bg_plan_exact_ms": float(plan.prediction_exact_plan_ms),
        "blk_rank_active": len(active_blocks),
        "blk_rank_grad_active": (
            len(active_blocks) if plan.rank_gradient_active_blocks is plan.rank_active_blocks
            else len(target_resident.intersection(plan.rank_gradient_active_blocks[context.rank]))
        ),
        "blk_rank_resident": len(target_resident),
        "blk_cold_admitted": int(retention_stats.get("cold_count", 0)),
        "blk_retained": int(retention_stats.get("hotspot_count", 0)),
        "cap_gpu_slot_blocks": int(
            retention_stats.get("gpu_slot_capacity_blocks", 0)
        ),
        "cap_gpu_slot_growth_blocks": int(
            retention_stats.get("gpu_slot_growth_blocks", 0)
        ),
        "gs_owner_active": owner_active_rows,
        "gs_collective_participating": participation_rows,
        "gs_zero_opacity_sentinel": int(uses_sentinel),
        "gs_touched": int(gradient_active.numel()),
        "blk_updated": int(step_stats.get("updated_blocks", 0)),
        "gs_opt_touched_rows": int(step_stats.get("touched_rows", 0)),
        "gs_opt_cold_rows": int(step_stats.get("cold_rows", 0)),
        "err_state_encode_count": int(optimizer_state_stats.get("encode_errors", 0)),
        "err_owner_violation_count": int(optimizer_state_stats.get("owner_violations", 0)),
        "gs_clipped_values": int(step_stats.get("clipped_values", 0)),
        "bg_plan_cull_wall_ms": float(plan.block_cull_ms),
        "bg_plan_cull_backend": str(plan.block_cull_backend),
        "bg_plan_cull_gpu_kernel_ms": float(plan.block_cull_gpu_kernel_ms),
        "bg_plan_cull_gpu_d2h_ms": float(plan.block_cull_gpu_d2h_ms),
        "blk_cull_cache_hit_cams": int(
            plan.block_cull_cache_hit_cameras
        ),
        "blk_cull_gpu_cams": int(plan.block_cull_gpu_cameras),
        "blk_cull_output": int(plan.block_cull_output_blocks),
        "gpu_stage_param_h2d_ms": h2d_ms,
        "bg_plan_preview_ms": float(
            async_plan_metrics.get("plan_preview_snapshot_ms", 0.0)
        ),
        "bg_plan_cpu_select_ms": float(
            async_plan_metrics.get("plan_cpu_background_ms", 0.0)
        ),
        "bg_plan_publish_ms": float(
            async_plan_metrics.get("plan_publish_ms", 0.0)
        ),
        "bg_plan_ready_in_compute": int(
            async_plan_metrics.get("plan_ready_during_compute", 0)
        ),
        "sub_param_ssd_urgent_ms": ssd_urgent_read_ms,
        "sub_param_inflight_wait_ms": prefetch_inflight_wait_ms,
        "sub_param_cpu_pack_ms": float(
            retention_stats.get("cpu_materialize_ms", 0.0)
        ),
        "blk_param_ssd_urgent": cache_delta("urgent_storage_read_blocks"),
        "xfer_param_ssd_urgent_bytes": cache_delta("ssd_bytes_read_urgent"),
        "blk_param_ram_hit": max(
            0,
            int(retention_stats.get("cold_count", 0))
            - int(cache_delta("urgent_storage_read_blocks")),
        ),
        "blk_param_inflight_wait": int(cache_delta("inflight_wait_blocks")),
        "xfer_param_admit_h2d_bytes": int(retention_stats.get("h2d_bytes", 0)),
        "gpu_union_forward_ms": forward_ms,
        "gpu_stage_loss_ms": loss_ms,
        "pipeline_mode": pipeline_mode,
        "gpu_stage_c1_wait_ms": micro_pipeline_wait_ms,
        "gpu_stage_c1_metadata_ms": micro_pipeline_metadata_ms,
        "gpu_stage_c1_payload_ms": micro_pipeline_payload_ms,
        "gpu_stage_render_ms": micro_pipeline_render_ms,
        "gpu_stage_grad_interm_ms": backward_stage_ms["IntermediateGrad"],
        "gpu_stage_c2_ms": backward_stage_ms["C2"],
        "gpu_stage_c2_wait_ms": c2_wait_ms if pipeline_mode == "micro" else None,
        "gpu_stage_grad_final_ms": backward_stage_ms["FinalGrad"],
        "gpu_stage_proj_cull_ms": projection_ms,
        "gpu_union_backward_ms": backward_ms,
        "gpu_stage_opt_ms": optimizer_ms,
        "gpu_union_train_ms": train_ms,
        "sub_state_encode_backpressure_ms": optimizer_timing.get("encode_backpressure_ms"),
        "sub_state_encode_wait_ms": optimizer_timing.get("encode_wait_ms"),
    }
    with phase('wall_bounds_retention_ms'), tide_range("tide.cpu.metrics.io_emit"):
        io_events = cache.drain_io_events()
        for io_event in io_events:
            if (
                io_event.get("operation")
                in {"gpu_d2h", "cpu_cache_commit", "ssd_write_async", "ssd_write_sync"}
                and io_event.get("origin_iteration") is None
            ):
                # State-extent writebacks can be emitted without an origin tag;
                # attribute them to the batch that drains them, as the legacy
                # path already does.
                io_event["origin_iteration"] = iteration
        metrics_writer.write_io_events(io_events)
    from .distributed_metrics import canonical_batch_row
    metrics_row = canonical_batch_row(metrics_row)
    for field, source in (("bg_plan_preview_ms", "plan_preview_snapshot_ms"),
                          ("bg_plan_cpu_select_ms", "plan_cpu_background_ms"),
                          ("bg_plan_publish_ms", "plan_publish_ms"),
                          ("bg_plan_ready_in_compute", "plan_ready_during_compute")):
        metrics_row[field] = async_plan_metrics.get(source)
    if optimizer._state_prefetch_manager is None:
        for field in tuple(metrics_row):
            if field.startswith("bg_state_"):
                metrics_row[field] = None
    if pipeline_mode != "micro":
        for field in ("gpu_stage_c1_metadata_ms", "gpu_stage_c1_payload_ms", "gpu_stage_c1_wait_ms",
                      "gpu_stage_render_ms", "gpu_stage_grad_interm_ms", "gpu_stage_c2_ms",
                      "gpu_stage_grad_final_ms"):
            metrics_row[field] = None
    if h2d_events is None:
        metrics_row["gpu_stage_param_h2d_ms"] = None
    if str(plan.block_cull_backend) != "gpu":
        metrics_row["bg_plan_cull_gpu_kernel_ms"] = None
        metrics_row["bg_plan_cull_gpu_d2h_ms"] = None
    metrics_row.update(transfer_bytes)
    metrics_row.update(optimizer.take_transfer_bytes())
    metrics_row.update(sync_compute_ready_mono_ns=sync_compute_ready_mono_ns,
                       sync_step_done_mono_ns=sync_step_done_mono_ns)
    if metrics_holder is not None:
        metrics_holder.update(metrics_row)

    gaussians._tide_distributed_last_step = {
        **step_stats,
        "rank": context.rank,
        "local_cameras": len(batched_cameras),
        "requested_microbatch": int(requested_microbatch),
        "effective_microbatch": int(microbatch),
        "pair_upper_bound": int(pair_upper_bound),
        "pair_overflow_fallback": int(pair_overflow),
        "resident_blocks": len(target_resident),
        "active_blocks": len(active_blocks),
        "gradient_participation_rows": int(gradient_active.numel()),
        "collective_participation_rows": participation_rows,
        "uses_zero_opacity_sentinel": uses_sentinel,
        "cuda_graph_fixed_shape_supported": int(graph_fixed_shape_supported),
        "cuda_graph_capture_count": graph_cache.capture_count,
        "cuda_graph_replay_count": graph_cache.replay_count,
        "cuda_graph_eager_count": graph_cache.eager_count,
        "cuda_graph_capture_failures": graph_cache.capture_failures,
        "cuda_graph_warmup_count": graph_cache.warmup_count,
        "cuda_graph_capacity_misses": graph_cache.capacity_misses,
    }
    return detached_losses, list(range(len(batched_cameras))), float(owner_active_rows)
