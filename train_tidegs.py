import os
from strategies.tide_engine.phase_clock import PhaseClock, phase as clock_phase
from utils import scaling_diag
from strategies.tide_engine.rank_topology import write_rank_topology
import sys
import json
import csv
import gc
import hashlib
import time
import threading
import psutil
import numpy as np
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import torch
import torch.multiprocessing
from tqdm import tqdm

from utils.mem_monitor import MemMonitor
from utils.camera_batch_prefetcher import CameraBatchPrefetcher
from argparse import ArgumentParser
from arguments import (
    AuxiliaryParams,
    ModelParams,
    PipelineParams,
    OptimizationParams,
    BenchmarkParams,
    DebugParams,
    print_all_args,
    init_args,
)

from scene import Scene, OffloadSceneDataset
from strategies.tide_engine.gaussian_model import TideGaussianModel
from strategies.tide_engine.runtime import (
    train_tide_batch,
    validate_tide_runtime_args,
)

from utils.general_utils import safe_state, prepare_output_and_logger
import utils.general_utils as utils
from contextlib import ExitStack
from functools import wraps
from utils.tide_trace import tide_range

from storage.tide_storage_adapter import TideStorageAdapter
from storage.compaction_scheduler import (
    crossed_periodic_iteration,
    run_compaction_maintenance,
)
from storage.schedule_utils import (
    CameraBatchScheduler,
    get_camera_batch_schedule,
    rotate_training_schedule,
    validate_trajectory_start_offset,
)
from storage.pure_ssd_checkpoint import (
    is_pure_ssd_checkpoint,
    load_pure_ssd_checkpoint_manifest,
    prune_checkpoint_history,
    write_pure_ssd_incremental_checkpoint,
    write_pure_ssd_snapshot_checkpoint,
)
from storage.distributed_checkpoint import (
    is_distributed_checkpoint,
    load_distributed_checkpoint_manifest,
    write_distributed_incremental_checkpoint,
)
from strategies.tide_engine.distributed_plan import (
    DistributedBatchPlan,
    DistributedBatchPlanner,
    DistributedPlannerState,
    build_stable_block_owner,
    validate_block_owner,
)
from strategies.tide_engine.checkpoint_validation import (
    validate_pure_ssd_checkpoint_optimizer,
)
from strategies.tide_engine.optimizer_clock import optimizer_step_from_iteration
from strategies.tide_engine.gsplat_backend import prepare_distributed_gsplat
from strategies.tide_engine.distributed_metrics import (
    get_distributed_metrics_writer,
)
from strategies.tide_engine.distributed_engine import state_prefetch_dispatcher
from utils.distributed import DistributedContext, get_distributed_context


CULL_METRIC_FIELDS = (
    "block_cull_backend",
    "block_cull_gpu_kernel_ms",
    "block_cull_gpu_d2h_ms",
    "block_cull_cache_hit_cameras",
    "block_cull_gpu_cameras",
    "block_cull_output_blocks",
)

CAMERA_BATCH_FIELDS = (
    "iteration",
    "optimizer_step",
    "trajectory_start_offset",
    "batch_start_position",
    "camera_count",
    "camera_ids_json",
)


def _schedule_sha256(schedule):
    payload = ",".join(str(int(camera_id)) for camera_id in schedule)
    return hashlib.sha256(payload.encode("ascii")).hexdigest()


def _camera_window_geometry(storage_adapter, camera_ids):
    camera_ids = [int(camera_id) for camera_id in camera_ids]
    positions = np.asarray(storage_adapter.camera_positions, dtype=np.float64)[
        camera_ids
    ]
    directions = np.asarray(storage_adapter.camera_directions, dtype=np.float64)[
        camera_ids
    ]
    clusters = getattr(storage_adapter, "camera_clusters", None)
    cluster_histogram = {}
    if clusters is not None and len(clusters) == len(storage_adapter.cameras):
        selected_clusters = [int(clusters[camera_id]) for camera_id in camera_ids]
        cluster_histogram = {
            str(cluster_id): int(count)
            for cluster_id, count in sorted(Counter(selected_clusters).items())
        }
    return {
        "position_centroid": positions.mean(axis=0).tolist(),
        "position_min": positions.min(axis=0).tolist(),
        "position_max": positions.max(axis=0).tolist(),
        "mean_view_direction": directions.mean(axis=0).tolist(),
        "cluster_count": len(cluster_histogram),
        "cluster_histogram": cluster_histogram,
    }


def _write_schedule_metadata(
    *,
    log_folder,
    storage_adapter,
    canonical_schedule,
    rotated_schedule,
    requested_offset,
    effective_offset,
    window_camera_count,
):
    window_camera_ids = [
        int(camera_id) for camera_id in rotated_schedule[:window_camera_count]
    ]
    metadata = {
        "num_cameras": len(canonical_schedule),
        "requested_trajectory_start_offset": int(requested_offset),
        "effective_trajectory_start_offset": int(effective_offset),
        "canonical_schedule_sha256": _schedule_sha256(canonical_schedule),
        "rotated_schedule_sha256": _schedule_sha256(rotated_schedule),
        "canonical_first_camera_id": int(canonical_schedule[0]),
        "canonical_last_camera_id": int(canonical_schedule[-1]),
        "rotated_first_camera_id": int(rotated_schedule[0]),
        "rotated_last_camera_id": int(rotated_schedule[-1]),
        "analysis_window_camera_count": len(window_camera_ids),
        "analysis_window_camera_ids": window_camera_ids,
        "analysis_window_geometry": _camera_window_geometry(
            storage_adapter,
            window_camera_ids,
        ),
    }
    path = Path(log_folder) / "schedule_metadata.json"
    temp_path = path.with_suffix(path.suffix + ".tmp")
    with temp_path.open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2, sort_keys=True)
        handle.write("\n")
    temp_path.replace(path)
    return metadata


def _append_camera_batch_metrics(log_folder, row):
    path = Path(log_folder) / "metrics_camera_batches.tsv"
    write_header = not path.exists()
    with path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=CAMERA_BATCH_FIELDS,
            delimiter="\t",
            extrasaction="ignore",
        )
        if write_header:
            writer.writeheader()
        writer.writerow({field: row[field] for field in CAMERA_BATCH_FIELDS})




def _split_camera_blocks(camera_blocks, camera_ids):
    return {
        int(camera_id): camera_blocks[int(camera_id)]
        for camera_id in camera_ids
    }


@dataclass(frozen=True)
class _CameraPrepEntry:
    world_view: torch.Tensor
    full_proj: Optional[torch.Tensor]
    K: torch.Tensor
    camtoworlds: Optional[torch.Tensor]

    def bind(self, camera):
        camera.world_view_transform = self.world_view
        camera.K = self.K
        if self.full_proj is not None:
            camera.full_proj_transform = self.full_proj
            camera.camtoworlds = self.camtoworlds


class CameraPrepCache:
    """Run-scoped detached GPU matrices; never retains cameras or images."""

    def __init__(self, namespace="default", max_entries=32768):
        self.namespace = str(namespace)
        self.max_entries = int(max_entries)
        if self.max_entries < 0:
            raise ValueError("max_entries must be nonnegative")
        self._entries = {}
        self.hits = 0
        self.misses = 0

    def get(self, key):
        entry = self._entries.get(key)
        if entry is None:
            self.misses += 1
        else:
            self.hits += 1
        return entry

    def put(self, key, entry):
        self._entries[key] = entry
        while len(self._entries) > self.max_entries:
            del self._entries[next(iter(self._entries))]

    def clear(self):
        self._entries.clear()
        self.hits = 0
        self.misses = 0

    @staticmethod
    def _matrix_bytes(tensor):
        detached = tensor.detach()
        if detached.device.type != "cpu":
            detached = detached.cpu()
        return detached.contiguous().numpy().tobytes()

    def make_key(self, camera, global_idx, device_key, *, micro_only=False):
        wvt = camera.world_view_transform
        fpt = None if micro_only else camera.full_proj_transform
        return (
            self.namespace,
            int(global_idx),
            device_key,
            int(camera.image_width),
            int(camera.image_height),
            float(camera.FoVx),
            float(camera.FoVy),
            str(wvt.dtype),
            None if micro_only else str(fpt.dtype),
            self._matrix_bytes(wvt),
            None if micro_only else self._matrix_bytes(fpt),
        )


def _prepare_camera_batch_on_gpu(cameras, camera_ids, prep_cache: Optional[CameraPrepCache] = None,
                                 timings=None, batched_matrices=False, micro_only=False):
    start = time.monotonic_ns() if timings is not None else None

    def upload_images():
        upload = time.monotonic_ns() if timings is not None else None
        for camera in cameras:
            camera.original_image = camera.original_image_backup.cuda()
        if timings is not None:
            timings["sub_cam_matrix_ms"] = (upload - start) / 1e6
            timings["sub_cam_image_upload_ms"] = (time.monotonic_ns() - upload) / 1e6

    if len(cameras) != len(camera_ids):
        raise RuntimeError(
            f"Camera batch size mismatch: cameras={len(cameras)} ids={len(camera_ids)}"
        )
    if not cameras:
        return
    device_key = f"cuda:{torch.cuda.current_device()}" if prep_cache is not None else None
    misses = []
    for uid, (camera, global_idx) in enumerate(zip(cameras, camera_ids)):
        camera.uid = uid
        camera.global_idx = int(global_idx)
        key = entry = None
        if prep_cache is not None:
            key = prep_cache.make_key(camera, global_idx, device_key, micro_only=micro_only)
            entry = prep_cache.get(key)
        if entry is not None:
            entry.bind(camera)
        else:
            if not batched_matrices:
                camera.world_view_transform = camera.world_view_transform.cuda()
                if not micro_only:
                    camera.full_proj_transform = camera.full_proj_transform.cuda()
            misses.append((camera, key))

    if misses:
        if batched_matrices:
            from utils.camera_matrices import upload_matrices
            upload_matrices([camera for camera, _ in misses], micro_only=micro_only)
        if not micro_only:
            views = torch.stack(
                [camera.world_view_transform.transpose(0, 1) for camera, _ in misses]
            )
            inverses = torch.unbind(torch.inverse(views), dim=0)
        for index, (camera, key) in enumerate(misses):
            if not batched_matrices:
                camera.K = camera.create_k_on_gpu()
            if not micro_only:
                camera.camtoworlds = inverses[index].unsqueeze(0)
            if prep_cache is None:
                continue
            entry = _CameraPrepEntry(
                camera.world_view_transform.detach(),
                None if micro_only else camera.full_proj_transform.detach(),
                camera.K.detach(),
                None if micro_only else camera.camtoworlds.detach(),
            )
            prep_cache.put(key, entry)
            entry.bind(camera)
    upload_images()


def _planner_state_from_manifest(value):
    if value is None:
        return None
    return DistributedPlannerState(
        resident=tuple(int(block_id) for block_id in value["resident"]),
        active=tuple(int(block_id) for block_id in value["active"]),
        recency={
            int(block_id): float(score)
            for block_id, score in value["recency"].items()
        },
    )


def _prepare_distributed_block_owner(
    *,
    args,
    context,
    storage_adapter,
    training_schedule,
    resume_manifest,
):
    def prepare_rank0_owner():
        owner_file = None if resume_manifest is None else resume_manifest.get("_tide_block_owner_file")
        if owner_file:
            owner = np.load(owner_file).astype(np.int32, copy=False)
            owner_policy = str(
                resume_manifest.get("_tide_owner_policy", "checkpoint")
            )
        else:
            owner = build_stable_block_owner(
                num_blocks=int(storage_adapter.num_blocks),
                world_size=int(context.world_size),
            )
            owner_policy = "stable_round_robin"
        return {
            "owner": owner.tolist(),
            "owner_policy": owner_policy,
        }

    owner_payload = _run_synchronized_training_phase(
        context,
        phase="block owner preparation",
        operation=prepare_rank0_owner if context.is_rank0 else None,
    )
    owner_payload = context.broadcast_object(owner_payload)
    owner = np.asarray(owner_payload["owner"], dtype=np.int32)
    args._tide_owner_policy = str(owner_payload["owner_policy"])

    def configure_local_owner():
        validate_block_owner(
            owner,
            num_blocks=int(storage_adapter.num_blocks),
            world_size=int(context.world_size),
        )
        storage_adapter.configure_block_ownership(owner, context.rank)
        manager = storage_adapter.gaussians.gpu_working_set_manager
        reserved = manager.reserve_writeback_staging(
            global_cap=int(args.paper_resident_capacity_blocks),
            world_size=int(context.world_size),
            owned_blocks=int(np.count_nonzero(owner == context.rank)),
        )
        utils.get_log_file().write(
            f"[DISTRIBUTED] rank={context.rank} writeback_reserve_blocks_per_slot={reserved}\n"
        )

    _run_synchronized_training_phase(
        context,
        phase="block owner configuration",
        operation=configure_local_owner,
    )
    owner.setflags(write=False)
    args._tide_block_owner = owner
    if context.is_rank0:
        counts = np.bincount(owner, minlength=context.world_size).tolist()
        utils.print_rank_0(
            f"[DISTRIBUTED] Static block ownership ({args._tide_owner_policy}) "
            f"per rank: {counts}"
        )
    return owner


def _build_distributed_plan(
    *,
    context,
    planner,
    storage_adapter,
    training_schedule,
    iteration,
    batch_size,
    schedule_ordering,
    schedule_info=None,
):
    schedule_info = schedule_info or get_camera_batch_schedule(
        training_schedule=training_schedule,
        iteration=iteration,
        batch_size=batch_size,
        schedule_ordering=schedule_ordering,
    )
    def build_rank0_payload():
        union_camera_ids = list(schedule_info.batch_indices)
        cull_start = time.perf_counter()
        _, union_camera_blocks = storage_adapter.get_visible_blocks_batch(
            union_camera_ids
        )
        block_cull_ms = (time.perf_counter() - cull_start) * 1000.0
        camera_blocks = _split_camera_blocks(
            union_camera_blocks,
            schedule_info.batch_indices,
        )
        plan_start = time.perf_counter()
        with tide_range("tide.cpu.plan.initial"):
            plan = planner.plan(
                iteration=iteration,
                epoch=schedule_info.epoch,
                camera_ids=schedule_info.batch_indices,
                camera_blocks=camera_blocks,
            )
        payload = plan.to_dict()
        payload["block_cull_ms"] = block_cull_ms
        payload["plan_ms"] = (time.perf_counter() - plan_start) * 1000.0
        cull_metrics = getattr(storage_adapter, "_batch_cull_metrics", None)
        if cull_metrics:
            payload.update(cull_metrics)
        return payload

    payload = _run_synchronized_training_phase(
        context,
        phase="initial distributed planning",
        operation=build_rank0_payload if context.is_rank0 else None,
    )
    with tide_range("tide.comm.plan.broadcast"):
        payload = context.broadcast_object(payload)
    return DistributedBatchPlan.from_dict(payload), schedule_info


def _normalize_camera_blocks(camera_blocks):
    return {
        int(camera_id): tuple(int(block_id) for block_id in blocks)
        for camera_id, blocks in camera_blocks.items()
    }


def _preview_distributed_plan(
    *,
    context,
    planner,
    storage_adapter,
    training_schedule,
    iteration,
    batch_size,
    schedule_ordering,
    schedule_info=None,
):
    schedule_info = schedule_info or get_camera_batch_schedule(
        training_schedule=training_schedule,
        iteration=iteration,
        batch_size=batch_size,
        schedule_ordering=schedule_ordering,
    )
    rank0_preview = None
    def build_rank0_preview():
        union_camera_ids = list(schedule_info.batch_indices)
        cull_start = time.perf_counter()
        bounds_generation, union_camera_blocks = (
            storage_adapter.get_visible_blocks_batch(union_camera_ids)
        )
        block_cull_ms = (time.perf_counter() - cull_start) * 1000.0
        camera_blocks = _split_camera_blocks(
            union_camera_blocks,
            schedule_info.batch_indices,
        )
        plan_start = time.perf_counter()
        with tide_range("tide.cpu.plan.preview"):
            plan, predicted_state = planner.preview(
                iteration=iteration,
                epoch=schedule_info.epoch,
                camera_ids=schedule_info.batch_indices,
                camera_blocks=camera_blocks,
                share_residency=True,
            )
        plan_ms = (time.perf_counter() - plan_start) * 1000.0
        cull_metrics = getattr(storage_adapter, "_batch_cull_metrics", None)
        from dataclasses import replace
        plan = replace(plan, block_cull_ms=block_cull_ms, plan_ms=plan_ms,
                       **(cull_metrics or {}))
        payload = plan.topc_residency() if planner.is_topc else plan.to_dict()
        preview = {
            "bounds_generation": int(bounds_generation),
            "predicted_state": predicted_state,
            "plan": plan,
        }
        if not planner.is_topc:
            preview["union_camera_blocks"] = _normalize_camera_blocks(union_camera_blocks)
        return payload, preview

    preview_result = _run_synchronized_training_phase(
        context,
        phase="predictive distributed planning",
        operation=build_rank0_preview if context.is_rank0 else None,
    )
    payload = None
    if context.is_rank0:
        payload, rank0_preview = preview_result
    with tide_range("tide.comm.plan.broadcast"):
        payload = context.broadcast_object(payload)
    plan = DistributedBatchPlan.from_dict(payload) if isinstance(payload, dict) else payload
    return plan, schedule_info, rank0_preview


class _AsyncDistributedPlanHandle:
    """Background N+1 plan receiver shared by all distributed ranks."""

    def __init__(self, worker, *, snapshot_ms=0.0):
        self._worker = worker
        self._snapshot_ms = float(snapshot_ms)
        self._thread = threading.Thread(
            target=self._run,
            name="tide-plan-receiver",
            daemon=True,
        )
        self._result = None
        self._error = None
        self._thread.start()

    def _run(self):
        try:
            self._result = self._worker()
        except BaseException as error:  # delivered to the training thread by wait()
            self._error = error

    def wait(self):
        ready_during_compute = not self._thread.is_alive()
        self._thread.join()
        if self._error is not None:
            raise self._error
        if self._result is None:
            raise RuntimeError("Asynchronous distributed plan worker returned no result")
        result = dict(self._result)
        result.setdefault("plan_preview_snapshot_ms", self._snapshot_ms)
        result["plan_ready_during_compute"] = int(ready_during_compute)
        return result

    def metrics_if_ready(self):
        """Return timing fields without blocking the current training batch."""

        if self._thread.is_alive():
            return {}
        self._thread.join()
        if self._error is not None:
            return {
                "plan_preview_snapshot_ms": self._snapshot_ms,
                "plan_ready_during_compute": 1,
                "plan_error": 1,
            }
        result = dict(self._result or {})
        result.setdefault("plan_preview_snapshot_ms", self._snapshot_ms)
        result["plan_ready_during_compute"] = 1
        return result


def _start_async_distributed_plan(
    *,
    context,
    planner,
    storage_adapter,
    block_reader,
    current_resident_blocks,
    training_schedule,
    iteration,
    batch_size,
    schedule_ordering,
    state_prefetch=None,
    current_iteration=None,
    plan_process=None,
    schedule_info=None,
):
    """Start rank-0 CPU planning and a Gloo plan receiver on every rank.

    The cull is captured before the worker starts, so bounds generation and
    camera visibility are a stable snapshot.  The worker then performs only
    CPU planning, Gloo publication, and the RAM/SSD hint while the caller
    loads and trains the current batch.
    """

    schedule_info = schedule_info or get_camera_batch_schedule(
        training_schedule=training_schedule,
        iteration=iteration,
        batch_size=batch_size,
        schedule_ordering=schedule_ordering,
    )
    snapshot = None
    snapshot_error = None
    snapshot_start = time.perf_counter()
    if context.is_rank0:
        try:
            union_camera_ids = list(schedule_info.batch_indices)
            if plan_process is not None and planner.is_topc:
                bounds_generation, union_camera_blocks = storage_adapter.get_visible_blocks_batch(
                    union_camera_ids, for_plan_process=True,
                )
            else:
                bounds_generation, union_camera_blocks = storage_adapter.get_visible_blocks_batch(
                    union_camera_ids,
                )
            snapshot = {
                "bounds_generation": int(bounds_generation),
                "union_camera_blocks": (
                    union_camera_blocks if planner.is_topc else _normalize_camera_blocks(union_camera_blocks)
                ),
                "cull_metrics": dict(
                    getattr(storage_adapter, "_batch_cull_metrics", {}) or {}
                ),
            }
        except BaseException as error:
            snapshot_error = error
    snapshot_ms = (time.perf_counter() - snapshot_start) * 1000.0
    if snapshot is not None:
        snapshot["snapshot_ms"] = snapshot_ms

    def worker():
        plan_payload = None
        private_preview = None
        planner_start = time.perf_counter()
        if context.is_rank0:
            if snapshot_error is not None:
                plan_payload = {
                    "iteration": int(iteration),
                    "rank": int(context.rank),
                    "ok": False,
                    "error": f"{type(snapshot_error).__name__}: {snapshot_error}",
                    "plan": None,
                    "preview": None,
                }
            elif plan_process is not None:
                try:
                    private, resident_view, timings = plan_process.preview(
                        planner, iteration, schedule_info.epoch, schedule_info.batch_indices, snapshot
                    )
                    private_preview = dict(
                        bounds_generation=snapshot["bounds_generation"],
                        private=private, snapshot_ms=snapshot_ms,
                        cpu_ms=timings["plan_cpu_background_ms"],
                        cull_metrics=snapshot["cull_metrics"],
                    )
                    if not planner.is_topc:
                        private_preview["union_camera_blocks"] = snapshot["union_camera_blocks"]
                    plan_payload = dict(iteration=int(iteration), rank=0, ok=True,
                                        residents=resident_view, **timings)
                except Exception as error:
                    plan_payload = dict(iteration=int(iteration), rank=0, ok=False,
                                        error=f"{type(error).__name__}: {error}")
            else:
                try:
                    camera_blocks = _split_camera_blocks(
                        snapshot["union_camera_blocks"],
                        schedule_info.batch_indices,
                    )
                    with tide_range("tide.cpu.plan.preview.background"):
                        plan, predicted_state = planner.preview(
                            iteration=iteration,
                            epoch=schedule_info.epoch,
                            camera_ids=schedule_info.batch_indices,
                            camera_blocks=camera_blocks,
                            share_residency=True,
                        )
                    plan_cpu_ms = (time.perf_counter() - planner_start) * 1000.0
                    private_preview = {
                        "bounds_generation": snapshot["bounds_generation"],
                        "predicted_state": predicted_state,
                    }
                    plan_payload = dict(iteration=int(iteration), rank=0, ok=True,
                                        plan_cpu_background_ms=float(plan_cpu_ms))
                    if planner.is_topc:
                        from dataclasses import replace
                        private_preview["plan"] = replace(
                            plan, block_cull_ms=snapshot_ms, plan_ms=plan_cpu_ms,
                            **snapshot["cull_metrics"],
                        )
                        plan_payload["residents"] = plan.topc_residency()
                    else:
                        private_preview["union_camera_blocks"] = snapshot["union_camera_blocks"]
                        payload = plan.to_dict()
                        payload["block_cull_ms"] = float(snapshot_ms)
                        payload["plan_ms"] = float(plan_cpu_ms)
                        payload.update(snapshot["cull_metrics"])
                        plan_payload["plan"] = payload
                except BaseException as error:
                    plan_payload = {
                        "iteration": int(iteration),
                        "rank": int(context.rank),
                        "ok": False,
                        "error": f"{type(error).__name__}: {error}",
                        "plan": None,
                        "preview": None,
                        "plan_cpu_background_ms": (
                            time.perf_counter() - planner_start
                        )
                        * 1000.0,
                    }

        publish_start = time.perf_counter()
        broadcast_plan = getattr(context, "broadcast_plan_object", None)
        if not callable(broadcast_plan):
            raise RuntimeError("Distributed context has no Gloo plan publisher")
        received = broadcast_plan(plan_payload)
        publish_ms = (time.perf_counter() - publish_start) * 1000.0
        if not isinstance(received, dict):
            raise RuntimeError("Invalid asynchronous distributed plan payload")
        if int(received.get("iteration", -1)) != int(iteration):
            raise RuntimeError(
                "Asynchronous distributed plan iteration mismatch: "
                f"got={received.get('iteration')} expected={iteration}"
            )
        if int(received.get("rank", -1)) != 0:
            raise RuntimeError(
                "Asynchronous distributed plan was not published by rank 0"
            )
        if not bool(received.get("ok", False)):
            raise RuntimeError(
                "Distributed predictive plan failed: "
                f"{received.get('error', 'unknown error')}"
            )
        local_error = None
        plan = None
        hint_start = time.perf_counter()
        hinted = 0
        try:
            plan = (received["residents"] if "residents" in received
                    else DistributedBatchPlan.from_dict(received["plan"]))
            if int(plan.iteration) != int(iteration):
                raise RuntimeError(
                    "Asynchronous distributed plan object iteration mismatch: "
                    f"got={plan.iteration} expected={iteration}"
                )
            predicted_resident = set(
                int(value) for value in plan.rank_resident_blocks[context.rank]
            )
            if state_prefetch is not None:
                with tide_range("tide.state.prefetch.plan.enqueue"):
                    state_prefetch.request(
                        target_iteration=iteration,
                        predicted=predicted_resident,
                        current_plan_resident=current_resident_blocks,
                        current_iteration=(int(current_iteration) if current_iteration is not None
                                           else int(iteration) - int(batch_size)),
                    )
            if block_reader is not None:
                hinted = int(
                    block_reader.hint_future(
                        sorted(
                            predicted_resident - set(current_resident_blocks)
                        ),
                        target_iteration=iteration,
                    )
                    or 0
                )
        except BaseException as error:
            local_error = error
        status_gather = getattr(context, "all_gather_plan_object", None)
        if not callable(status_gather):
            raise RuntimeError("Distributed context has no Gloo plan status gather")
        statuses = status_gather(
            {
                "rank": int(context.rank),
                "error": (
                    None
                    if local_error is None
                    else f"{type(local_error).__name__}: {local_error}"
                ),
            }
        )
        failures = [
            f"rank={status.get('rank', index)} {status['error']}"
            for index, status in enumerate(statuses)
            if status.get("error")
        ]
        if failures:
            synchronized = RuntimeError(
                "Distributed predictive plan receiver failed: "
                + "; ".join(failures)
            )
            if local_error is not None:
                raise synchronized from local_error
            raise synchronized
        hint_ms = (time.perf_counter() - hint_start) * 1000.0
        return {
            "plan": plan,
            "schedule_info": schedule_info,
            "rank0_preview": private_preview,
            **{key: value for key, value in received.items() if key.startswith("bg_plan_")},
            "plan_preview_snapshot_ms": snapshot_ms,
            "plan_cpu_background_ms": float(
                received.get("plan_cpu_background_ms", 0.0)
            ),
            "plan_publish_ms": publish_ms,
            "plan_hint_submit_ms": hint_ms,
            "plan_hint_blocks": hinted,
        }

    return _AsyncDistributedPlanHandle(worker, snapshot_ms=snapshot_ms)


def _finalize_distributed_plan(
    *,
    context,
    planner,
    storage_adapter,
    training_schedule,
    iteration,
    batch_size,
    schedule_ordering,
    predicted_plan,
    rank0_preview,
    finalize_plan=False,
    state_prefetch=None,
    current_plan_resident=None,
    schedule_info=None,
):
    schedule_info = schedule_info or get_camera_batch_schedule(
        training_schedule=training_schedule,
        iteration=iteration,
        batch_size=batch_size,
        schedule_ordering=schedule_ordering,
    )
    def finalize_rank0_payload():
        if rank0_preview is None:
            raise RuntimeError("Rank 0 is missing distributed plan preview state")
        if "private" in rank0_preview:
            from strategies.tide_engine.plan_process import unpack_preview
            preview, predicted_state = unpack_preview(
                rank0_preview, iteration, schedule_info.batch_indices
            )
        else:
            preview = rank0_preview.get("plan", predicted_plan)
            predicted_state = rank0_preview["predicted_state"]
        if (preview.iteration != iteration or preview.epoch != schedule_info.epoch
                or preview.global_camera_ids != schedule_info.batch_indices):
            raise RuntimeError(f"Distributed prediction mismatch at iteration {iteration}")

        repair_start = time.perf_counter()
        current_generation = storage_adapter.get_bounds_generation()
        repair_cull_metrics = None
        changed = current_generation != rank0_preview["bounds_generation"]
        if changed:
            _, camera_blocks = storage_adapter.get_visible_blocks_batch(schedule_info.batch_indices)
            if camera_blocks is None or any(cam not in camera_blocks for cam in schedule_info.batch_indices):
                raise RuntimeError("Incomplete camera visibility at finalization")
            repair_cull_metrics = getattr(storage_adapter, "_batch_cull_metrics", None)
        else:
            camera_blocks = None if planner.is_topc else rank0_preview["union_camera_blocks"]
        repair_ms = (time.perf_counter() - repair_start) * 1000.0

        exact_plan_ms = active_refresh_ms = 0.0
        replanned = False
        resolution = "active_refresh"
        if planner.is_topc:
            # TopC residency is final at preview time, even with partial coverage.
            refresh_start = time.perf_counter()
            with tide_range("tide.cpu.plan.active_refresh"):
                active, _ = planner.refresh_active(
                    predicted_plan=preview, predicted_state=predicted_state,
                    camera_blocks=camera_blocks,
                )
                payload = active.active_update()
            active_refresh_ms = (time.perf_counter() - refresh_start) * 1000.0
        else:
            # Uncapped residency must continue to match the exact active set.
            if finalize_plan:
                resolution = "full_requested"
                if changed and _normalize_camera_blocks(camera_blocks) != rank0_preview["union_camera_blocks"]:
                    resolved = None
                else:
                    planner.restore_state(predicted_state)
                    resolved = preview
            else:
                refresh_start = time.perf_counter()
                with tide_range("tide.cpu.plan.active_refresh"):
                    resolved, reason = planner.refresh_active(
                        predicted_plan=preview, predicted_state=predicted_state,
                        camera_blocks=camera_blocks,
                    )
                active_refresh_ms = (time.perf_counter() - refresh_start) * 1000.0
                resolution = reason or "active_refresh"
            if resolved is None:
                plan_start = time.perf_counter()
                with tide_range("tide.cpu.plan.finalize"):
                    resolved = planner.plan(
                        iteration=iteration, epoch=schedule_info.epoch,
                        camera_ids=schedule_info.batch_indices, camera_blocks=camera_blocks,
                    )
                exact_plan_ms = (time.perf_counter() - plan_start) * 1000.0
                replanned = True
            payload = resolved.to_dict()
        payload["block_cull_ms"] = float(preview.block_cull_ms) + repair_ms
        payload["plan_ms"] = (
            float(preview.plan_ms) + active_refresh_ms + exact_plan_ms
        )
        payload.update(
            {
                field: getattr(preview, field)
                for field in CULL_METRIC_FIELDS
            }
        )
        if repair_cull_metrics:
            repair_backend = str(repair_cull_metrics["block_cull_backend"])
            payload["block_cull_backend"] = (
                preview.block_cull_backend
                if repair_backend == preview.block_cull_backend
                else "mixed"
            )
            for field in (
                "block_cull_gpu_kernel_ms",
                "block_cull_gpu_d2h_ms",
                "block_cull_cache_hit_cameras",
                "block_cull_gpu_cameras",
                "block_cull_output_blocks",
            ):
                payload[field] = (
                    getattr(preview, field) + repair_cull_metrics[field]
                )
        payload["predicted_stream_in_blocks"] = len(preview.stream_in_blocks)
        if resolution == "active_refresh":
            payload["prediction_missing_blocks"] = None
            payload["prediction_extra_blocks"] = None
        else:
            predicted_stream_in = set(preview.stream_in_blocks)
            resolved_stream_in = set(resolved.stream_in_blocks)
            payload["prediction_missing_blocks"] = len(resolved_stream_in - predicted_stream_in)
            payload["prediction_extra_blocks"] = len(predicted_stream_in - resolved_stream_in)
        payload["plan_resolution"] = resolution
        payload["prediction_replanned"] = int(replanned)
        payload["prediction_repair_ms"] = repair_ms
        payload["prediction_exact_plan_ms"] = exact_plan_ms
        return {"active_update": payload} if planner.is_topc else payload

    payload = _run_synchronized_training_phase(
        context,
        phase="final distributed planning",
        operation=finalize_rank0_payload if context.is_rank0 else None,
    )
    with tide_range("tide.comm.plan.broadcast"):
        payload = context.broadcast_object(payload)
    if "active_update" in payload:
        plan = DistributedBatchPlan.with_active_update(predicted_plan, payload["active_update"])
        return plan, schedule_info
    plan = DistributedBatchPlan.from_dict(payload)
    if state_prefetch is not None:
        with tide_range("tide.state.prefetch.plan.reconcile"):
            state_prefetch.reconcile(
                target_iteration=iteration,
                actual_resident=plan.rank_resident_blocks[context.rank],
                current_plan_resident=(current_plan_resident if current_plan_resident is not None else ()),
            )
    return plan, schedule_info


def _load_pure_ssd_prebuilt_manifest(args):
    manifest_path = getattr(args, "pure_ssd_prebuilt_manifest", "")
    if not manifest_path:
        return None

    manifest_path = Path(manifest_path)
    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    manifest_dir = manifest_path.parent
    base_file = Path(getattr(args, "pure_ssd_prebuilt_base_file", "") or manifest["base_file"])
    block_bounds = Path(getattr(args, "pure_ssd_prebuilt_block_bounds", "") or manifest["block_bounds"])
    if not base_file.is_absolute():
        base_file = manifest_dir / base_file
    if not block_bounds.is_absolute():
        block_bounds = manifest_dir / block_bounds
    base_file = base_file.resolve()
    block_bounds = block_bounds.resolve()
    if not base_file.is_file():
        raise FileNotFoundError(f"Pure SSD prebuilt base_file not found: {base_file}")
    if not block_bounds.is_file():
        raise FileNotFoundError(f"Pure SSD prebuilt block_bounds not found: {block_bounds}")

    total_points = int(manifest["total_points"])
    param_dim = int(manifest.get("param_dim", 59))
    expected_size = total_points * param_dim * 4
    actual_size = base_file.stat().st_size
    if actual_size != expected_size:
        raise RuntimeError(
            f"Pure SSD prebuilt base_file size mismatch: got {actual_size}, expected {expected_size}"
        )

    manifest["manifest_path"] = str(manifest_path.resolve())
    manifest["base_file"] = str(base_file)
    manifest["block_bounds"] = str(block_bounds)
    manifest.setdefault("param_dim", param_dim)
    manifest.setdefault("next_iteration", 1)
    manifest["_prebuilt_base_reuse"] = True
    return manifest


def _validate_pure_ssd_runtime(args, gaussians, storage_adapter, resolved_backend, log_file):
    """Fail early if TideGS silently falls back to a RAM-resident state."""
    if not getattr(args, "pure_ssd_offload", False):
        return

    if storage_adapter is None:
        raise RuntimeError("[PURE SSD CHECK] storage_adapter is required")
    if getattr(storage_adapter, "execution_mode", "fast_ram") != "paper":
        raise RuntimeError("[PURE SSD CHECK] storage_adapter.execution_mode must be 'paper'")
    if resolved_backend != "tiered_cache":
        raise RuntimeError(
            f"[PURE SSD CHECK] BlockReader backend must be tiered_cache, got {resolved_backend!r}"
        )
    block_reader = getattr(gaussians, "_block_reader", None)
    if block_reader is None or block_reader.__class__.__name__ != "TieredCacheBlockReader":
        raise RuntimeError(
            "[PURE SSD CHECK] gaussians._block_reader must be a TieredCacheBlockReader"
        )
    if getattr(gaussians, "_unified_params", None) is not None:
        raise RuntimeError("[PURE SSD CHECK] _unified_params must be released")
    if not getattr(gaussians, "_paper_unified_params_freed", False):
        raise RuntimeError("[PURE SSD CHECK] _paper_unified_params_freed marker is missing")
    if getattr(args, "paper_optimizer_backend", "cpu") != "gpu_resident":
        raise RuntimeError("[PURE SSD CHECK] optimizer backend must be gpu_resident")
    if getattr(args, "paper_optimizer_state_mode", "full_cpu") not in {
        "resident_blocks",
        "resident_cpu_cache",
        "resident_ssd_cache",
    }:
        raise RuntimeError(
            "[PURE SSD CHECK] optimizer state mode must be resident_blocks, "
            "resident_cpu_cache, or resident_ssd_cache"
        )

    total_gaussians = getattr(gaussians, "_paper_unified_params_num_total", None)
    total_desc = f"{int(total_gaussians):,}" if total_gaussians is not None else "unknown"
    num_blocks = getattr(storage_adapter, "num_blocks", None)
    cache = getattr(storage_adapter, "cache", None)
    cache_limit_gb = getattr(cache, "max_ram_bytes", 0) / (1024 ** 3) if cache is not None else 0.0
    init_state = (
        "_unified_params never allocated"
        if getattr(gaussians, "_paper_unified_params_never_allocated", False)
        else "_unified_params released"
    )
    optimizer_label = (
        "GPUResidentAdam"
    )
    message = (
        "[PURE SSD CHECK] Runtime path verified: "
        f"gaussians={total_desc} blocks={num_blocks} "
        f"block_reader=TieredCacheBlockReader optimizer={optimizer_label} "
        f"state={getattr(args, 'paper_optimizer_state_mode', 'resident_blocks')} "
        f"init={init_state} ram_cache_limit={cache_limit_gb:.2f}GB\n"
    )
    log_file.write(message)
    utils.print_rank_0(message.strip())


def _order_distributed_losses(rank_payloads, global_batch_indices):
    by_camera = {}
    count = 0
    sparsity = []
    for payload in rank_payloads:
        count += len(payload["records"])
        sparsity.append(payload["sparsity"])
        for camera_id, loss, image_name in payload["records"]:
            by_camera[camera_id] = (loss, image_name)
    if count != len(global_batch_indices):
        raise RuntimeError(
            f"Distributed loss count mismatch: got={count} expected={len(global_batch_indices)}"
        )
    if len(by_camera) != count:
        raise RuntimeError("Distributed camera batch contains duplicate camera IDs")
    try:
        ordered = [by_camera[camera_id] for camera_id in global_batch_indices]
    except KeyError as exc:
        raise RuntimeError(f"Distributed loss is missing camera {int(exc.args[0])}") from exc
    return (np.asarray([r[0] for r in ordered], dtype=np.float32),
            [r[1] for r in ordered], sparsity)


def _run_synchronized_training_phase(context, *, phase, operation=None):
    """Run a local storage phase and publish failures before later collectives."""

    result = None
    local_error = None
    try:
        if operation is not None:
            result = operation()
    except BaseException as error:
        local_error = error

    if not context.enabled:
        if local_error is not None:
            raise local_error
        return result

    with clock_phase("wall_rank_sync_ms"):
        gather = getattr(context, "gather_phase_status", context.all_gather_object)
        statuses = gather(
            {
                "rank": int(context.rank),
                "error": (
                    None
                    if local_error is None
                    else f"{type(local_error).__name__}: {local_error}"
                ),
            }
        )
    failures = [
        f"rank={status.get('rank', rank)} {status['error']}"
        for rank, status in enumerate(statuses)
        if status.get("error")
    ]
    if failures:
        synchronized_error = RuntimeError(
            f"Distributed training {phase} failed: " + "; ".join(failures)
        )
        if local_error is not None:
            raise synchronized_error from local_error
        raise synchronized_error
    return result


def _drain_state_prefetch_for_storage_shutdown(context, gaussians):
    """Wait for read-only speculation while its storage is still alive."""
    optimizer = getattr(gaussians, "_paper_gpu_resident_optimizer", None)
    _run_synchronized_training_phase(
        context,
        phase="state prefetch shutdown drain",
        operation=getattr(optimizer, "drain_state_prefetch", None),
    )


def _manage_training_resources(function):
    @wraps(function)
    def run(*args, **kwargs):
        with ExitStack() as resources:
            return function(*args, **kwargs, resources=resources)
    return run


@_manage_training_resources
def training(dataset_args, opt_args, pipe_args, args, log_file, *, resources):
    """Main training loop for the pure SSD/Tide release path."""

    distributed_context = get_distributed_context(args)
    distributed_enabled = distributed_context.enabled
    # The resident optimizer is created lazily from the shared TideGS engine.
    # Keep the distributed context on ``args`` so runtime initialization can
    # select a rank-local SSD state directory before the first admission.
    args._tide_distributed_context = distributed_context
    metrics_enabled = bool(
        args.tide_detailed_metrics or getattr(args, "tide_light_timeline", False)
        or getattr(args, "tide_summary_metrics", False)
    )
    if getattr(args, "tide_summary_metrics", False) and not distributed_enabled:
        raise ValueError("--tide_summary_metrics requires distributed TideGS")
    if getattr(args, "tide_scaling_diag", False) and not getattr(args, "tide_summary_metrics", False):
        raise ValueError("--tide_scaling_diag requires --tide_summary_metrics")
    async_distributed_plan = distributed_enabled and bool(
        getattr(args, "tide_async_plan", False)
    )
    use_plan_process = getattr(args, "tide_plan_process", False)
    if use_plan_process and not async_distributed_plan:
        raise ValueError("--tide_plan_process requires distributed --tide_async_plan")
    plan_process = None

    # ============================================================================
    # STAGE 1: INITIALIZATION
    # ============================================================================

    assert args.dataset_cache_and_stream_mode in [
        "load_from_source_on_demand",
        "load_from_disk_on_demand",
    ], f"Unsupported dataset_cache_and_stream_mode: {args.dataset_cache_and_stream_mode}"
    try:
        validate_tide_runtime_args(args)
    except RuntimeError as exc:
        raise ValueError(
            "train_tidegs.py is the pure SSD/Tide release entry. "
            "Use scripts/train_matrixcity_1b.sh or enable the TideGS SSD flags."
        ) from exc
    if distributed_enabled:
        prepare_distributed_gsplat(
            distributed_context,
            enable_timing=metrics_enabled,
            enable_grad_zero_metrics=bool(args.tide_grad_zero_metrics),
            enable_partial_grad_metrics=bool(
                getattr(args, "tide_partial_grad_metrics", False)
            ),
            tile_contribution_mode=str(args.tide_tile_contribution_mode),
            tile_alpha_threshold=float(args.tide_tile_alpha_threshold),
            tile_schedule=str(getattr(args, "tide_tile_schedule", "heavy_first")),
        )
    # ------------------------------------------------------------------------
    # 1.1: Setup auxiliary tools and GPU configuration
    # ------------------------------------------------------------------------
    gc.set_threshold(700, 10, 500)  # gen0, gen1, gen2

    torch.cuda.set_device(args.gpu)
    write_rank_topology(args.log_folder, distributed_context, args.gpu, torch)
    _run_synchronized_training_phase(
        distributed_context,
        phase="output initialization",
        operation=(
            lambda: prepare_output_and_logger(dataset_args)
            if not distributed_enabled or distributed_context.is_rank0
            else None
        ),
    )
    with clock_phase('wall_rank_sync_ms'):
        distributed_context.barrier()
    utils.log_cpu_memory_usage("at the beginning of training")
    start_from_this_iteration = 1
    completed_optimizer_steps = 0
    pure_ssd_resume_manifest = None
    pure_ssd_prebuilt_manifest = _run_synchronized_training_phase(
        distributed_context,
        phase="prebuilt manifest validation",
        operation=lambda: _load_pure_ssd_prebuilt_manifest(args),
    )
    if pure_ssd_prebuilt_manifest is not None and args.start_checkpoint != "":
        raise ValueError(
            "--pure_ssd_prebuilt_manifest is for fresh runs from an existing SSD base; "
            "use --start_checkpoint alone for checkpoint resume."
        )
    if pure_ssd_prebuilt_manifest is not None:
        args._pure_ssd_prebuilt_manifest = pure_ssd_prebuilt_manifest
        args.gaussian_block_size = int(pure_ssd_prebuilt_manifest["block_size"])
        prebuilt_msg = (
            "[PURE SSD PREBUILT] loaded manifest: "
            f"{args.pure_ssd_prebuilt_manifest} "
            f"points={int(pure_ssd_prebuilt_manifest['total_points']):,} "
            f"base={pure_ssd_prebuilt_manifest.get('base_file')}"
        )
        utils.print_rank_0(prebuilt_msg)
        log_file.write(prebuilt_msg + "\n")
    if args.start_checkpoint != "":
        if distributed_enabled:
            def load_distributed_resume_manifest():
                if not is_distributed_checkpoint(args.start_checkpoint):
                    raise ValueError(
                        "gaussian_sharded mode only resumes distributed Pure SSD "
                        "checkpoints."
                    )
                return load_distributed_checkpoint_manifest(
                    args.start_checkpoint,
                    rank=distributed_context.rank,
                    world_size=distributed_context.world_size,
                    global_bsz=args.bsz,
                    args=args,
                )

            pure_ssd_resume_manifest = _run_synchronized_training_phase(
                distributed_context,
                phase="distributed checkpoint resume validation",
                operation=load_distributed_resume_manifest,
            )
        else:
            if not is_pure_ssd_checkpoint(args.start_checkpoint):
                raise ValueError(
                    "train_tidegs.py only resumes pure SSD checkpoints."
                )
            pure_ssd_resume_manifest = load_pure_ssd_checkpoint_manifest(
                args.start_checkpoint
            )
            validate_pure_ssd_checkpoint_optimizer(
                args,
                pure_ssd_resume_manifest,
            )
        args._pure_ssd_resume_manifest = pure_ssd_resume_manifest
        start_from_this_iteration = int(pure_ssd_resume_manifest["next_iteration"])
        derived_completed_steps = max(
            0,
            (start_from_this_iteration - 1) // int(args.bsz),
        )
        completed_optimizer_steps = int(
            pure_ssd_resume_manifest.get(
                "_tide_global_optimizer_step",
                derived_completed_steps,
            )
        )
        if completed_optimizer_steps != derived_completed_steps:
            raise ValueError(
                "Checkpoint optimizer step does not match next_iteration/global batch: "
                f"step={completed_optimizer_steps} expected={derived_completed_steps}"
            )
        args.gaussian_block_size = int(pure_ssd_resume_manifest["block_size"])
        resume_msg = (
            "[PURE SSD RESUME] loaded checkpoint: "
            f"{args.start_checkpoint} next_iteration={start_from_this_iteration} "
            f"base={pure_ssd_resume_manifest.get('base_file')}"
        )
        utils.print_rank_0(resume_msg)
        log_file.write(resume_msg + "\n")

    # Configure multiprocessing sharing strategy if needed
    if args.sharing_strategy != "default":
        torch.multiprocessing.set_sharing_strategy(args.sharing_strategy)

    # ------------------------------------------------------------------------
    # 1.2: Initialize pure SSD Gaussian shell
    # ------------------------------------------------------------------------
    gaussians = TideGaussianModel(sh_degree=dataset_args.sh_degree)
    utils.print_rank_0("Using TideGaussianModel for TideGS/SSD")
    log_file.write("Using TideGaussianModel for TideGS/SSD\n")

    storage_adapter = None
    ssd_training_schedule = None

    with torch.no_grad():
        scene = _run_synchronized_training_phase(
            distributed_context,
            phase="scene initialization",
            operation=lambda: Scene(args, gaussians),
        )
        utils.print_rank_0("[SSD] Initializing Tide storage engine...")
        storage_dir = (
            os.path.join(args.ssd_cache_dir, f"rank_{distributed_context.rank}")
            if distributed_enabled
            else args.ssd_cache_dir
        )
        def create_storage_adapter():
            return TideStorageAdapter(
                gaussians=gaussians,
                cameras=scene.getTrainCamerasInfo(),
                storage_dir=storage_dir,
                block_size=args.gaussian_block_size,
                max_ram_gb=args.max_ram_gb,
                num_clusters=args.num_clusters,
                use_6plane=args.use_6plane,
                execution_mode=args.ssd_execution_mode,
                storage_mode=args.tide_storage_mode,
                state_codec=(args.paper_optimizer_state_quantization
                             if args.paper_optimizer_state_extent
                             and args.paper_optimizer_state_mode == "resident_ssd_cache"
                             else "none"),
                state_qtile_size=args.paper_optimizer_state_quant_tile_size,
                max_patch_files=args.tide_storage_max_patch_files,
                max_patch_gb=args.tide_storage_max_patch_gb,
                compaction_batch_files=args.tide_storage_compaction_batch_files,
                idle_compaction_seconds=args.tide_storage_idle_compaction_seconds,
                block_cull_backend=getattr(args, "tide_block_cull_backend", "cpu") or "cpu",
                block_cull_camera_chunk=int(getattr(args, "tide_block_cull_camera_chunk", 8) or 8),
            )

        ssd_schedule_ordering = getattr(args, "ssd_schedule_ordering", "trajectory")
        ssd_schedule_shuffle = ssd_schedule_ordering == "shuffle"
        if distributed_enabled:
            def create_rank0_storage_and_schedule():
                rank0_adapter = create_storage_adapter()
                rank0_schedule = rank0_adapter.get_training_schedule(
                    shuffle=ssd_schedule_shuffle
                )
                return rank0_adapter, rank0_schedule

            rank0_result = _run_synchronized_training_phase(
                distributed_context,
                phase="rank 0 storage and schedule initialization",
                operation=(
                    create_rank0_storage_and_schedule
                    if distributed_context.is_rank0
                    else None
                ),
            )
            if distributed_context.is_rank0:
                storage_adapter, ssd_training_schedule = rank0_result
            ssd_training_schedule = distributed_context.broadcast_object(
                ssd_training_schedule
            )
            worker_adapter = _run_synchronized_training_phase(
                distributed_context,
                phase="worker storage initialization",
                operation=(
                    create_storage_adapter
                    if not distributed_context.is_rank0
                    else None
                ),
            )
            if not distributed_context.is_rank0:
                storage_adapter = worker_adapter
            with clock_phase('wall_rank_sync_ms'):
                distributed_context.barrier()
        else:
            storage_adapter = create_storage_adapter()
            ssd_training_schedule = storage_adapter.get_training_schedule(
                shuffle=ssd_schedule_shuffle
            )

        canonical_ssd_training_schedule = [
            int(camera_id) for camera_id in ssd_training_schedule
        ]
        requested_trajectory_offset = validate_trajectory_start_offset(
            ssd_schedule_ordering,
            getattr(args, "tide_trajectory_start_offset", 0),
        )
        ssd_training_schedule, effective_trajectory_offset = (
            rotate_training_schedule(
                canonical_ssd_training_schedule,
                requested_trajectory_offset,
            )
        )
        args._tide_trajectory_start_offset_effective = int(
            effective_trajectory_offset
        )
        planned_batch_count = len(
            range(
                start_from_this_iteration,
                opt_args.iterations + 1,
                int(args.bsz),
            )
        )
        if distributed_context.is_rank0:
            schedule_metadata = _write_schedule_metadata(
                log_folder=args.log_folder,
                storage_adapter=storage_adapter,
                canonical_schedule=canonical_ssd_training_schedule,
                rotated_schedule=ssd_training_schedule,
                requested_offset=requested_trajectory_offset,
                effective_offset=effective_trajectory_offset,
                window_camera_count=min(
                    len(ssd_training_schedule),
                    planned_batch_count * int(args.bsz),
                ),
            )
            schedule_message = (
                "[SSD Schedule] canonical_sha256="
                f"{schedule_metadata['canonical_schedule_sha256']} "
                f"rotated_sha256={schedule_metadata['rotated_schedule_sha256']} "
                f"requested_offset={requested_trajectory_offset} "
                f"effective_offset={effective_trajectory_offset} "
                f"first_camera={ssd_training_schedule[0]} "
                f"last_camera={ssd_training_schedule[-1]}"
            )
            utils.print_rank_0(schedule_message)
            log_file.write(schedule_message + "\n")

        log_file.write(f"[SSD] Execution mode: {args.ssd_execution_mode}\n")

        utils.print_rank_0(f"[SSD] Schedule ordering: {ssd_schedule_ordering}")
        log_file.write(f"[SSD] Schedule ordering: {ssd_schedule_ordering}\n")

        gaussians.offload_params_to_ssd_storage()
        utils.print_rank_0("[PURE SSD] Training will use the SSD → RAM → GPU pipeline")


        gaussians.training_setup(opt_args)

        from storage.block_reader import TieredCacheBlockReader, resolve_block_reader_backend

        requested_backend = args.paper_block_reader_backend
        resolved_backend = resolve_block_reader_backend(
            requested_backend,
            getattr(storage_adapter, 'execution_mode', 'paper'),
        )
        if resolved_backend != 'tiered_cache':
            raise RuntimeError(
                "train_tidegs.py requires paper_block_reader_backend=tiered_cache "
                f"(resolved {resolved_backend!r})"
            )

        total_gaussians = getattr(gaussians, '_paper_unified_params_num_total', None)
        if total_gaussians is None:
            total_gaussians = getattr(storage_adapter, 'num_points', None)
        gaussians._block_reader = TieredCacheBlockReader(
            cache_manager=storage_adapter.cache,
            total_gaussians=int(total_gaussians),
            block_size=int(args.gaussian_block_size),
            before_read=storage_adapter.wait_for_cache_blocks,
            filter_hint=storage_adapter.filter_cache_prefetch_candidates,
        )

        utils.print_rank_0(
            f"[SSD] BlockReader backend = {resolved_backend} "
            f"(requested={requested_backend}, ssd_execution_mode={storage_adapter.execution_mode})"
        )
        log_file.write(
            f"[SSD] BlockReader backend = {resolved_backend} "
            f"(requested={requested_backend}, ssd_execution_mode={storage_adapter.execution_mode})\n"
        )

        gaussians.free_unified_params()
        utils.print_rank_0(
            "[SSD] ✓ Paper mode: _unified_params released; "
            "reads served by TieredCacheBlockReader, writeback via direct GPU→cache"
        )

        _validate_pure_ssd_runtime(args, gaussians, storage_adapter, resolved_backend, log_file)

        distributed_planner = None
        if distributed_enabled:
            block_owner = _prepare_distributed_block_owner(
                args=args,
                context=distributed_context,
                storage_adapter=storage_adapter,
                training_schedule=ssd_training_schedule,
                resume_manifest=pure_ssd_resume_manifest,
            )
            if distributed_context.is_rank0:
                distributed_planner = DistributedBatchPlanner(
                    block_owner=block_owner,
                    total_points=int(storage_adapter.num_points),
                    block_size=int(storage_adapter.block_size),
                    world_size=int(distributed_context.world_size),
                    resident_capacity_blocks=int(args.paper_resident_capacity_blocks),
                    resident_lambda=float(args.paper_resident_lambda),
                    resident_recency_decay=float(args.paper_resident_recency_decay),
                    balanced_seed_fraction=float(args.paper_balanced_seed_fraction),
                    camera_assignment=str(args.tide_camera_assignment),
                    resident_selection_policy=str(args.paper_resident_selection_policy),
                )
                resume_planner_state = _planner_state_from_manifest(
                    None
                    if pure_ssd_resume_manifest is None
                    else pure_ssd_resume_manifest.get("_tide_planner_state")
                )
                if resume_planner_state is not None:
                    distributed_planner.restore_state(resume_planner_state)
            log_file.write(
                f"[DISTRIBUTED] rank={distributed_context.rank}/{distributed_context.world_size} "
                f"local_gpu={distributed_context.local_rank} "
                f"global_cap={args.paper_resident_capacity_blocks} "
                f"resident_policy={args.paper_resident_selection_policy}\n"
            )

        if pure_ssd_resume_manifest is not None:
            optimizer_label = (
                "Adam"
            )
            state_mode = str(
                getattr(args, "paper_optimizer_state_mode", "resident_blocks")
            ).lower()
            saved_state_mode = str(pure_ssd_resume_manifest.get("optimizer_state_mode", "cold_start"))
            if saved_state_mode == "resident_blocks":
                msg = (
                    f"[PURE SSD RESUME] GPUResident{optimizer_label} will restore "
                    "checkpoint resident M/V; eviction still discards optimizer state"
                )
            elif state_mode == "resident_ssd_cache":
                msg = (
                    f"[PURE SSD RESUME] GPUResident{optimizer_label} will restore "
                    "rank-local Adam EMA state from the SSD state manifest"
                )
            else:
                msg = (
                    f"[PURE SSD RESUME] GPUResident{optimizer_label} cold-started; "
                    "optimizer EMA state is not restored"
                )
            utils.print_rank_0(msg)
            log_file.write(msg + "\n")

        gaussians._tide_global_optimizer_step = int(completed_optimizer_steps)
        args._tide_global_optimizer_step = int(completed_optimizer_steps)

        scene.log_scene_info_to_file(log_file, "Scene Info Before Training")
    final_storage_maintenance_complete = False
    utils.check_initial_gpu_memory_usage("after init and before training loop")

    # ------------------------------------------------------------------------
    # 1.3: Initialize data loader
    # ------------------------------------------------------------------------
    train_dataset = OffloadSceneDataset(scene.getTrainCamerasInfo())

    # ------------------------------------------------------------------------
    # 1.4: Initialize background and CUDA streams
    # ------------------------------------------------------------------------
    background = None
    bg_color = [1, 1, 1] if dataset_args.white_background else None

    if bg_color is not None:
        background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

    # Dedicated stream for CPU↔GPU communication (overlapped with compute)
    comm_stream = torch.cuda.Stream(device=args.gpu, priority=args.comm_stream_priority)

    # ------------------------------------------------------------------------
    # 1.5: Initialize training loop state
    # ------------------------------------------------------------------------
    progress_bar = tqdm(
        range(1, opt_args.iterations + 1),
        desc="Training progress",
        disable=distributed_enabled and not distributed_context.is_rank0,
    )
    progress_bar.update(start_from_this_iteration - 1)
    num_trained_batches = 0

    # Keep the hot path to the current process RSS; USS and child walks are disabled.
    mem_mon = MemMonitor(log_dir=args.log_folder, warn_avail_gb=15.0, track_children=False, uss_every=0)

    # Random number generator for camera ordering in retention-based offloading
    perm_generator = torch.Generator(device="cuda")
    perm_generator.manual_seed(1)

    # Training state variables
    ema_loss_for_log = 0
    last_iteration = None

    optimizer_churn_tsv = None
    optimizer_churn_state = {
        'current_epoch': None,
        'last_optimizer_rows_total': 0,
        'last_cold_rows_total': 0,
        'last_cold_restarts_total': 0,
        'last_state_evictions_total': 0,
        'last_persistent_state_hits_total': 0,
        'last_persistent_state_misses_total': 0,
        'last_persistent_state_saves_total': 0,
        'last_persistent_state_cpu_hits_total': 0,
        'last_persistent_state_ssd_hits_total': 0,
        'last_persistent_state_ssd_writebacks_total': 0,
        'last_persistent_state_index_writes_total': 0,
        'last_owner_violations_total': 0,
        'last_state_quantized_bytes_total': 0,
        'last_state_raw_bytes_total': 0,
        'last_state_zero_tiles_total': 0,
        'last_state_sparse_tiles_total': 0,
        'last_state_fp16_fallback_tiles_total': 0,
        'last_state_fp32_fallback_tiles_total': 0,
    }

    def _snapshot_optimizer_churn_counters():
        gpu_resident_optimizer = getattr(gaussians, '_paper_gpu_resident_optimizer', None)
        if gpu_resident_optimizer is None:
            return None
        stats = gpu_resident_optimizer.get_stats()
        if stats.get('state_mode', 'full_cpu') not in {
            'resident_blocks',
            'resident_cpu_cache',
            'resident_ssd_cache',
        }:
            return None
        return {
            'optimizer_rows_touched_total': int(stats.get('optimizer_rows_touched_total', 0)),
            'cold_restarted_rows_touched_total': int(stats.get('cold_restarted_rows_touched_total', 0)),
            'cold_restarts_total': int(stats.get('cold_restarts', 0)),
            'state_evictions_total': int(stats.get('state_evictions', 0)),
            'mean_resident_streak': float(stats.get('mean_resident_streak', 0.0)),
            'persistent_state_hits_total': int(stats.get('persistent_state_hits', 0)),
            'persistent_state_misses_total': int(stats.get('persistent_state_misses', 0)),
            'persistent_state_saves_total': int(stats.get('persistent_state_saves', 0)),
            'persistent_state_cpu_hits_total': int(stats.get('persistent_state_cpu_hits', 0)),
            'persistent_state_ssd_hits_total': int(stats.get('persistent_state_ssd_hits', 0)),
            'persistent_state_ssd_writebacks_total': int(stats.get('persistent_state_ssd_writebacks', 0)),
            'persistent_state_index_writes_total': int(stats.get('persistent_state_index_writes', 0)),
            'owner_violations_total': int(stats.get('owner_violations', 0)),
            'persistent_state_blocks': int(stats.get('persistent_state_blocks', 0)),
            'persistent_state_bytes': int(stats.get('persistent_state_bytes', 0)),
            'state_quantized_bytes_total': int(stats.get('state_quantized_bytes', 0)),
            'state_raw_bytes_total': int(stats.get('state_raw_bytes', 0)),
            'state_zero_tiles_total': int(stats.get('state_zero_tiles', 0)),
            'state_sparse_tiles_total': int(stats.get('state_sparse_tiles', 0)),
            'state_fp16_fallback_tiles_total': int(stats.get('state_fp16_fallback_tiles', 0)),
            'state_fp32_fallback_tiles_total': int(stats.get('state_fp32_fallback_tiles', 0)),
        }

    def _write_optimizer_churn_epoch(epoch_zero_based: int, iteration_end: int):
        if optimizer_churn_tsv is None:
            return
        stats = _snapshot_optimizer_churn_counters()
        if stats is None:
            return

        epoch_optimizer_rows = max(0, stats['optimizer_rows_touched_total'] - optimizer_churn_state['last_optimizer_rows_total'])
        epoch_cold_rows = max(0, stats['cold_restarted_rows_touched_total'] - optimizer_churn_state['last_cold_rows_total'])
        epoch_cold_restarts = max(0, stats['cold_restarts_total'] - optimizer_churn_state['last_cold_restarts_total'])
        epoch_state_evictions = max(0, stats['state_evictions_total'] - optimizer_churn_state['last_state_evictions_total'])
        epoch_state_hits = max(0, stats['persistent_state_hits_total'] - optimizer_churn_state['last_persistent_state_hits_total'])
        epoch_state_misses = max(0, stats['persistent_state_misses_total'] - optimizer_churn_state['last_persistent_state_misses_total'])
        epoch_state_saves = max(0, stats['persistent_state_saves_total'] - optimizer_churn_state['last_persistent_state_saves_total'])
        epoch_cpu_hits = max(0, stats['persistent_state_cpu_hits_total'] - optimizer_churn_state['last_persistent_state_cpu_hits_total'])
        epoch_ssd_hits = max(0, stats['persistent_state_ssd_hits_total'] - optimizer_churn_state['last_persistent_state_ssd_hits_total'])
        epoch_writebacks = max(0, stats['persistent_state_ssd_writebacks_total'] - optimizer_churn_state['last_persistent_state_ssd_writebacks_total'])
        epoch_index_writes = max(0, stats['persistent_state_index_writes_total'] - optimizer_churn_state['last_persistent_state_index_writes_total'])
        epoch_owner_violations = max(0, stats['owner_violations_total'] - optimizer_churn_state['last_owner_violations_total'])
        epoch_state_quantized_bytes = max(0, stats['state_quantized_bytes_total'] - optimizer_churn_state['last_state_quantized_bytes_total'])
        epoch_state_raw_bytes = max(0, stats['state_raw_bytes_total'] - optimizer_churn_state['last_state_raw_bytes_total'])
        epoch_state_zero_tiles = max(0, stats['state_zero_tiles_total'] - optimizer_churn_state['last_state_zero_tiles_total'])
        epoch_state_sparse_tiles = max(0, stats['state_sparse_tiles_total'] - optimizer_churn_state['last_state_sparse_tiles_total'])
        epoch_state_fp16_fallback_tiles = max(0, stats['state_fp16_fallback_tiles_total'] - optimizer_churn_state['last_state_fp16_fallback_tiles_total'])
        epoch_state_fp32_fallback_tiles = max(0, stats['state_fp32_fallback_tiles_total'] - optimizer_churn_state['last_state_fp32_fallback_tiles_total'])
        epoch_cold_ratio_pct = 100.0 * epoch_cold_rows / max(1, epoch_optimizer_rows)

        optimizer_churn_tsv.write(
            f"{epoch_zero_based + 1}\t{iteration_end}\t{epoch_optimizer_rows}\t{epoch_cold_rows}\t"
            f"{epoch_cold_ratio_pct:.6f}\t{epoch_cold_restarts}\t{epoch_state_evictions}\t"
            f"{stats['mean_resident_streak']:.6f}\t{epoch_state_hits}\t{epoch_state_misses}\t"
            f"{epoch_state_saves}\t{epoch_cpu_hits}\t{epoch_ssd_hits}\t{epoch_writebacks}\t"
            f"{epoch_index_writes}\t{epoch_owner_violations}\t{stats['persistent_state_blocks']}\t"
            f"{stats['persistent_state_bytes']}\t{epoch_state_quantized_bytes}\t"
            f"{epoch_state_raw_bytes}\t{epoch_state_zero_tiles}\t{epoch_state_sparse_tiles}\t"
            f"{epoch_state_fp16_fallback_tiles}\t{epoch_state_fp32_fallback_tiles}\n"
        )
        log_file.write(
            f"[OPTIMIZER CHURN] Epoch {epoch_zero_based + 1}: rows={epoch_optimizer_rows}, "
            f"cold_rows={epoch_cold_rows}, cold_ratio={epoch_cold_ratio_pct:.4f}%, "
            f"cold_restarts={epoch_cold_restarts}, state_evictions={epoch_state_evictions}, "
            f"mean_streak={stats['mean_resident_streak']:.4f}, "
            f"state_hits={epoch_state_hits}, state_misses={epoch_state_misses}, "
            f"state_saves={epoch_state_saves}, state_cache_bytes={stats['persistent_state_bytes']}\n"
        )

        optimizer_churn_state['last_optimizer_rows_total'] = stats['optimizer_rows_touched_total']
        optimizer_churn_state['last_cold_rows_total'] = stats['cold_restarted_rows_touched_total']
        optimizer_churn_state['last_cold_restarts_total'] = stats['cold_restarts_total']
        optimizer_churn_state['last_state_evictions_total'] = stats['state_evictions_total']
        optimizer_churn_state['last_persistent_state_hits_total'] = stats['persistent_state_hits_total']
        optimizer_churn_state['last_persistent_state_misses_total'] = stats['persistent_state_misses_total']
        optimizer_churn_state['last_persistent_state_saves_total'] = stats['persistent_state_saves_total']
        optimizer_churn_state['last_persistent_state_cpu_hits_total'] = stats['persistent_state_cpu_hits_total']
        optimizer_churn_state['last_persistent_state_ssd_hits_total'] = stats['persistent_state_ssd_hits_total']
        optimizer_churn_state['last_persistent_state_ssd_writebacks_total'] = stats['persistent_state_ssd_writebacks_total']
        optimizer_churn_state['last_persistent_state_index_writes_total'] = stats['persistent_state_index_writes_total']
        optimizer_churn_state['last_owner_violations_total'] = stats['owner_violations_total']
        optimizer_churn_state['last_state_quantized_bytes_total'] = stats['state_quantized_bytes_total']
        optimizer_churn_state['last_state_raw_bytes_total'] = stats['state_raw_bytes_total']
        optimizer_churn_state['last_state_zero_tiles_total'] = stats['state_zero_tiles_total']
        optimizer_churn_state['last_state_sparse_tiles_total'] = stats['state_sparse_tiles_total']
        optimizer_churn_state['last_state_fp16_fallback_tiles_total'] = stats['state_fp16_fallback_tiles_total']
        optimizer_churn_state['last_state_fp32_fallback_tiles_total'] = stats['state_fp32_fallback_tiles_total']

    def _enable_optimizer_churn_logging(reason: str):
        nonlocal optimizer_churn_tsv
        if optimizer_churn_tsv is not None:
            return
        churn_tsv_path = os.path.join(args.log_folder, 'optimizer_state_churn_by_epoch.tsv')
        optimizer_churn_tsv = open(churn_tsv_path, 'w', buffering=1)
        optimizer_churn_tsv.write(
            'epoch\titeration_end\toptimizer_rows_updated\tcold_restarted_rows_updated\t'
            'cold_restarted_row_ratio_pct\tcold_restarts\tstate_evictions\tmean_resident_streak\t'
            'persistent_state_hits\tpersistent_state_misses\tpersistent_state_saves\t'
            'persistent_state_cpu_hits\tpersistent_state_ssd_hits\tssd_writebacks\t'
            'index_writes\towner_violations\tpersistent_state_blocks\tpersistent_state_bytes\t'
            'state_quantized_bytes\tstate_raw_bytes\tstate_zero_tiles\tstate_sparse_tiles\t'
            'state_fp16_fallback_tiles\tstate_fp32_fallback_tiles\n'
        )
        log_file.write(f"[OPTIMIZER CHURN] Per-epoch churn logging enabled: {churn_tsv_path} ({reason})\n")
        log_file.flush()

    gaussians._paper_optimizer_state_mode = str(getattr(args, 'paper_optimizer_state_mode', 'resident_blocks')).lower()
    gaussians._paper_optimizer_block_size = int(getattr(args, 'gaussian_block_size', 4096))
    gaussians._paper_optimizer_backend = 'gpu_resident'
    # Distributed batches create the optimizer lazily in
    # distributed_engine.train_distributed_tide_batch, which never runs
    # initialize_paper_mode_runtime_state; mirror its rank-scoped state path here.
    if gaussians._paper_optimizer_state_mode == 'resident_ssd_cache':
        state_root = os.path.join(str(getattr(args, 'model_path', '')), 'optimizer_state_ssd')
        if distributed_context is not None and getattr(distributed_context, 'enabled', False):
            state_root = os.path.join(state_root, f'rank_{int(distributed_context.rank)}')
        elif str(getattr(args, 'tide_distributed_mode', 'off')).lower() == 'gaussian_sharded':
            state_root = os.path.join(state_root, f"rank_{int(os.environ.get('RANK', '0'))}")
        gaussians._paper_optimizer_state_dir = state_root
    _enable_optimizer_churn_logging("pure_ssd_gpu_resident")
    camera_batch_prefetcher = CameraBatchPrefetcher(train_dataset)
    resources.callback(camera_batch_prefetcher.close)
    timeline_writer = (
        get_distributed_metrics_writer(gaussians, distributed_context)
        if metrics_enabled
        else None
    )
    if timeline_writer is not None:
        resources.callback(timeline_writer.close)
    diagnostic = None
    if getattr(args, "tide_scaling_diag", False):
        diagnostic = scaling_diag.enable(args.log_folder, distributed_context.rank, args.bsz)
        resources.callback(diagnostic.stop)
    if timeline_writer is not None and timeline_writer.timeline_enabled:
        set_timeline_enabled = getattr(
            storage_adapter.cache, "set_timeline_enabled", None
        )
        if callable(set_timeline_enabled):
            set_timeline_enabled(True)
    current_distributed_plan = None
    initial_optimizer_step = optimizer_step_from_iteration(
        start_from_this_iteration,
        int(args.bsz),
    )
    if initial_optimizer_step != completed_optimizer_steps + 1:
        raise ValueError(
            "Resume optimizer clock is inconsistent with start iteration: "
            f"next_step={completed_optimizer_steps + 1} "
            f"iteration_step={initial_optimizer_step}"
        )
    camera_scheduler = CameraBatchScheduler(
        ssd_training_schedule, args.bsz,
        schedule_ordering=getattr(args, "ssd_schedule_ordering", "trajectory"),
    )
    next_schedule = camera_scheduler.batch(start_from_this_iteration)
    equal_cameras = distributed_enabled and args.tide_camera_assignment.lower() == "equal"
    if distributed_enabled:
        current_distributed_plan, _ = _build_distributed_plan(
            schedule_info=next_schedule,
            context=distributed_context,
            planner=distributed_planner,
            storage_adapter=storage_adapter,
            training_schedule=ssd_training_schedule,
            iteration=start_from_this_iteration,
            batch_size=args.bsz,
            schedule_ordering=getattr(args, "ssd_schedule_ordering", "trajectory"),
        )
        initial_camera_ids = current_distributed_plan.rank_camera_ids[
            distributed_context.rank
        ]
        initial_resident = current_distributed_plan.rank_resident_blocks[
            distributed_context.rank
        ]
        gaussians._block_reader.hint_future(
            initial_resident,
            target_iteration=start_from_this_iteration,
        )
    else:
        initial_camera_ids = next_schedule.batch_indices
    if use_plan_process:
        def start_plan_process():
            from strategies.tide_engine.plan_process import PlanProcess
            service = PlanProcess(distributed_planner)
            resources.callback(service.close)
            return service

        plan_process = _run_synchronized_training_phase(
            distributed_context, phase="start CPU planner",
            operation=start_plan_process if distributed_context.is_rank0 else None,
        )
    camera_batch_prefetcher.submit(initial_camera_ids)
    train_camera_prep_cache = CameraPrepCache(namespace="train")
    micro_cameras = distributed_enabled and getattr(args, "tide_forward_pipeline", "off") == "micro"
    # ============================================================================
    # STAGE 2: MAIN TRAINING LOOP
    # ============================================================================

    forced_active_sh_degree = int(
        getattr(args, "tide_force_active_sh_degree", -1)
    )
    if not -1 <= forced_active_sh_degree <= int(gaussians.max_sh_degree):
        raise ValueError(
            "tide_force_active_sh_degree must be -1 or an integer in "
            f"[0, {int(gaussians.max_sh_degree)}], got "
            f"{forced_active_sh_degree}"
        )
    if forced_active_sh_degree >= 0:
        gaussians.active_sh_degree = forced_active_sh_degree
        log_file.write(
            "[SH DIAGNOSTIC] forcing active_sh_degree="
            f"{forced_active_sh_degree} for every batch\n"
        )

    for iteration in range(
        start_from_this_iteration, opt_args.iterations + 1, args.bsz
    ):
        step_start_unix_ns = time.time_ns()
        step_start_mono_ns = time.monotonic_ns()
        if diagnostic is not None:
            diagnostic.step = (iteration - 1) // args.bsz + 1
        clock = PhaseClock(capture_spans=bool(timeline_writer is not None and
                                              timeline_writer.light_timeline_enabled))
        with tide_range("tide.batch.step"), clock:
            batch_metrics = {}
            if storage_adapter is not None:
                with tide_range("tide.storage.health"):
                    _run_synchronized_training_phase(
                        distributed_context, phase="storage health",
                        operation=storage_adapter.assert_storage_healthy,
                    )
            # # rewrite the checking iterations
            # ------------------------------------------------------------------------
            # 2.1: Iteration setup and profiling
            # ------------------------------------------------------------------------
            # Optional: trace CUDA memory usage for debugging
            if args.trace_cuda_mem:
                if (iteration % args.log_interval) == 1 or (
                    iteration % args.densification_interval
                ) == 0:
                    torch.cuda.memory._record_memory_history()
                    log_file.write(
                        "[ITER {}] Tracing cuda memory usage.\n".format(iteration)
                    )

            # Update progress bar and iteration state
            if iteration // args.bsz % 30 == 0:
                progress_bar.set_postfix({"Loss": f"{ema_loss_for_log:.{7}f}"})
            progress_bar.update(args.bsz)
            utils.set_cur_iter(iteration)
            optimizer_step = optimizer_step_from_iteration(iteration, int(args.bsz))
            if optimizer_step != completed_optimizer_steps + 1:
                raise RuntimeError(
                    "Global optimizer clock diverged from the training iteration: "
                    f"iteration={iteration} step={optimizer_step} "
                    f"completed={completed_optimizer_steps}"
                )
            gaussians.update_learning_rate(iteration)  # Learning rate scheduling
            num_trained_batches += 1
            last_iteration = iteration

            # Optional: reset memory tracking for per-iteration profiling
            if args.reset_each_iter:
                torch.cuda.reset_max_memory_cached()
                torch.cuda.reset_peak_memory_stats()
                torch.cuda.reset_max_memory_allocated()

            # Start timing this iteration

            # Optional: NSight Systems profiling
            if args.nsys_profile:
                if iteration == args.nsys_profile_start_iter:
                    torch.cuda.cudart().cudaProfilerStart()
                if (
                    iteration == args.nsys_profile_end_iter
                    or iteration == opt_args.iterations
                ):
                    torch.cuda.cudart().cudaProfilerStop()

            # Gradually increase spherical harmonics degree (every 1000 iterations)
            if forced_active_sh_degree >= 0:
                gaussians.active_sh_degree = forced_active_sh_degree
            elif utils.check_update_at_this_iter(iteration, args.bsz, 1000, 0):
                gaussians.oneupSHdegree()

            # ------------------------------------------------------------------------
            # 2.2: Load training data (camera images)
            # ------------------------------------------------------------------------

            if (
                optimizer_churn_tsv is None
                and getattr(args, 'pure_ssd_offload', False)
                and str(getattr(args, 'paper_optimizer_backend', '')).lower() == 'gpu_resident'
                and str(getattr(args, 'paper_optimizer_state_mode', '')).lower()
                in {'resident_blocks', 'resident_cpu_cache', 'resident_ssd_cache'}
            ):
                _enable_optimizer_churn_logging("pure_ssd_gpu_resident")

            clock.mark('wall_schedule_ms')
            with tide_range("tide.cpu.camera.schedule"):
                schedule_info = next_schedule
                if schedule_info.iteration != iteration:
                    raise RuntimeError(f"Camera schedule mismatch at iteration {iteration}")
                next_iteration = iteration + args.bsz
                next_schedule = (camera_scheduler.batch(next_iteration)
                                 if next_iteration <= opt_args.iterations else None)
            global_batch_indices = schedule_info.batch_indices
            if distributed_context.is_rank0:
                canonical_batch_start_position = (
                    effective_trajectory_offset + int(schedule_info.batch_start_cam)
                ) % len(ssd_training_schedule)
                _append_camera_batch_metrics(
                    args.log_folder,
                    {
                        "iteration": int(iteration),
                        "optimizer_step": int(optimizer_step),
                        "trajectory_start_offset": int(effective_trajectory_offset),
                        "batch_start_position": int(canonical_batch_start_position),
                        "camera_count": len(global_batch_indices),
                        "camera_ids_json": json.dumps(
                            [int(camera_id) for camera_id in global_batch_indices],
                            separators=(",", ":"),
                        ),
                    },
                )
            if distributed_enabled:
                if (
                    current_distributed_plan is None
                    or current_distributed_plan.iteration != iteration
                    or current_distributed_plan.global_camera_ids != global_batch_indices
                ):
                    raise RuntimeError(
                        f"Distributed plan mismatch at iteration {iteration}"
                    )
                batch_indices = current_distributed_plan.rank_camera_ids[
                    distributed_context.rank
                ]
            else:
                batch_indices = global_batch_indices
            matched_checkpoint_iterations = [
                checkpoint_iteration
                for checkpoint_iteration in args.checkpoint_iterations
                if iteration <= checkpoint_iteration < next_iteration
            ]
            checkpoint_planner_state = (
                distributed_planner.snapshot_state()
                if matched_checkpoint_iterations and distributed_enabled and distributed_context.is_rank0
                else None
            )
            epoch = schedule_info.epoch
            within_epoch_idx = schedule_info.within_epoch_idx
            n_batches = schedule_info.num_batches
            epoch_camera_offset = schedule_info.epoch_camera_offset

            if optimizer_churn_tsv is not None:
                if optimizer_churn_state['current_epoch'] is None:
                    optimizer_churn_state['current_epoch'] = epoch
                elif epoch != optimizer_churn_state['current_epoch']:
                    _write_optimizer_churn_epoch(
                        epoch_zero_based=optimizer_churn_state['current_epoch'],
                        iteration_end=max(start_from_this_iteration, iteration - args.bsz),
                    )
                    optimizer_churn_state['current_epoch'] = epoch
            clock.mark(None)

            clock.mark('wall_cam_prefetch_wait_ms')
            with tide_range("tide.wait.camera_prefetch"):
                batched_cameras = camera_batch_prefetcher.get(batch_indices)
            clock.mark(None)
            next_distributed_prediction = None
            next_distributed_rank0_preview = None
            next_distributed_plan_handle = None
            clock.mark('wall_plan_dispatch_ms')
            state_prefetch = state_prefetch_dispatcher(gaussians) if distributed_enabled else None
            if async_distributed_plan and next_iteration <= opt_args.iterations:
                next_distributed_plan_handle = _start_async_distributed_plan(
                    schedule_info=next_schedule,
                    plan_process=plan_process,
                    context=distributed_context,
                    planner=distributed_planner,
                    storage_adapter=storage_adapter,
                    block_reader=getattr(gaussians, "_block_reader", None),
                    current_resident_blocks=current_distributed_plan.rank_resident_blocks[
                        distributed_context.rank
                    ],
                    training_schedule=ssd_training_schedule,
                    iteration=next_iteration,
                    batch_size=args.bsz,
                    schedule_ordering=getattr(
                        args, "ssd_schedule_ordering", "trajectory"
                    ),
                    state_prefetch=state_prefetch,
                    current_iteration=iteration,
                )
            elif distributed_enabled and next_iteration <= opt_args.iterations:
                preview_start_ns = time.perf_counter_ns()
                with tide_range("tide.cpu.plan.preview.total"):
                    (
                        next_distributed_prediction,
                        _,
                        next_distributed_rank0_preview,
                    ) = _preview_distributed_plan(
                        schedule_info=next_schedule,
                        context=distributed_context,
                        planner=distributed_planner,
                        storage_adapter=storage_adapter,
                        training_schedule=ssd_training_schedule,
                        iteration=next_iteration,
                        batch_size=args.bsz,
                        schedule_ordering=getattr(
                            args, "ssd_schedule_ordering", "trajectory"
                        ),
                    )
                preview_end_ns = time.perf_counter_ns()
                if timeline_writer is not None:
                    timeline_writer.write_timeline_event(
                        name="preview_plan",
                        lane="cpu",
                        start_ns=preview_start_ns,
                        end_ns=preview_end_ns,
                        iteration=iteration,
                        target_iteration=next_iteration,
                    )
                rank = distributed_context.rank
                current_resident = set(
                    current_distributed_plan.rank_resident_blocks[rank]
                )
                predicted_resident = set(
                    next_distributed_prediction.rank_resident_blocks[rank]
                )
                with tide_range("tide.state.prefetch.plan.enqueue"):
                    state_prefetch.request(
                        target_iteration=next_iteration,
                        predicted=predicted_resident,
                        current_plan_resident=current_resident,
                        current_iteration=iteration,
                    )
                with tide_range("tide.io.ssd.prefetch.submit"):
                    gaussians._block_reader.hint_future(
                        sorted(predicted_resident - current_resident),
                        target_iteration=next_iteration,
                    )

            if next_schedule is not None and (not distributed_enabled or equal_cameras):
                with tide_range("tide.cpu.camera.prefetch.submit"):
                    ids = next_schedule.batch_indices
                    if equal_cameras:
                        local = len(ids) // distributed_context.world_size
                        start = distributed_context.rank * local
                        ids = ids[start:start + local]
                    camera_batch_prefetcher.submit(ids)
            clock.mark(None)

            if iteration % 100 == 0:
                log_file.write(
                    f"[SSD Schedule] Iter {iteration}: epoch={epoch}, "
                    f"within_epoch_batch={within_epoch_idx}/{n_batches}, "
                    f"camera_offset={epoch_camera_offset}, "
                    f"Global camera indices: {global_batch_indices[:3]}..."
                    f"{global_batch_indices[-1]}; local={batch_indices}\n"
                )


            # ------------------------------------------------------------------------
            # 2.3: Transfer camera matrices to GPU
            # ------------------------------------------------------------------------
            camera_timings = {}
            clock.mark('wall_cam_h2d_ms')
            with tide_range("tide.gpu.transfer.h2d"), torch.no_grad():
                with tide_range("tide.cpu.camera.h2d.submit"):
                    _prepare_camera_batch_on_gpu(
                        batched_cameras, batch_indices, prep_cache=train_camera_prep_cache,
                        timings=camera_timings if metrics_enabled else None,
                        batched_matrices=getattr(args, "tide_batched_camera_matrices", False),
                        micro_only=micro_cameras,
                    )
            clock.mark(None)
            assert args.bsz > 1, "Pipelined offload requires batch size > 1"
            clock.mark('wall_micro_exec_ms')
            with tide_range("tide.batch.compute"):
                gaussians._tide_async_plan_handle = next_distributed_plan_handle
                losses, ordered_cams, sparsity = train_tide_batch(
                    gaussians=gaussians,
                    scene=scene,
                    batched_cameras=batched_cameras,
                    parameters_grad_buffer=gaussians.parameters_grad_buffer,
                    background=background,
                    pipe_args=pipe_args,
                    comm_stream=comm_stream,
                    perm_generator=perm_generator,
                    storage_adapter=storage_adapter,
                    training_schedule=ssd_training_schedule,
                    distributed_plan=current_distributed_plan,
                    distributed_context=distributed_context,
                    optimizer_step=optimizer_step,
                    phase_clock=clock,
                    metrics_holder=batch_metrics,
                )
            clock.mark(None)

            completed_optimizer_steps = optimizer_step
            gaussians._tide_global_optimizer_step = int(completed_optimizer_steps)
            args._tide_global_optimizer_step = int(completed_optimizer_steps)

            clock.mark('wall_mem_monitor_ms')
            mem_mon.tick(iteration)
            clock.mark(None)

            clock.mark('wall_loss_logging_ms')
            if len(losses) == 0:
                if distributed_enabled:
                    raise RuntimeError(
                        f"Distributed rank {distributed_context.rank} produced no loss at "
                        f"iteration {iteration}"
                    )
                log_file.write(
                    f"[WARNING] Iteration {iteration}: All {len(batched_cameras)} cameras see no Gaussians; "
                    "skipping optimizer step.\n"
                )
                for camera in batched_cameras:
                    camera.original_image = None
                continue

            batched_cameras = [batched_cameras[i] for i in ordered_cams]

            with tide_range("tide.cpu.loss_sync"):
                batched_losses = torch.stack(losses)
                local_loss_cpu = batched_losses.cpu().numpy()
            if distributed_enabled:
                local_payload = {
                    "records": [
                        (
                            int(camera.global_idx),
                            float(loss),
                            str(camera.image_name),
                        )
                        for camera, loss in zip(batched_cameras, local_loss_cpu)
                    ],
                    "sparsity": float(sparsity),
                }
                with tide_range("tide.comm.loss.gather"), clock_phase('wall_rank_sync_ms'):
                    rank_payloads = distributed_context.gather_loss_records(local_payload)
                batched_loss_cpu, logged_image_names, logged_sparsity = _order_distributed_losses(
                    rank_payloads, global_batch_indices,
                )
            else:
                batched_loss_cpu = local_loss_cpu
                logged_image_names = [camera.image_name for camera in batched_cameras]
                logged_sparsity = sparsity
            ema_loss_for_log = (
                batched_loss_cpu.mean()
                if ema_loss_for_log is None
                else 0.6 * ema_loss_for_log + 0.4 * batched_loss_cpu.mean()
            )

            with tide_range("tide.cpu.logging"):
                if not distributed_enabled or distributed_context.is_rank0:
                    train_dataset.update_losses(batched_loss_cpu)

                batched_loss_cpu = [round(loss, 6) for loss in batched_loss_cpu]
                log_file.write(
                    "iteration[{},{}), loss: {} sparsity: {} image: {}\n".format(
                        iteration,
                        iteration + args.bsz,
                        batched_loss_cpu,
                        logged_sparsity,
                        logged_image_names,
                    )
                )
            clock.mark(None)

            clock.mark('wall_plan_finalize_wait_ms')
            if distributed_enabled:
                next_distributed_plan = None
                if next_iteration <= opt_args.iterations:
                    if next_distributed_plan_handle is not None:
                        join_start = time.monotonic_ns() if metrics_enabled else None
                        async_result = next_distributed_plan_handle.wait()
                        if metrics_enabled and batch_metrics:
                            batch_metrics["sub_plan_join_ms"] = (time.monotonic_ns() - join_start) / 1e6
                            for field, key in (("bg_plan_request_pack_ms", "bg_plan_request_pack_ms"),
                                               ("bg_plan_result_transfer_ms", "bg_plan_result_transfer_ms"),
                                               ("bg_plan_result_pack_ms", "bg_plan_result_pack_ms"),
                                               ("bg_plan_cpu_select_ms", "plan_cpu_background_ms"),
                                               ("bg_plan_publish_ms", "plan_publish_ms")):
                                if key in async_result:
                                    batch_metrics[field] = async_result[key]
                        next_distributed_prediction = async_result["plan"]
                        next_distributed_rank0_preview = async_result[
                            "rank0_preview"
                        ]
                    if next_distributed_prediction is None:
                        raise RuntimeError(
                            f"Missing distributed prediction for iteration {next_iteration}"
                        )
                    finalize_start_ns = time.perf_counter_ns()
                    with tide_range("tide.cpu.plan.finalize.total"):
                        next_distributed_plan, _ = _finalize_distributed_plan(
                            schedule_info=next_schedule,
                            context=distributed_context,
                            planner=distributed_planner,
                            storage_adapter=storage_adapter,
                            training_schedule=ssd_training_schedule,
                            iteration=next_iteration,
                            batch_size=args.bsz,
                            schedule_ordering=getattr(args, "ssd_schedule_ordering", "trajectory"),
                            predicted_plan=next_distributed_prediction,
                            rank0_preview=next_distributed_rank0_preview,
                            finalize_plan=getattr(args, "finalize_plan", False),
                            state_prefetch=state_prefetch,
                            current_plan_resident=current_distributed_plan.rank_resident_blocks[
                                distributed_context.rank
                            ],
                        )
                    finalize_end_ns = time.perf_counter_ns()
                    if timeline_writer is not None:
                        timeline_writer.write_timeline_event(
                            name="finalize_plan",
                            lane="cpu",
                            start_ns=finalize_start_ns,
                            end_ns=finalize_end_ns,
                            iteration=iteration,
                            target_iteration=next_iteration,
                        )
                    rank = distributed_context.rank
                    if next_distributed_plan.prediction_replanned:
                        current_resident = set(
                            current_distributed_plan.rank_resident_blocks[rank]
                        )
                        next_resident = set(
                            next_distributed_plan.rank_resident_blocks[rank]
                        )
                        predicted_resident = set(
                            next_distributed_prediction.rank_resident_blocks[rank]
                        )
                        with tide_range("tide.io.ssd.prefetch.submit"):
                            gaussians._block_reader.hint_future(
                                sorted(
                                    (next_resident - current_resident)
                                    - (predicted_resident - current_resident)
                                ),
                                target_iteration=next_iteration,
                            )
                    if not equal_cameras:
                        with tide_range("tide.cpu.camera.prefetch.submit"):
                            camera_batch_prefetcher.submit(next_distributed_plan.rank_camera_ids[rank])
                current_distributed_plan = next_distributed_plan
            clock.mark(None)

            clock.mark('wall_post_cleanup_ms')
            periodic_compaction_iteration = crossed_periodic_iteration(
                iteration=iteration,
                batch_size=args.bsz,
                interval_iterations=(
                    args.tide_storage_compaction_interval_iterations
                ),
            )
            is_final_batch = next_iteration > opt_args.iterations
            if is_final_batch:
                _drain_state_prefetch_for_storage_shutdown(distributed_context, gaussians)
            if matched_checkpoint_iterations or is_final_batch:
                _run_synchronized_training_phase(
                    distributed_context,
                    phase="resident dirty flush",
                    operation=storage_adapter.flush_resident_dirty,
                )
            compaction_result = run_compaction_maintenance(
                context=distributed_context,
                storage_adapter=storage_adapter,
                iteration=iteration,
                periodic_iteration=periodic_compaction_iteration,
                target_patch_files=(
                    args.tide_storage_compaction_target_patch_files
                ),
                rank_concurrency=args.tide_storage_compaction_rank_concurrency,
                flush_dirty_cache=bool(
                    matched_checkpoint_iterations or is_final_batch
                ),
            )
            if compaction_result is not None:
                get_distributed_metrics_writer(
                    gaussians,
                    distributed_context,
                ).write_compaction(compaction_result)
                utils.print_rank_0(
                    "[SSD COMPACTION] "
                    f"trigger={compaction_result['trigger']} "
                    f"iteration={compaction_result['iteration']} "
                    f"target_patches="
                    f"{args.tide_storage_compaction_target_patch_files}"
                )
                if is_final_batch:
                    final_storage_maintenance_complete = True

            with torch.no_grad():
                if any(
                    [
                        iteration <= save_iteration < iteration + args.bsz
                        for save_iteration in args.save_iterations
                    ]
                ):

                    skip_msg = (
                        f"[ITER {iteration}] SKIP model save: pure SSD release "
                        "keeps the full parameter table out-of-core. Use "
                        "--checkpoint_iterations for resumable state, or "
                        "tools/export_pure_ssd_checkpoint_to_ply.py for PLY preview/export.\n"
                    )
                    utils.print_rank_0(skip_msg.rstrip())
                    log_file.write(skip_msg)


                # ------------------------------------------------------------------------
                # 2.10: Save training checkpoint (for resuming)
                # ------------------------------------------------------------------------
                if matched_checkpoint_iterations:
                    checkpoint_iteration = matched_checkpoint_iterations[-1]
                    save_folder = os.path.join(
                        scene.model_path,
                        "checkpoints",
                        str(checkpoint_iteration),
                    )
                    utils.print_rank_0(
                        f"\n[ITER {iteration}] Saving Pure SSD Checkpoint {checkpoint_iteration}"
                    )
                    log_file.write(
                        f"[ITER {iteration}] Saving Pure SSD Checkpoint {checkpoint_iteration}\n"
                    )
                    _run_synchronized_training_phase(
                        distributed_context,
                        phase="checkpoint writeback drain",
                        operation=storage_adapter.drain_cache_writebacks,
                    )
                    pure_ssd_checkpoint_mode = str(
                        getattr(args, "pure_ssd_checkpoint_mode", "incremental")
                    ).lower()
                    if distributed_enabled:
                        write_distributed_incremental_checkpoint(
                            context=distributed_context,
                            storage_adapter=storage_adapter,
                            gaussians=gaussians,
                            checkpoint_dir=save_folder,
                            iteration=checkpoint_iteration,
                            next_iteration=iteration + args.bsz,
                            args=args,
                            block_owner=args._tide_block_owner,
                            planner_state=checkpoint_planner_state,
                            global_optimizer_step=completed_optimizer_steps,
                            log_file=log_file,
                        )
                    elif pure_ssd_checkpoint_mode == "snapshot":
                        write_pure_ssd_snapshot_checkpoint(
                            storage_adapter=storage_adapter,
                            gaussians=gaussians,
                            checkpoint_dir=save_folder,
                            iteration=checkpoint_iteration,
                            next_iteration=iteration + args.bsz,
                            args=args,
                            chunk_blocks=getattr(args, "pure_ssd_checkpoint_chunk_blocks", 256),
                            log_file=log_file,
                        )
                    else:
                        write_pure_ssd_incremental_checkpoint(
                            storage_adapter=storage_adapter,
                            gaussians=gaussians,
                            checkpoint_dir=save_folder,
                            iteration=checkpoint_iteration,
                            next_iteration=iteration + args.bsz,
                            args=args,
                            log_file=log_file,
                        )
                    prune_operation = None
                    if not distributed_enabled or distributed_context.is_rank0:
                        prune_operation = lambda: prune_checkpoint_history(
                            scene.model_path,
                            keep_last=getattr(args, "pure_ssd_checkpoint_keep_last", 2),
                            log_file=log_file,
                        )
                    _run_synchronized_training_phase(
                        distributed_context,
                        phase="checkpoint history prune",
                        operation=prune_operation,
                    )
                    with clock_phase('wall_rank_sync_ms'):
                        distributed_context.barrier()

            # ------------------------------------------------------------------------
            # 2.12: Iteration cleanup
            # ------------------------------------------------------------------------
            if storage_adapter is None:
                torch.cuda.synchronize()

            # Release camera image memory
            for viewpoint_cam in batched_cameras:
                viewpoint_cam.original_image = None

            # Dump CUDA memory trace if enabled
            if args.trace_cuda_mem:
                if (iteration % args.log_interval) == 1 or (
                    iteration % args.densification_interval
                ) == 0:
                    dump_name = args.log_folder + f"/trace_dump/iter={iteration}"
                    torch.cuda.memory._dump_snapshot(filename=dump_name)
                    torch.cuda.memory._record_memory_history(enabled=None)

            utils.memory_report("at the end of the iteration")
            log_file.flush()
            clock.mark(None)
            full_row = dict(batch_metrics)
            full_row.update(clock.finish())
            step_end_unix_ns = time.time_ns()
            step_end_mono_ns = time.monotonic_ns()
            # Inactive measured phases are exact zeros; optional diagnostics stay None.
            from strategies.tide_engine.distributed_metrics import BATCH_FIELDS
            for field in BATCH_FIELDS:
                if field.startswith("wall_"):
                    if full_row.get(field) is None:
                        full_row[field] = 0.0
            full_row.update(camera_timings)
            full_row.update(step_start_unix_ns=step_start_unix_ns,
                            step_end_unix_ns=step_end_unix_ns,
                            step_start_mono_ns=step_start_mono_ns,
                            step_end_mono_ns=step_end_mono_ns)
            if distributed_enabled and timeline_writer is not None and batch_metrics:
                timeline_writer.emit_batch(full_row, clock.spans)


    log_file.write("[TideGS] training loop complete\n")
    log_file.flush()
    if optimizer_churn_tsv is not None and optimizer_churn_state['current_epoch'] is not None:
        _write_optimizer_churn_epoch(
            epoch_zero_based=optimizer_churn_state['current_epoch'],
            iteration_end=last_iteration if last_iteration is not None else opt_args.iterations,
        )
        optimizer_churn_tsv.close()
        optimizer_churn_tsv = None

    if distributed_enabled and getattr(args, "tide_cuda_graph", "off") != "off":
        graph_stats = {
            name: value
            for name, value in getattr(gaussians, "_tide_distributed_last_step", {}).items()
            if name.startswith("cuda_graph_")
        }
        log_file.write(f"[CUDA GRAPH] {json.dumps(graph_stats, sort_keys=True)}\n")

    camera_prefetch_stats = camera_batch_prefetcher.get_stats()
    camera_batch_prefetcher.close()
    log_file.write(
        "[CAMERA PREFETCH] "
        f"batches={camera_prefetch_stats['batches']} "
        f"ready_hits={camera_prefetch_stats['ready_hits']} "
        f"wait_seconds={camera_prefetch_stats['wait_seconds']:.6f}\n"
    )

    # ============================================================================
    # STAGE 3: POST-TRAINING CLEANUP AND REPORTING
    # ============================================================================

    # Clean up CUDA resources
    del comm_stream

    # Log peak memory usage
    log_file.write(
        "Max Memory usage: {} GB.\n".format(
            torch.cuda.max_memory_allocated() / 1024 / 1024 / 1024
        )
    )

    # Close progress bar and clean up scene
    progress_bar.close()
    mem_mon.close()

    if storage_adapter is not None:
        from strategies.tide_engine.engine import shutdown_double_buffer_gpu

        with clock_phase('wall_rank_sync_ms'):
            distributed_context.barrier()
        if metrics_enabled and distributed_enabled:
            _run_synchronized_training_phase(
                distributed_context, phase="rank metrics flush",
                operation=timeline_writer.finalize_rank,
            )
            _run_synchronized_training_phase(
                distributed_context, phase="batch metrics merge",
                operation=timeline_writer.finalize_global,
            )
        if metrics_enabled and not distributed_enabled:
            legacy_collector = getattr(
                gaussians, "_tide_legacy_cuda_metrics_collector", None
            )
            _run_synchronized_training_phase(
                distributed_context,
                phase="legacy metrics finalize",
                operation=(
                    None
                    if legacy_collector is None
                    else legacy_collector.finalize
                ),
            )
        _drain_state_prefetch_for_storage_shutdown(distributed_context, gaussians)
        if not final_storage_maintenance_complete:
            _run_synchronized_training_phase(
                distributed_context,
                phase="shutdown resident dirty flush",
                operation=storage_adapter.flush_resident_dirty,
            )
            compaction_result = run_compaction_maintenance(
                context=distributed_context,
                storage_adapter=storage_adapter,
                iteration=opt_args.iterations,
                periodic_iteration=None,
                target_patch_files=(
                    args.tide_storage_compaction_target_patch_files
                ),
                rank_concurrency=(
                    args.tide_storage_compaction_rank_concurrency
                ),
                forced_trigger="shutdown",
                flush_dirty_cache=True,
            )
            if compaction_result is not None:
                _run_synchronized_training_phase(
                    distributed_context,
                    phase="compaction metrics write",
                    operation=lambda: get_distributed_metrics_writer(
                        gaussians,
                        distributed_context,
                    ).write_compaction(compaction_result),
                )
        _run_synchronized_training_phase(
            distributed_context,
            phase="storage shutdown",
            operation=lambda: storage_adapter.shutdown(
                compact_storage=False
            ),
        )
        _run_synchronized_training_phase(
            distributed_context,
            phase="optimizer state shutdown",
            operation=lambda: getattr(
                getattr(gaussians, "_paper_gpu_resident_optimizer", None),
                "close",
                lambda: None,
            )(),
        )
        if metrics_enabled:
            def finalize_distributed_metrics():
                metrics_writer = get_distributed_metrics_writer(
                    gaussians,
                    distributed_context,
                )
                metrics_writer.write_state_prefetch_final(
                    getattr(gaussians, "_paper_gpu_resident_optimizer", None)
                )
                pending_io_events = storage_adapter.cache.drain_io_events()
                fallback_io_iteration = int(
                    last_iteration
                    if last_iteration is not None
                    else opt_args.iterations
                )
                for event in pending_io_events:
                    if (
                        event.get("operation")
                        in {"gpu_d2h", "cpu_cache_commit", "ssd_write_async", "ssd_write_sync"}
                        and event.get("origin_iteration") is None
                    ):
                        # Compatibility for writeback events emitted without source attribution.
                        event["origin_iteration"] = fallback_io_iteration
                metrics_writer.write_io_events(
                    pending_io_events
                )
                metrics_writer.finalize_async_metrics()
                metrics_writer.close()
                if diagnostic is not None:
                    diagnostic.finish()

            _run_synchronized_training_phase(
                distributed_context,
                phase="distributed metrics finalize",
                operation=finalize_distributed_metrics,
            )
        _run_synchronized_training_phase(
            distributed_context,
            phase="double buffer shutdown",
            operation=shutdown_double_buffer_gpu,
        )
        with clock_phase('wall_rank_sync_ms'):
            distributed_context.barrier()

    scene.clean_up()

    # Stop profiler if active
    if args.nsys_profile:
        torch.cuda.cudart().cudaProfilerStop()


if __name__ == "__main__":
    # Set up command line argument parser
    parser = ArgumentParser(description="Training script parameters")
    ap = AuxiliaryParams(parser)
    lp = ModelParams(parser)
    op = OptimizationParams(parser)
    pp = PipelineParams(parser)
    bench_p = BenchmarkParams(parser)
    debug_p = DebugParams(parser)
    args = parser.parse_args(sys.argv[1:])

    init_args(args)

    args = utils.get_args()
    distributed_context = DistributedContext.initialize(args)
    root_log_folder = args.log_folder

    if distributed_context.is_rank0:
        os.makedirs(root_log_folder, exist_ok=True)
        os.makedirs(args.model_path, exist_ok=True)
        serializable_args = {
            key: value for key, value in vars(args).items() if not key.startswith("_")
        }
        with open(os.path.join(root_log_folder, "args.json"), "w") as f:
            json.dump(serializable_args, f, default=str)
    with clock_phase('wall_rank_sync_ms'):
        distributed_context.barrier()

    if distributed_context.enabled and not distributed_context.is_rank0:
        args.log_folder = os.path.join(
            root_log_folder, f"rank_{distributed_context.rank}"
        )
    os.makedirs(args.log_folder, exist_ok=True)
    if args.trace_cuda_mem:
        os.makedirs(os.path.join(args.log_folder, "trace_dump"), exist_ok=True)

    log_file = open(
        os.path.join(args.log_folder, "python.log"),
        "a" if args.auto_start_checkpoint else "w",
    )
    utils.set_log_file(log_file)

    try:
        worker_quiet = args.quiet or (
            distributed_context.enabled and not distributed_context.is_rank0
        )
        safe_state(worker_quiet, log_file=log_file)
        print_all_args(args, log_file)

        p = psutil.Process()
        log_file.write(
            f"Initial pinned memory: {p.memory_info().shared / 1024 / 1024 / 1024} GB\n"
        )

        training(lp.extract(args), op.extract(args), pp.extract(args), args, log_file)
        utils.print_rank_0("\nTraining complete.")
    finally:
        log_file.flush()
        log_file.close()
        distributed_context.close()
