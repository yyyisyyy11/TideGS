#!/usr/bin/env python3
"""Read-only quality evaluation for a Pure SSD checkpoint."""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from strategies.tide_engine.checkpoint_validation import (  # noqa: E402
    normalize_resident_policy,
)
from tools.eval_pipeline import prefetch_one, score_views  # noqa: E402
from tools.pure_ssd_quality_utils import (  # noqa: E402
    CheckpointShardBlockReader,
    OwnerRoutedBlockReader,
    checkpoint_tree_fingerprint,
    compute_next_resident_transition,
    fingerprint_camera_schedule,
    psnr_from_mse,
    select_initial_resident_blocks,
    select_preview_indices,
    summarize_metric_rows,
    summarize_values,
    validate_resident_configuration,
    write_tsv,
)
from tools.pure_ssd_image_io import (  # noqa: E402
    load_evaluation_camera,
    load_test_scene_metadata,
    normalize_gt_image,
)


EVAL_BATCH_SIZE = 2
RESIDENT_POLICY = "topc_balanced"
RESIDENT_LAMBDA = 0.3
RESIDENT_RECENCY_DECAY = 0.95
BALANCED_SEED_FRACTION = 0.25
RESIDENT_CAPACITY = 2048
# Quality evaluation always reads source images so decoded-cache provenance or
# Train/Test basename collisions cannot affect the reported metrics.
QUALITY_GT_SOURCE = "source_image"


def shared_schedule_cache_dir(output_dir: Path) -> Path:
    """Place the A/B schedule cache beside both evaluator output directories."""
    return output_dir.resolve().parent / "camera_schedule_cache"


PER_CAMERA_FIELDS = (
    "camera_index",
    "image_name",
    "schedule_position",
    "batch_index",
    "camera_visible_blocks",
    "camera_resident_blocks",
    "batch_visible_blocks",
    "resident_blocks",
    "resident_coverage",
    "rendered_gaussians",
    "psnr",
    "ssim",
    "lpips_alex",
    "render_ms",
)


def _load_run_args(run_dir: Path) -> Namespace:
    args_path = run_dir / "args.json"
    if not args_path.is_file():
        raise FileNotFoundError(f"training args.json not found: {args_path}")
    with open(args_path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"expected a JSON object in {args_path}")
    return Namespace(**payload)


def _resolve_evaluation_resident_capacity(
    checkpoint: Dict[str, object],
    training_args: Namespace,
    override: int | None,
) -> int:
    if override is not None:
        return int(override)

    root = checkpoint.get("root_manifest") or {}
    version = int(root.get("checkpoint_version", 1)) if root else None
    if version == 1 and "per_rank_capacity_blocks" in root:
        capacity = int(root["per_rank_capacity_blocks"])
        return capacity if capacity == -1 else capacity * int(root["world_size"])
    if "global_capacity_blocks" in root:
        return int(root["global_capacity_blocks"])
    return int(
        getattr(
            training_args,
            "paper_resident_capacity_blocks",
            RESIDENT_CAPACITY,
        )
    )


def _load_evaluation_checkpoint(checkpoint_dir: Path) -> Dict[str, object]:
    """Load a single-rank or rank-sharded checkpoint for read-only evaluation."""
    import numpy as np

    from storage.distributed_checkpoint import (
        is_distributed_checkpoint,
        load_distributed_checkpoint_root,
    )
    from storage.pure_ssd_checkpoint import load_pure_ssd_checkpoint_manifest

    checkpoint_dir = checkpoint_dir.resolve()
    if not is_distributed_checkpoint(checkpoint_dir):
        manifest = load_pure_ssd_checkpoint_manifest(checkpoint_dir)
        return {
            "kind": "single_rank",
            "manifest": manifest,
            "rank_manifests": [manifest],
            "root_manifest": None,
            "block_owner": None,
            "world_size": 1,
        }

    root = load_distributed_checkpoint_root(
        checkpoint_dir,
        verify_integrity=True,
    )
    world_size = int(root["world_size"])
    rank_entries = list(root["rank_manifests"])
    if world_size <= 1 or len(rank_entries) != world_size:
        raise ValueError(
            f"invalid distributed checkpoint ranks: world_size={world_size} "
            f"rank_manifests={len(rank_entries)}"
        )

    bounds_path = Path(str(root["block_bounds"]))
    owner_path = Path(str(root["block_owner"]))
    if not bounds_path.is_absolute():
        bounds_path = checkpoint_dir / bounds_path
    if not owner_path.is_absolute():
        owner_path = checkpoint_dir / owner_path
    bounds_path = bounds_path.resolve()
    owner_path = owner_path.resolve()
    if not bounds_path.is_file():
        raise FileNotFoundError(f"distributed block bounds not found: {bounds_path}")
    if not owner_path.is_file():
        raise FileNotFoundError(f"distributed block owner map not found: {owner_path}")

    rank_manifests = []
    for rank, entry in enumerate(rank_entries):
        rank_dir = Path(str(entry))
        if not rank_dir.is_absolute():
            rank_dir = checkpoint_dir / rank_dir
        manifest = load_pure_ssd_checkpoint_manifest(rank_dir.resolve())
        manifest["block_bounds"] = str(bounds_path)
        manifest["next_iteration"] = int(root["next_iteration"])
        manifest["_tide_distributed_rank"] = rank
        rank_manifests.append(manifest)

    metadata_fields = ("total_points", "num_blocks", "block_size", "param_dim")
    primary = rank_manifests[0]
    for rank, manifest in enumerate(rank_manifests[1:], start=1):
        for field in metadata_fields:
            if int(manifest[field]) != int(primary[field]):
                raise ValueError(
                    f"distributed rank {rank} {field} mismatch: "
                    f"{manifest[field]} != {primary[field]}"
                )
        if int(manifest.get("active_sh_degree", 0)) != int(
            primary.get("active_sh_degree", 0)
        ):
            raise ValueError(f"distributed rank {rank} active_sh_degree mismatch")
        if str(manifest.get("checkpoint_type")) != str(primary.get("checkpoint_type")):
            raise ValueError(f"distributed rank {rank} checkpoint_type mismatch")
    for field in metadata_fields:
        if field in root and int(root[field]) != int(primary[field]):
            raise ValueError(
                f"distributed root {field} mismatch: "
                f"{root[field]} != {primary[field]}"
            )
    block_owner = np.load(owner_path, allow_pickle=False)
    if tuple(block_owner.shape) != (int(primary["num_blocks"]),):
        raise ValueError(
            f"block_owner shape mismatch: got {tuple(block_owner.shape)}, "
            f"expected {(int(primary['num_blocks']),)}"
        )
    if not np.issubdtype(block_owner.dtype, np.integer):
        raise ValueError(f"block_owner must have an integer dtype, got {block_owner.dtype}")
    invalid_owner = np.flatnonzero((block_owner < 0) | (block_owner >= world_size))
    if invalid_owner.size:
        block_id = int(invalid_owner[0])
        raise ValueError(
            f"block_owner[{block_id}]={int(block_owner[block_id])} "
            f"outside [0, {world_size})"
        )

    primary = dict(primary)
    primary["_tide_distributed_root"] = root
    primary["_tide_distributed_checkpoint_dir"] = str(checkpoint_dir)
    primary["_tide_block_owner_file"] = str(owner_path)
    return {
        "kind": "distributed",
        "manifest": primary,
        "rank_manifests": rank_manifests,
        "root_manifest": root,
        "block_owner": block_owner,
        "world_size": world_size,
    }


def _checkpoint_block_reader(checkpoint: Dict[str, object]):
    readers = [
        CheckpointShardBlockReader(manifest)
        for manifest in checkpoint["rank_manifests"]
    ]
    if checkpoint["kind"] == "distributed":
        return OwnerRoutedBlockReader(readers, checkpoint["block_owner"])
    return readers[0]


def _optimizer_provenance(
    training_args: Namespace,
    checkpoint: Dict[str, object],
) -> Dict[str, object]:
    root = checkpoint.get("root_manifest") or {}
    manifest = checkpoint["manifest"]
    checkpoint_provenance = root.get(
        "optimizer_provenance",
        manifest.get("optimizer_provenance", {}),
    )
    if not isinstance(checkpoint_provenance, dict):
        checkpoint_provenance = {"value": checkpoint_provenance}
    names = (
        "paper_optimizer_algorithm",
        "optimizer",
    )
    run_args = {
        name: getattr(training_args, name)
        for name in names
        if hasattr(training_args, name)
    }
    manifest_args = manifest.get("args", {})
    if not isinstance(manifest_args, dict):
        manifest_args = {}
    checkpoint_args = {
        name: manifest_args[name]
        for name in names
        if name in manifest_args
    }
    algorithm = checkpoint_provenance.get(
        "paper_optimizer_algorithm",
        checkpoint_provenance.get(
            "algorithm",
            checkpoint_args.get(
                "paper_optimizer_algorithm",
                run_args.get(
                    "paper_optimizer_algorithm",
                    run_args.get("optimizer", "adam"),
                ),
            ),
        ),
    )
    from strategies.tide_engine.checkpoint_validation import normalize_optimizer_algorithm
    algorithm = normalize_optimizer_algorithm(algorithm)
    return {
        "algorithm": str(algorithm),
        "checkpoint": checkpoint_provenance,
        "checkpoint_args": checkpoint_args,
        "run_args": run_args,
        "global_optimizer_step": root.get(
            "global_optimizer_step",
            manifest.get("global_optimizer_step"),
        ),
        "state_mode": root.get(
            "optimizer_state_mode",
            manifest.get("optimizer_state_mode", "cold_start"),
        ),
        "ema_saved": root.get(
            "optimizer_ema_saved",
            manifest.get("optimizer_ema_saved", False),
        ),
        "curvature_saved": root.get(
            "optimizer_curvature_saved",
            manifest.get("optimizer_curvature_saved", False),
        ),
    }


def _configure_eval_args(
    args: Namespace,
    output_dir: Path,
    checkpoint_dir: Path,
    manifest: Dict[str, object],
    eval_batch_size: int,
) -> Namespace:
    if int(eval_batch_size) <= 0:
        raise ValueError(f"eval-batch-size must be positive, got {eval_batch_size}")
    args.eval = True
    args.bsz = int(eval_batch_size)
    args.model_path = str(output_dir.resolve())
    args.log_folder = args.model_path
    args.start_checkpoint = str(checkpoint_dir.resolve())
    args.auto_start_checkpoint = False
    args.num_train_cameras = -1
    args.num_test_cameras = -1
    args.debug_max_test_cameras = -1
    args.gpu = 0
    args.quiet = False
    args.debug = False
    args.debug_frustum = False
    args.paper_debug_logging = False
    args.tide_debug_logging = False
    args.pure_ssd_disable_schedule_cache = False
    args.pure_ssd_schedule_cache_dir = str(shared_schedule_cache_dir(output_dir))
    args.ssd_cache_dir = str(output_dir / "ssd_eval_cache")
    args.ssd_schedule_ordering = "trajectory"
    args._pure_ssd_resume_manifest = manifest
    args._pure_ssd_prebuilt_manifest = None
    return args


def _collect_camera_blocks(storage_adapter, camera_ids: Sequence[int]) -> Dict[int, List[int]]:
    return {
        int(camera_id): list(storage_adapter.get_visible_blocks(int(camera_id)))
        for camera_id in camera_ids
    }


def _union_blocks(camera_blocks: Dict[int, List[int]]) -> List[int]:
    return sorted({int(block_id) for blocks in camera_blocks.values() for block_id in blocks})


def _prepare_camera(camera, local_uid: int, global_idx: int):
    camera.uid = int(local_uid)
    camera.global_idx = int(global_idx)
    camera.world_view_transform = camera.world_view_transform.cuda(non_blocking=True)
    return camera


def _tensor_to_uint8_image(tensor):
    import torch
    from PIL import Image

    array = (
        tensor.detach()
        .clamp(0.0, 1.0)
        .mul(255.0)
        .round()
        .to(dtype=torch.uint8)
        .permute(1, 2, 0)
        .cpu()
        .numpy()
    )
    return Image.fromarray(array, mode="RGB")


def _safe_preview_name(camera_index: int, image_name: str) -> str:
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", str(image_name)).strip("._") or "camera"
    return f"{int(camera_index):04d}_{stem}.png"


def _save_preview(path: Path, target, render) -> None:
    from PIL import Image, ImageDraw

    gt_image = _tensor_to_uint8_image(target)
    render_image = _tensor_to_uint8_image(render)
    label_height = 28
    canvas = Image.new("RGB", (gt_image.width + render_image.width, gt_image.height + label_height), "white")
    canvas.paste(gt_image, (0, label_height))
    canvas.paste(render_image, (gt_image.width, label_height))
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 7), "GT", fill="black")
    draw.text((gt_image.width + 8, 7), "Render", fill="black")
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)


def _empty_render_like(target, background):
    import torch

    if background is None:
        return torch.zeros_like(target)
    return background[:, None, None].expand_as(target).clone()


def _render_camera(
    *,
    camera,
    local_filter,
    gpu_tensors,
    gaussians,
    scene,
    background,
    pipe_args,
    projection=None,
):
    import torch
    from strategies.base_engine import pipeline_forward_one_step

    target = normalize_gt_image(
        camera.original_image_backup.cuda(non_blocking=True)
    )
    if int(local_filter.numel()) == 0:
        return _empty_render_like(target, background), target, None

    xyz = gpu_tensors["xyz"].index_select(0, local_filter)
    opacity = gaussians.opacity_activation(gpu_tensors["opacity"].index_select(0, local_filter))
    scaling = rotation = None
    if projection is None:
        scaling = gaussians.scaling_activation(gpu_tensors["scaling"].index_select(0, local_filter))
        rotation = gaussians.rotation_activation(gpu_tensors["rotation"].index_select(0, local_filter))
    shs = torch.cat(
        (
            gpu_tensors["features_dc"].index_select(0, local_filter),
            gpu_tensors["features_rest"].index_select(0, local_filter),
        ),
        dim=1,
    )

    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)
    start_event.record()
    render, _, _ = pipeline_forward_one_step(
        opacity,
        scaling,
        rotation,
        xyz,
        shs,
        camera,
        scene,
        gaussians,
        background,
        pipe_args,
        eval=True, eval_projection=projection,
    )
    end_event.record()
    render = render.clamp(0.0, 1.0)
    return render, target, (start_event, end_event)


def _close_evaluation_resources(gaussians, storage_adapter) -> None:
    first_error = None
    try:
        if gaussians is not None and hasattr(gaussians, "gpu_working_set_manager"):
            gaussians.gpu_working_set_manager.clear()
    except BaseException as error:
        first_error = error
    try:
        if storage_adapter is not None:
            storage_adapter.shutdown(compact_storage=False)
    except BaseException as error:
        if first_error is None:
            first_error = error
    if first_error is not None:
        raise first_error


def evaluate_checkpoint(cli_args: argparse.Namespace) -> Dict[str, object]:
    metric_size = getattr(cli_args, "metric_batch_size", 1)
    if metric_size < 1:
        raise ValueError("metric-batch-size must be positive")
    os.environ["CUDA_VISIBLE_DEVICES"] = str(cli_args.gpu)

    import torch
    import lpips
    import numpy as np

    import utils.general_utils as utils
    from storage.tide_storage_adapter import TideStorageAdapter
    from strategies.base_engine import calculate_filters
    from strategies.tide_engine.gaussian_model import TideGaussianModel
    from utils.loss_utils import ssim

    if not torch.cuda.is_available():
        raise RuntimeError("Pure SSD quality evaluation requires CUDA")
    torch.cuda.set_device(0)
    torch.manual_seed(42)
    np.random.seed(42)

    run_dir = Path(cli_args.run_dir).resolve()
    output_dir = Path(cli_args.output_dir).resolve()
    checkpoint_dir = (run_dir / "checkpoints" / str(int(cli_args.iteration))).resolve()
    try:
        output_dir.relative_to(checkpoint_dir)
    except ValueError:
        pass
    else:
        raise ValueError("output-dir must be outside the checkpoint directory")

    checkpoint_before = checkpoint_tree_fingerprint(checkpoint_dir)
    storage_adapter = None
    gaussians = None
    checkpoint_after = None
    log_file = None
    started = time.perf_counter()
    rows: List[Dict[str, object]] = []
    preview_rows: List[Dict[str, object]] = []
    raw_cache_hits = 0
    source_image_reads = 0
    source_image_fallbacks = 0

    try:
        checkpoint = _load_evaluation_checkpoint(checkpoint_dir)
        manifest = checkpoint["manifest"]
        loaded_training_args = _load_run_args(run_dir)
        training_batch_size = int(getattr(loaded_training_args, "bsz", -1))
        resident_policy = normalize_resident_policy(
            getattr(
                loaded_training_args,
                "paper_resident_selection_policy",
                RESIDENT_POLICY,
            )
        )
        resident_capacity = _resolve_evaluation_resident_capacity(
            checkpoint,
            loaded_training_args,
            cli_args.resident_capacity_blocks,
        )
        uncapped_eval = resident_capacity == -1
        if not uncapped_eval and resident_capacity <= 0:
            raise ValueError(f"resident capacity must be -1 or positive, got {resident_capacity}")
        if uncapped_eval:
            resident_policy = "passthrough_active_set"
        elif resident_policy == "passthrough_active_set":
            # An explicit positive cap opts an uncapped run into bounded TopC.
            resident_policy = RESIDENT_POLICY
        resident_lambda = float(
            getattr(
                loaded_training_args,
                "paper_resident_lambda",
                RESIDENT_LAMBDA,
            )
        )
        resident_recency_decay = float(
            getattr(
                loaded_training_args,
                "paper_resident_recency_decay",
                RESIDENT_RECENCY_DECAY,
            )
        )
        balanced_seed_fraction = float(
            getattr(
                loaded_training_args,
                "paper_balanced_seed_fraction",
                BALANCED_SEED_FRACTION,
            )
        )
        optimizer_provenance = _optimizer_provenance(
            loaded_training_args,
            checkpoint,
        )

        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "previews").mkdir(parents=True, exist_ok=True)
        training_args = _configure_eval_args(
            loaded_training_args,
            output_dir,
            checkpoint_dir,
            manifest,
            int(cli_args.eval_batch_size),
        )
        validate_resident_configuration(
            resident_policy,
            resident_capacity,
            resident_lambda,
            resident_recency_decay,
            balanced_seed_fraction,
        )

        log_path = output_dir / "evaluation.log"
        log_file = open(log_path, "w", encoding="utf-8", buffering=1)
        utils.set_args(training_args)
        utils.set_log_file(log_file)

        gaussians = TideGaussianModel(
            sh_degree=int(training_args.sh_degree),
            only_for_rendering=True,
        )
        (
            test_camera_infos,
            cameras_extent,
            image_height,
            image_width,
        ) = load_test_scene_metadata(training_args)
        gaussians.prepare_pure_ssd_checkpoint_resume(
            manifest,
            cameras_extent,
        )
        scene = SimpleNamespace(
            model_path=str(output_dir),
            cameras_extent=cameras_extent,
        )

        storage_adapter = TideStorageAdapter(
            gaussians=gaussians,
            cameras=test_camera_infos,
            storage_dir=str(output_dir / "ssd_eval_cache"),
            num_clusters=int(getattr(training_args, "num_clusters", 64)),
            max_ram_gb=float(getattr(training_args, "max_ram_gb", 32.0)),
            block_size=int(manifest["block_size"]),
            skip_camera_clustering=False,
            use_6plane=bool(getattr(training_args, "use_6plane", True)),
            execution_mode="paper",
            storage_mode="append",
        )
        block_reader = _checkpoint_block_reader(checkpoint)
        gaussians._block_reader = block_reader

        schedule = [int(camera_id) for camera_id in storage_adapter.get_training_schedule(shuffle=False)]
        if sorted(schedule) != list(range(len(test_camera_infos))):
            raise RuntimeError("Test TSP schedule is not a permutation of the Test split")
        schedule_sha256 = fingerprint_camera_schedule(schedule)
        schedule_message = (
            f"[QUALITY SCHEDULE] sha256={schedule_sha256} "
            f"cache_dir={training_args.pure_ssd_schedule_cache_dir}"
        )
        print(schedule_message)
        log_file.write(schedule_message + "\n")
        if int(cli_args.camera_limit) >= 0:
            schedule = schedule[: int(cli_args.camera_limit)]
        if cli_args.camera_ids:
            requested = [int(value) for value in cli_args.camera_ids]
            camera_count = len(test_camera_infos)
            out_of_range = [
                value for value in requested if not 0 <= value < camera_count
            ]
            if out_of_range:
                raise ValueError(
                    f"--camera-ids out of range [0, {camera_count}): {out_of_range}"
                )
            if len(set(requested)) != len(requested):
                raise ValueError("--camera-ids must not repeat a camera")
            if int(cli_args.camera_limit) >= 0:
                print(
                    "[QUALITY SCHEDULE] --camera-ids overrides the --camera-limit "
                    f"truncation ({len(requested)} cameras requested)"
                )
            schedule = requested
        if not schedule:
            raise ValueError("camera-limit selected zero cameras")

        evaluated_camera_ids = sorted(schedule)
        preview_positions = select_preview_indices(len(evaluated_camera_ids), int(cli_args.preview_count))
        preview_camera_ids = {evaluated_camera_ids[position] for position in preview_positions}
        schedule_positions = {camera_id: position for position, camera_id in enumerate(schedule)}

        eval_batch_size = int(cli_args.eval_batch_size)
        batches = [
            schedule[start : start + eval_batch_size]
            for start in range(0, len(schedule), eval_batch_size)
        ]
        background = None
        if bool(getattr(training_args, "white_background", False)):
            background = torch.ones(3, dtype=torch.float32, device="cuda")
        lpips_model = lpips.LPIPS(net="alex", version="0.1").cuda().eval()

        resident_blocks: List[int] = []
        recency_scores: Dict[int, float] = {}

        def load_camera(item):
            local_uid, camera_id = item
            return load_evaluation_camera(
                training_args, local_uid, test_camera_infos[camera_id],
                image_height, image_width, use_raw_cache=False,
            )

        def lpips_batch(images, targets):
            return lpips_model(images, targets, normalize=True)

        reuse = getattr(cli_args, "reuse_projection", False)
        prefetch = not getattr(cli_args, "disable_prefetch", False)
        items = (item for batch in batches for item in enumerate(batch))
        with torch.inference_mode(), prefetch_one(items, load_camera, enabled=prefetch) as stream:
            for batch_index, camera_ids in enumerate(batches):
                camera_blocks = _collect_camera_blocks(storage_adapter, camera_ids)
                batch_visible_blocks = _union_blocks(camera_blocks)
                if uncapped_eval:
                    resident_blocks = sorted(int(b) for b in batch_visible_blocks)
                elif batch_index == 0:
                    resident_blocks = select_initial_resident_blocks(
                        batch_visible_blocks,
                        camera_blocks,
                        capacity=resident_capacity,
                        resident_lambda=resident_lambda,
                        recency_decay=resident_recency_decay,
                        balanced_seed_fraction=balanced_seed_fraction,
                        policy=resident_policy,
                    )
                if not uncapped_eval and len(resident_blocks) > resident_capacity:
                    raise AssertionError(
                        f"resident working set exceeds cap={resident_capacity}"
                    )

                gpu_tensors, _ = gaussians.gpu_working_set_manager.load_visible_blocks_with_retention(
                    visible_block_ids=resident_blocks,
                    enable_retention=True,
                    block_reader=block_reader,
                )
                cameras = []
                for local_uid, camera_id in enumerate(camera_ids):
                    camera_load = next(stream)
                    if camera_load.source == "raw":
                        raw_cache_hits += 1
                    else:
                        source_image_reads += 1
                        if camera_load.fallback_reason != "raw_disabled":
                            source_image_fallbacks += 1
                            fallback_message = (
                                f"[QUALITY IMAGE] source fallback camera={camera_id} "
                                f"image={test_camera_infos[camera_id].image_name} "
                                f"reason={camera_load.fallback_reason} raw={camera_load.raw_path}"
                            )
                            print(fallback_message)
                            log_file.write(fallback_message + "\n")
                    cameras.append(
                        _prepare_camera(camera_load.camera, local_uid, camera_id)
                    )

                filter_inputs = (
                    cameras, gpu_tensors["xyz"], None,  # visibility does not depend on opacity
                    gaussians.scaling_activation(gpu_tensors["scaling"]),
                    gaussians.rotation_activation(gpu_tensors["rotation"]),
                )
                if reuse:
                    visible = calculate_filters(*filter_inputs, return_projection=True)
                else:
                    filters_local, _, _ = calculate_filters(*filter_inputs)
                    visible = [(ids, None) for ids in filters_local]
                del filter_inputs

                resident_set = set(resident_blocks)
                batch_visible_set = set(batch_visible_blocks)
                batch_coverage = (
                    len(batch_visible_set & resident_set) / len(batch_visible_set)
                    if batch_visible_set
                    else 1.0
                )

                def render_views():
                    for camera_id, camera, (local_filter, projection) in zip(camera_ids, cameras, visible, strict=True):
                        render, target, events = _render_camera(
                            camera=camera, local_filter=local_filter, gpu_tensors=gpu_tensors,
                            gaussians=gaussians, scene=scene, background=background,
                            pipe_args=training_args, projection=projection,
                        )
                        camera.original_image_backup = None
                        yield (camera_id, local_filter.numel(), events), render, target

                scored = score_views(render_views(), metric_size, ssim, lpips_batch)
                for (camera_id, count, events), render, target, mse, ssim_value, lpips_value in scored:
                    # Reading the metrics has already synchronized the render stream.
                    render_ms = events[0].elapsed_time(events[1]) if events else 0.0
                    psnr_value = psnr_from_mse(mse)
                    metrics = [psnr_value, ssim_value, lpips_value, render_ms]
                    if not all(math.isfinite(value) for value in metrics):
                        raise RuntimeError(
                            f"camera {camera_id} produced non-finite metrics: {metrics}"
                        )

                    camera_visible = set(camera_blocks[camera_id])
                    row = {
                        "camera_index": int(camera_id),
                        "image_name": str(test_camera_infos[camera_id].image_name),
                        "schedule_position": int(schedule_positions[camera_id]),
                        "batch_index": int(batch_index),
                        "camera_visible_blocks": len(camera_visible),
                        "camera_resident_blocks": len(camera_visible & resident_set),
                        "batch_visible_blocks": len(batch_visible_blocks),
                        "resident_blocks": len(resident_blocks),
                        "resident_coverage": float(batch_coverage),
                        "rendered_gaussians": int(count),
                        "psnr": psnr_value,
                        "ssim": ssim_value,
                        "lpips_alex": lpips_value,
                        "render_ms": render_ms,
                    }
                    rows.append(row)

                    if camera_id in preview_camera_ids:
                        preview_name = _safe_preview_name(camera_id, row["image_name"])
                        _save_preview(output_dir / "previews" / preview_name, target, render)
                        preview_rows.append(
                            {
                                "camera_index": int(camera_id),
                                "image_name": row["image_name"],
                                "schedule_position": int(schedule_positions[camera_id]),
                                "preview_file": f"previews/{preview_name}",
                            }
                        )

                del visible
                if not uncapped_eval and batch_index + 1 < len(batches):
                    next_camera_ids = batches[batch_index + 1]
                    next_camera_blocks = _collect_camera_blocks(storage_adapter, next_camera_ids)
                    next_visible_blocks = _union_blocks(next_camera_blocks)
                    transition = compute_next_resident_transition(
                        batch_visible_blocks,
                        next_visible_blocks,
                        resident_blocks,
                        next_camera_ids,
                        next_camera_blocks,
                        recency_scores,
                        capacity=resident_capacity,
                        resident_lambda=resident_lambda,
                        recency_decay=resident_recency_decay,
                        balanced_seed_fraction=balanced_seed_fraction,
                        policy=resident_policy,
                    )
                    resident_blocks = sorted(int(block_id) for block_id in transition.next_resident_blocks)
                    recency_scores = dict(transition.updated_recency_scores)

                if batch_index == 0 or (batch_index + 1) % 10 == 0 or batch_index + 1 == len(batches):
                    message = (
                        f"[QUALITY] batch {batch_index + 1}/{len(batches)} "
                        f"cameras={len(rows)}/{len(schedule)} resident={len(resident_blocks)}"
                    )
                    print(message)
                    log_file.write(message + "\n")

        rows.sort(key=lambda row: int(row["camera_index"]))
        preview_rows.sort(key=lambda row: int(row["camera_index"]))
        if len(rows) != len(schedule):
            raise AssertionError(f"expected {len(schedule)} metric rows, got {len(rows)}")
        if len(preview_rows) != len(preview_camera_ids):
            raise AssertionError(
                f"expected {len(preview_camera_ids)} previews, got {len(preview_rows)}"
            )
        if raw_cache_hits + source_image_reads != len(rows):
            raise AssertionError(
                "image source accounting mismatch: "
                f"raw={raw_cache_hits} source_reads={source_image_reads} rows={len(rows)}"
            )
        image_source_message = (
            f"[QUALITY IMAGE] gt_source={QUALITY_GT_SOURCE} raw_cache_hits={raw_cache_hits} "
            f"source_image_reads={source_image_reads} "
            f"source_image_fallbacks={source_image_fallbacks}"
        )
        print(image_source_message)
        log_file.write(image_source_message + "\n")

        write_tsv(output_dir / "per_camera_metrics.tsv", rows, PER_CAMERA_FIELDS)
        write_tsv(
            output_dir / "preview_manifest.tsv",
            preview_rows,
            ("camera_index", "image_name", "schedule_position", "preview_file"),
        )

        active_gaussians = gaussians
        active_storage_adapter = storage_adapter
        gaussians = None
        storage_adapter = None
        _close_evaluation_resources(active_gaussians, active_storage_adapter)

        checkpoint_after = checkpoint_tree_fingerprint(checkpoint_dir)
        read_only_verified = checkpoint_before == checkpoint_after
        if not read_only_verified:
            raise RuntimeError("checkpoint tree changed during read-only evaluation")

        elapsed = time.perf_counter() - started
        summary = {
            "run_dir": str(run_dir),
            "checkpoint_dir": str(checkpoint_dir),
            "iteration": int(cli_args.iteration),
            "camera_count": len(rows),
            "test_split_camera_count": len(test_camera_infos),
            "camera_limit": int(cli_args.camera_limit),
            "preview_count": len(preview_rows),
            "gt_source": QUALITY_GT_SOURCE,
            "raw_cache_hits": int(raw_cache_hits),
            "source_image_reads": int(source_image_reads),
            "source_image_fallbacks": int(source_image_fallbacks),
            "batch_size": int(cli_args.eval_batch_size),
            "eval_batch_size": int(cli_args.eval_batch_size),
            "metric_batch_size": metric_size,
            "reuse_projection": reuse,
            "prefetch": prefetch,
            "training_batch_size": training_batch_size,
            "schedule_sha256": schedule_sha256,
            "schedule_cache_dir": str(training_args.pure_ssd_schedule_cache_dir),
            "resident": {
                "selection_policy": resident_policy,
                "capacity_blocks": resident_capacity,
                "lambda": resident_lambda,
                "recency_decay": resident_recency_decay,
                "balanced_seed_fraction": balanced_seed_fraction,
                "resident_blocks": summarize_values(row["resident_blocks"] for row in rows),
                "coverage": summarize_values(row["resident_coverage"] for row in rows),
            },
            "metrics": summarize_metric_rows(rows),
            "rendered_gaussians": summarize_values(row["rendered_gaussians"] for row in rows),
            "elapsed_seconds": float(elapsed),
            "checkpoint_type": manifest.get("checkpoint_type"),
            "checkpoint_layout": checkpoint["kind"],
            "checkpoint_world_size": int(checkpoint["world_size"]),
            "distributed_checkpoint": (
                {
                    "checkpoint_version": int(
                        checkpoint["root_manifest"].get("checkpoint_version", 1)
                    ),
                    "owner_policy": checkpoint["root_manifest"].get("owner_policy", ""),
                    "block_owner": str(manifest["_tide_block_owner_file"]),
                    "rank_count": len(checkpoint["rank_manifests"]),
                }
                if checkpoint["kind"] == "distributed"
                else None
            ),
            "storage_indices": [
                item.get("storage_index", "")
                for item in checkpoint["rank_manifests"]
            ],
            "optimizer_provenance": optimizer_provenance,
            "checkpoint_tree_fingerprint": checkpoint_after,
            "read_only_verified": True,
            "optimizer_created": False,
            "writeback_executed": False,
        }
        with open(output_dir / "quality_summary.json", "w", encoding="utf-8") as handle:
            json.dump(summary, handle, indent=2, sort_keys=True)
        print(
            f"[QUALITY] complete: cameras={len(rows)} previews={len(preview_rows)} "
            f"elapsed={elapsed:.1f}s output={output_dir}"
        )
        return summary
    finally:
        try:
            _close_evaluation_resources(gaussians, storage_adapter)
        finally:
            try:
                utils.set_log_file(None)
                if log_file is not None:
                    log_file.close()
            finally:
                if checkpoint_after is None:
                    checkpoint_after = checkpoint_tree_fingerprint(checkpoint_dir)
                    if checkpoint_before != checkpoint_after:
                        raise RuntimeError(
                            "checkpoint tree changed during failed read-only evaluation"
                        )


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate a Pure SSD checkpoint without mutation.")
    parser.add_argument("--run-dir", required=True, help="Training run directory containing args.json.")
    parser.add_argument("--metric-batch-size", type=int, default=1, help="views per metric call within each render batch")
    parser.add_argument("--reuse-projection", action="store_true", help="reuse packed visibility projections for rendering")
    parser.add_argument("--disable-prefetch", action="store_true", help="disable one-view source image lookahead")
    parser.add_argument("--iteration", type=int, default=500000, help="Checkpoint iteration.")
    parser.add_argument("--output-dir", required=True, help="Directory for metrics and previews.")
    parser.add_argument("--gpu", type=int, default=0, help="Physical GPU id exposed to the evaluator.")
    parser.add_argument(
        "--eval-batch-size",
        type=int,
        default=EVAL_BATCH_SIZE,
        help="Evaluation-only camera batch size; independent of the training batch size.",
    )
    parser.add_argument(
        "--resident-capacity-blocks",
        "--resident_capacity_blocks",
        type=int,
        default=None,
        help="Optional evaluation resident cap; defaults to checkpoint/training configuration.",
    )
    parser.add_argument(
        "--camera-limit",
        type=int,
        default=-1,
        help="Debug limit in deterministic TSP order; -1 evaluates all Test cameras.",
    )
    parser.add_argument(
        "--camera-ids",
        type=int,
        nargs="+",
        default=None,
        help=(
            "Evaluate exactly these Test camera indices, in the given order, instead of "
            "the TSP schedule; overrides --camera-limit. Pair it with a --preview-count "
            "equal to the number of ids to preview every one of them."
        ),
    )
    parser.add_argument("--preview-count", type=int, default=64, help="Uniform preview count.")
    return parser


def main() -> None:
    evaluate_checkpoint(build_argparser().parse_args())


if __name__ == "__main__":
    main()
