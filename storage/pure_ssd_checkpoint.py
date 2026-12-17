"""Block-wise checkpoints for the pure SSD paper path.

The default checkpoint format is incremental: it stores the log-structured SSD
index plus the patch files currently referenced by that index, and keeps the
immutable base file as a path reference.  A full snapshot writer is retained as
an explicit debug/fallback path.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import time
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch
from utils.tide_trace import tide_range


PARAM_DIM = 59
CHECKPOINT_MANIFEST = "pure_ssd_checkpoint.json"


def _log(message: str, log_file=None) -> None:
    print(message)
    if log_file is not None:
        log_file.write(message + "\n")
        log_file.flush()


def _jsonable(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    return value


def _atomic_json_dump(payload: Dict[str, Any], path: Path) -> None:
    temp = path.with_name(f".{path.name}.tmp")
    with open(temp, "w", encoding="utf-8") as handle:
        json.dump(_jsonable(payload), handle, indent=2, sort_keys=True)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temp, path)


def _atomic_torch_save(payload: Dict[str, Any], path: Path) -> None:
    temp = path.with_name(f".{path.name}.tmp")
    torch.save(payload, temp)
    descriptor = os.open(temp, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
    os.replace(temp, path)


def _resolve_path(path_value: str, checkpoint_dir: Path) -> str:
    path = Path(path_value)
    if path.is_absolute():
        return str(path)
    return str((checkpoint_dir / path).resolve())


def is_pure_ssd_checkpoint(path: str | Path) -> bool:
    """Return True when ``path`` is a pure SSD checkpoint directory."""
    if not path:
        return False
    return (Path(path) / CHECKPOINT_MANIFEST).is_file()


def load_pure_ssd_checkpoint_manifest(path: str | Path) -> Dict[str, Any]:
    """Load and normalize a pure SSD checkpoint manifest."""
    checkpoint_dir = Path(path)
    manifest_path = checkpoint_dir / CHECKPOINT_MANIFEST
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Pure SSD checkpoint manifest not found: {manifest_path}")

    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    from strategies.tide_engine.checkpoint_validation import _validate_state_codebook_id
    from strategies.tide_engine.checkpoint_validation import validate_checkpoint_optimizer_algorithm
    validate_checkpoint_optimizer_algorithm(manifest)
    _validate_state_codebook_id(manifest)
    manifest["checkpoint_dir"] = str(checkpoint_dir.resolve())
    checkpoint_type = str(manifest.get("checkpoint_type", "pure_ssd_snapshot"))
    manifest["checkpoint_type"] = checkpoint_type

    if checkpoint_type == "pure_ssd_incremental":
        delta_dir = manifest.get("delta_dir", "ssd_delta")
        manifest["delta_dir"] = _resolve_path(delta_dir, checkpoint_dir)
        manifest["storage_index"] = _resolve_path(
            manifest.get("storage_index", "ssd_delta/storage_index.json"),
            checkpoint_dir,
        )
        manifest["base_file"] = _resolve_path(manifest["base_file"], checkpoint_dir)
        manifest["block_bounds"] = _resolve_path(
            manifest.get("block_bounds", "ssd_delta/block_bounds.npy"),
            checkpoint_dir,
        )
    else:
        snapshot_dir = manifest.get("snapshot_dir", "ssd_snapshot")
        manifest["snapshot_dir"] = _resolve_path(snapshot_dir, checkpoint_dir)
        manifest["base_file"] = _resolve_path(
            manifest.get("base_file", "ssd_snapshot/base_file.bin"),
            checkpoint_dir,
        )
        manifest["block_bounds"] = _resolve_path(
            manifest.get("block_bounds", "ssd_snapshot/block_bounds.npy"),
            checkpoint_dir,
        )
    manifest["training_state"] = _resolve_path(
        manifest.get("training_state", "training_state.pth"),
        checkpoint_dir,
    )
    if manifest.get("optimizer_state_manifest"):
        manifest["optimizer_state_manifest"] = _resolve_path(
            manifest["optimizer_state_manifest"],
            checkpoint_dir,
        )
    if manifest.get("optimizer_state_mode") == "resident_blocks":
        state_path = Path(str(manifest.get("optimizer_state_manifest", ""))).resolve()
        if not state_path.is_relative_to(checkpoint_dir.resolve()):
            raise ValueError("Resident optimizer snapshot escapes the checkpoint directory")
        expected_hash = manifest.get("optimizer_state_manifest_sha256", "")
        if not state_path.is_file() or hashlib.sha256(state_path.read_bytes()).hexdigest() != expected_hash:
            raise ValueError("Resident optimizer snapshot manifest SHA-256 mismatch")

    for key in ("total_points", "num_blocks", "block_size", "param_dim", "next_iteration"):
        if key not in manifest:
            raise KeyError(f"Pure SSD checkpoint manifest missing required key: {key}")
    if manifest.get("optimizer_state_mode") == "resident_blocks":
        snapshot = json.loads(state_path.read_text(encoding="utf-8"))
        num_blocks = int(manifest["num_blocks"])
        if any(type(block) is not int or not 0 <= block < num_blocks
               for block in snapshot.get("resident_block_ids", [])):
            raise ValueError("Resident optimizer snapshot has an out-of-range block")
        for block, metadata in snapshot.get("blocks", {}).items():
            expected_rows = _rows_for_block(int(block), int(manifest["total_points"]), int(manifest["block_size"]))
            if expected_rows <= 0 or int(metadata.get("row_count", -1)) != expected_rows:
                raise ValueError("Resident optimizer snapshot row_count differs from Gaussian topology")

    return manifest


def _rows_for_block(block_id: int, total_points: int, block_size: int) -> int:
    start = int(block_id) * int(block_size)
    return max(0, min(int(block_size), int(total_points) - start))


def _wait_for_pending_writeback(cache, log_file=None) -> None:
    """Drain pending RAM/SSD writeback queues before snapshotting storage."""
    if cache is None:
        return

    if torch.cuda.is_available():
        torch.cuda.synchronize()

    flush_queue = getattr(cache, "flush_queue", None)
    if flush_queue is not None:
        with tide_range("tide.wait.ssd_writeback"):
            flush_queue.join()

    if hasattr(cache, "flush_all_dirty"):
        cache.flush_all_dirty()

    if flush_queue is not None:
        with tide_range("tide.wait.ssd_writeback"):
            flush_queue.join()

    # ``flush_all_dirty`` is synchronous, but background eviction may briefly
    # leave entries in flushing_buffer.  Wait a short bounded interval so the
    # snapshot reads the post-flush storage index.
    deadline = time.time() + 30.0
    while time.time() < deadline:
        flushing = 0
        flushing_lock = getattr(cache, "flushing_lock", None)
        flushing_buffer = getattr(cache, "flushing_buffer", None)
        if flushing_buffer is None:
            break
        if flushing_lock is not None:
            with flushing_lock:
                flushing = len(flushing_buffer)
        else:
            flushing = len(flushing_buffer)
        if flushing == 0:
            break
        time.sleep(0.05)
    else:
        _log("[PURE SSD CHECKPOINT] WARNING: timed out waiting for flushing_buffer", log_file)


def _flush_gpu_resident_dirty(storage_adapter) -> None:
    flush_resident = getattr(storage_adapter, "flush_resident_dirty", None)
    if callable(flush_resident):
        flush_resident()


def _export_optimizer_state(gaussians, checkpoint_dir: Path, log_file=None):
    optimizer = getattr(gaussians, "_paper_gpu_resident_optimizer", None)
    if getattr(optimizer, "_state_extent_enabled", False):
        _log(
            "[PURE SSD CHECKPOINT] Optimizer state is stored as paired patch "
            "extents; skipping the legacy state export",
            log_file,
        )
        quantization = str(getattr(optimizer, "_state_quantization", "off"))
        if quantization not in {"off", "int8"}:
            raise ValueError("New state checkpoints support only off or fixed int8")
        quantized = quantization != "off"
        fixed_id = ""
        if quantized:
            from storage.state_fixed_codebook import FIXED_CODEBOOK_ID
            profile = getattr(optimizer, "_state_fixed_profile", None)
            if profile is None or profile.codebook_id != FIXED_CODEBOOK_ID:
                raise ValueError("fixed state checkpoint requires the immutable fixed codebook identity")
            from storage.state_fixed_quantization import SUPPORTED_QTILE_SIZES
            if int(getattr(optimizer, "_state_quant_tile_size", 512)) not in SUPPORTED_QTILE_SIZES:
                raise ValueError("Fixed INT8 checkpoint requires tile size 512 or 2048")
            fixed_id = FIXED_CODEBOOK_ID
        return {
            "optimizer_state_mode": "resident_ssd_cache",
            "optimizer_state_saved": True,
            "adam_moments_saved": True,
            "optimizer_state_format_version": 4 if quantized else 3,
            "state_storage": "in_patch",
            "state_quantization": quantization,
            "state_codec": "fixed_int8_v1" if quantized else "fp32_v1",
            "state_codebook_id": fixed_id,
            "state_quant_tile_size": int(
                getattr(optimizer, "_state_quant_tile_size", 512)
            ),
        }
    export = getattr(optimizer, "export_persistent_state", None)
    if not callable(export):
        return None
    if getattr(gaussians, "_tide_global_optimizer_step", None) is not None:
        optimizer._global_optimizer_step = int(gaussians._tide_global_optimizer_step)
    manifest = export(str(checkpoint_dir))
    if manifest is not None:
        _log(
            f"[PURE SSD CHECKPOINT] Optimizer state complete: "
            f"blocks={manifest.get('state_block_count', 0)} "
            f"manifest={manifest.get('manifest', '')}",
            log_file,
        )
    return manifest


def _optimizer_state_checkpoint_fields(
    optimizer_state_manifest: Optional[Dict[str, Any]],
    checkpoint_dir: Path,
) -> Dict[str, Any]:
    if not optimizer_state_manifest:
        return {
            "optimizer_state_mode": "cold_start",
            "optimizer_state_saved": False,
            "adam_moments_saved": False,
        }
    fields = {
        "optimizer_state_mode": str(
            optimizer_state_manifest.get("optimizer_state_mode", "resident_ssd_cache")
        ),
        "optimizer_state_saved": bool(
            optimizer_state_manifest.get("optimizer_state_saved", True)
        ),
        "adam_moments_saved": bool(
            optimizer_state_manifest.get("adam_moments_saved", True)
        ),
        "optimizer_state_format_version": int(
            optimizer_state_manifest.get("optimizer_state_format_version", 2)
        ),
    }
    for key in (
        "state_storage",
        "state_quantization",
        "state_codec",
        "state_codebook_id",
        "snapshot_scope",
        "optimizer_state_manifest_sha256",
    ):
        if key in optimizer_state_manifest and optimizer_state_manifest.get(key) is not None:
            fields[key] = str(optimizer_state_manifest[key])
    for key in ("optimizer_state_bytes", "optimizer_state_raw_bytes"):
        if key in optimizer_state_manifest:
            fields[key] = int(optimizer_state_manifest[key])
    if optimizer_state_manifest.get("state_quant_tile_size") is not None:
        fields["state_quant_tile_size"] = int(
            optimizer_state_manifest["state_quant_tile_size"]
        )
    manifest_path = optimizer_state_manifest.get(
        "optimizer_state_manifest",
        optimizer_state_manifest.get("manifest"),
    )
    if manifest_path:
        path = Path(str(manifest_path))
        try:
            path = path.resolve().relative_to(checkpoint_dir.resolve())
        except ValueError:
            pass
        fields["optimizer_state_manifest"] = str(path)
    return fields


def _manifest_base(storage_adapter, gaussians) -> Dict[str, Any]:
    manifest = dict(getattr(storage_adapter, "streaming_init_manifest", None) or {})
    manifest.setdefault("source_ply", getattr(gaussians, "_streaming_init_ply_path", ""))
    manifest.setdefault("scale_mode", "debug_fast_init_scales")
    return manifest


def _optimizer_manifest_args(args) -> Dict[str, Any]:
    names = (
        "paper_optimizer_backend",
        "paper_optimizer_state_mode",
        "paper_optimizer_state_quantization",
        "paper_optimizer_state_quant_tile_size",
        "paper_optimizer_algorithm",
        "paper_resident_capacity_blocks",
        "paper_resident_selection_policy",
        "paper_resident_lambda",
        "paper_resident_recency_decay",
        "paper_balanced_seed_fraction",
        "lambda_dssim",
        "ssd_schedule_ordering",
        "bsz",
        "iterations",
    )
    return {name: getattr(args, name, None) for name in names}


def write_pure_ssd_snapshot_checkpoint(
    *,
    storage_adapter,
    gaussians,
    checkpoint_dir: str | Path,
    iteration: int,
    next_iteration: int,
    args,
    chunk_blocks: int = 256,
    optimizer_state_manifest: Optional[Dict[str, Any]] = None,
    log_file=None,
) -> Dict[str, Any]:
    """Write a block-wise pure SSD snapshot checkpoint.

    Reads the latest block state through ``LogStorageManager.read_blocks`` and
    writes a fresh contiguous ``base_file.bin``.  At most ``chunk_blocks`` are
    resident in CPU memory at once.
    """
    if storage_adapter is None or getattr(storage_adapter, "storage", None) is None:
        raise RuntimeError("Pure SSD checkpoint requires an initialized storage_adapter")
    if getattr(gaussians, "_unified_params", None) is not None:
        raise RuntimeError("Pure SSD checkpoint refuses to serialize a full _unified_params table")
    snapshot_optimizer = getattr(gaussians, "_paper_gpu_resident_optimizer", None)
    if (
        getattr(snapshot_optimizer, "_state_extent_enabled", False)
        and str(getattr(snapshot_optimizer, "_state_quantization", "off")) != "off"
    ):
        raise RuntimeError(
            "Pure SSD snapshot checkpoints cannot represent quantized paired "
            "optimizer-state extents; use the incremental checkpoint mode"
        )

    chunk_blocks = int(chunk_blocks)
    if chunk_blocks <= 0:
        raise ValueError("pure_ssd_checkpoint_chunk_blocks must be positive")

    storage = storage_adapter.storage
    total_points = int(getattr(storage_adapter, "num_points"))
    block_size = int(getattr(storage_adapter, "block_size"))
    num_blocks = int(getattr(storage_adapter, "num_blocks"))
    param_dim = int(getattr(storage, "point_dim", PARAM_DIM))
    if param_dim != PARAM_DIM:
        raise ValueError(f"Pure SSD checkpoint expected param_dim={PARAM_DIM}, got {param_dim}")

    checkpoint_dir = Path(checkpoint_dir)
    snapshot_dir = checkpoint_dir / "ssd_snapshot"
    snapshot_dir.mkdir(parents=True, exist_ok=True)
    base_file = snapshot_dir / "base_file.bin"
    block_bounds_file = snapshot_dir / "block_bounds.npy"
    training_state_file = checkpoint_dir / "training_state.pth"
    manifest_file = checkpoint_dir / CHECKPOINT_MANIFEST

    _log(
        f"[PURE SSD CHECKPOINT] Flushing dirty blocks before snapshot iter={iteration}",
        log_file,
    )
    _flush_gpu_resident_dirty(storage_adapter)
    _wait_for_pending_writeback(getattr(storage_adapter, "cache", None), log_file=log_file)
    if optimizer_state_manifest is None:
        optimizer_state_manifest = _export_optimizer_state(
            gaussians, checkpoint_dir, log_file=log_file
        )

    _log(
        f"[PURE SSD CHECKPOINT] Writing SSD snapshot: blocks={num_blocks:,} "
        f"chunk_blocks={chunk_blocks} target={base_file}",
        log_file,
    )
    with open(base_file, "wb") as f:
        for block_start in range(0, num_blocks, chunk_blocks):
            block_end = min(block_start + chunk_blocks, num_blocks)
            block_ids = list(range(block_start, block_end))
            blocks = storage.read_blocks(block_ids)
            for block_id in block_ids:
                expected_rows = _rows_for_block(block_id, total_points, block_size)
                tensor = blocks.get(block_id)
                if tensor is None:
                    raise RuntimeError(f"Missing block {block_id} while snapshotting checkpoint")
                if tensor.is_cuda:
                    tensor = tensor.detach().cpu()
                else:
                    tensor = tensor.detach()
                if tensor.dim() != 2 or tensor.shape[1] != param_dim:
                    raise RuntimeError(
                        f"Invalid block {block_id} shape {tuple(tensor.shape)}; "
                        f"expected (*, {param_dim})"
                    )
                if tensor.shape[0] < expected_rows:
                    raise RuntimeError(
                        f"Block {block_id} has {tensor.shape[0]} rows, expected {expected_rows}"
                    )
                if tensor.shape[0] > expected_rows:
                    tensor = tensor[:expected_rows]
                array = np.ascontiguousarray(tensor.numpy(), dtype=np.float32)
                f.write(array.tobytes())

    expected_size = total_points * param_dim * np.dtype(np.float32).itemsize
    actual_size = base_file.stat().st_size
    if actual_size != expected_size:
        raise RuntimeError(
            f"Pure SSD snapshot size mismatch: got {actual_size}, expected {expected_size}"
        )

    block_bounds = getattr(storage_adapter, "block_bounds", None)
    if block_bounds is None:
        block_bounds = np.zeros((num_blocks, 6), dtype=np.float32)
    block_bounds = np.asarray(block_bounds, dtype=np.float32)
    np.save(block_bounds_file, block_bounds)

    base_manifest = _manifest_base(storage_adapter, gaussians)
    scene_min = getattr(storage_adapter, "scene_min", base_manifest.get("scene_min", [0.0, 0.0, 0.0]))
    scene_max = getattr(storage_adapter, "scene_max", base_manifest.get("scene_max", [0.0, 0.0, 0.0]))
    optimizer_state_fields = _optimizer_state_checkpoint_fields(
        optimizer_state_manifest,
        checkpoint_dir,
    )
    manifest = {
        **base_manifest,
        "checkpoint_version": 1,
        "checkpoint_type": "pure_ssd_snapshot",
        "iteration": int(iteration),
        "checkpoint_iter": int(iteration),
        "next_iteration": int(next_iteration),
        "active_sh_degree": int(getattr(gaussians, "active_sh_degree", 0)),
        **optimizer_state_fields,
        "total_points": total_points,
        "num_blocks": num_blocks,
        "block_size": block_size,
        "param_dim": param_dim,
        "base_file": str(base_file.resolve()),
        "block_bounds": str(block_bounds_file.resolve()),
        "snapshot_dir": str(snapshot_dir.resolve()),
        "training_state": str(training_state_file.resolve()),
        "scene_min": np.asarray(scene_min, dtype=np.float32).tolist(),
        "scene_max": np.asarray(scene_max, dtype=np.float32).tolist(),
        "args": {
            **_optimizer_manifest_args(args),
            "ssd_execution_mode": getattr(args, "ssd_execution_mode", None),
            "paper_block_reader_backend": getattr(args, "paper_block_reader_backend", None),
        },
    }

    _atomic_torch_save(
        {
            "next_iteration": int(next_iteration),
            "active_sh_degree": int(getattr(gaussians, "active_sh_degree", 0)),
            **optimizer_state_fields,
            "optimizer_algorithm": getattr(args, "paper_optimizer_algorithm", "adam"),
        },
        training_state_file,
    )
    _atomic_json_dump(manifest, manifest_file)

    _log(
        f"[PURE SSD CHECKPOINT] Snapshot complete: {actual_size / (1024 ** 3):.2f}GB "
        f"manifest={manifest_file}",
        log_file,
    )
    return manifest


def write_pure_ssd_incremental_checkpoint(
    *,
    storage_adapter,
    gaussians,
    checkpoint_dir: str | Path,
    iteration: int,
    next_iteration: int,
    args,
    optimizer_state_manifest: Optional[Dict[str, Any]] = None,
    log_file=None,
) -> Dict[str, Any]:
    """Write an incremental pure SSD checkpoint.

    This persists the current log-structured storage index and the patch files
    referenced by it. The immutable base segment is referenced by path instead
    of copied, so 1B checkpoints scale with dirty patch volume rather than the
    full 245GB base.
    """
    if storage_adapter is None or getattr(storage_adapter, "storage", None) is None:
        raise RuntimeError("Pure SSD checkpoint requires an initialized storage_adapter")
    if getattr(gaussians, "_unified_params", None) is not None:
        raise RuntimeError("Pure SSD checkpoint refuses to serialize a full _unified_params table")

    storage = storage_adapter.storage
    total_points = int(getattr(storage_adapter, "num_points"))
    block_size = int(getattr(storage_adapter, "block_size"))
    num_blocks = int(getattr(storage_adapter, "num_blocks"))
    param_dim = int(getattr(storage, "point_dim", PARAM_DIM))
    if param_dim != PARAM_DIM:
        raise ValueError(f"Pure SSD checkpoint expected param_dim={PARAM_DIM}, got {param_dim}")

    checkpoint_dir = Path(checkpoint_dir)
    delta_dir = checkpoint_dir / "ssd_delta"
    patches_dir = delta_dir / "patches"
    delta_dir.mkdir(parents=True, exist_ok=True)
    patches_dir.mkdir(parents=True, exist_ok=True)
    storage_index_file = delta_dir / "storage_index.json"
    block_bounds_file = delta_dir / "block_bounds.npy"
    training_state_file = checkpoint_dir / "training_state.pth"
    manifest_file = checkpoint_dir / CHECKPOINT_MANIFEST

    _log(
        f"[PURE SSD CHECKPOINT] Flushing dirty blocks before incremental iter={iteration}",
        log_file,
    )
    _flush_gpu_resident_dirty(storage_adapter)
    _wait_for_pending_writeback(getattr(storage_adapter, "cache", None), log_file=log_file)
    if optimizer_state_manifest is None:
        optimizer_state_manifest = _export_optimizer_state(
            gaussians, checkpoint_dir, log_file=log_file
        )
    checkpoint_compaction_rounds = 0
    compacted_before_checkpoint = False

    patch_file_mode = str(
        getattr(args, "pure_ssd_checkpoint_patch_mode", "hardlink")
    ).lower()

    index_manifest = storage.export_index_manifest(
        manifest_path=storage_index_file,
        patches_dir=patches_dir,
        patch_file_mode=patch_file_mode,
    )

    patch_file_mode = index_manifest["patch_file_mode"]
    base_file = Path(index_manifest["files"]["0"]["path"])
    expected_size = total_points * param_dim * np.dtype(np.float32).itemsize
    actual_size = base_file.stat().st_size
    if actual_size != expected_size:
        raise RuntimeError(
            f"Pure SSD incremental base size mismatch: got {actual_size}, expected {expected_size}"
        )

    block_bounds = getattr(storage_adapter, "block_bounds", None)
    if block_bounds is None:
        block_bounds = np.zeros((num_blocks, 6), dtype=np.float32)
    block_bounds = np.asarray(block_bounds, dtype=np.float32)
    np.save(block_bounds_file, block_bounds)

    patch_files = int(index_manifest.get("patch_files", 0))
    patch_bytes = int(index_manifest.get("patch_bytes", 0))
    copied_patch_files = int(index_manifest.get("copied_patch_files", 0))
    copied_patch_bytes = int(index_manifest.get("copied_patch_bytes", 0))
    linked_patch_files = int(index_manifest.get("linked_patch_files", 0))
    linked_patch_bytes = int(index_manifest.get("linked_patch_bytes", 0))
    base_manifest = _manifest_base(storage_adapter, gaussians)
    scene_min = getattr(storage_adapter, "scene_min", base_manifest.get("scene_min", [0.0, 0.0, 0.0]))
    scene_max = getattr(storage_adapter, "scene_max", base_manifest.get("scene_max", [0.0, 0.0, 0.0]))
    optimizer_state_fields = _optimizer_state_checkpoint_fields(
        optimizer_state_manifest,
        checkpoint_dir,
    )
    manifest = {
        **base_manifest,
        "checkpoint_version": 1,
        "checkpoint_type": "pure_ssd_incremental",
        "iteration": int(iteration),
        "checkpoint_iter": int(iteration),
        "next_iteration": int(next_iteration),
        "active_sh_degree": int(getattr(gaussians, "active_sh_degree", 0)),
        **optimizer_state_fields,
        "total_points": total_points,
        "num_blocks": num_blocks,
        "block_size": block_size,
        "param_dim": param_dim,
        "base_file": str(base_file.resolve()),
        "block_bounds": str(block_bounds_file.resolve()),
        "delta_dir": str(delta_dir.resolve()),
        "storage_index": str(storage_index_file.resolve()),
        "patches_dir": str(patches_dir.resolve()),
        "patch_file_mode": patch_file_mode,
        "patch_files": patch_files,
        "patch_bytes": patch_bytes,
        "patch_files_copied": copied_patch_files,
        "patch_bytes_copied": copied_patch_bytes,
        "patch_files_linked": linked_patch_files,
        "patch_bytes_linked": linked_patch_bytes,
        "state_bytes": int(index_manifest.get("state_bytes", 0)),
        "state_raw_bytes": int(index_manifest.get("state_raw_bytes", 0)),
        "compacted_before_checkpoint": bool(compacted_before_checkpoint),
        "checkpoint_compaction_rounds": int(checkpoint_compaction_rounds),
        "training_state": str(training_state_file.resolve()),
        "scene_min": np.asarray(scene_min, dtype=np.float32).tolist(),
        "scene_max": np.asarray(scene_max, dtype=np.float32).tolist(),
        "args": {
            **_optimizer_manifest_args(args),
            "ssd_execution_mode": getattr(args, "ssd_execution_mode", None),
            "paper_block_reader_backend": getattr(args, "paper_block_reader_backend", None),
            "pure_ssd_checkpoint_mode": getattr(args, "pure_ssd_checkpoint_mode", None),
            "pure_ssd_checkpoint_patch_mode": patch_file_mode,
            "pure_ssd_checkpoint_keep_last": getattr(args, "pure_ssd_checkpoint_keep_last", None),
            "tide_storage_mode": getattr(args, "tide_storage_mode", "inplace"),
            "tide_storage_max_patch_files": getattr(args, "tide_storage_max_patch_files", None),
            "tide_storage_max_patch_gb": getattr(args, "tide_storage_max_patch_gb", None),
            "tide_storage_compaction_batch_files": getattr(
                args,
                "tide_storage_compaction_batch_files",
                None,
            ),
            "tide_storage_idle_compaction_seconds": getattr(
                args,
                "tide_storage_idle_compaction_seconds",
                None,
            ),
            "tide_storage_compaction_interval_iterations": getattr(
                args,
                "tide_storage_compaction_interval_iterations",
                None,
            ),
            "tide_storage_compaction_target_patch_files": getattr(
                args,
                "tide_storage_compaction_target_patch_files",
                None,
            ),
            "tide_storage_compaction_rank_concurrency": getattr(
                args,
                "tide_storage_compaction_rank_concurrency",
                None,
            ),
        },
    }

    _atomic_torch_save(
        {
            "next_iteration": int(next_iteration),
            "active_sh_degree": int(getattr(gaussians, "active_sh_degree", 0)),
            **optimizer_state_fields,
            "optimizer_algorithm": getattr(args, "paper_optimizer_algorithm", "adam"),
            "storage_index": str(storage_index_file.resolve()),
        },
        training_state_file,
    )
    _atomic_json_dump(manifest, manifest_file)

    _log(
        f"[PURE SSD CHECKPOINT] Incremental complete: patches={patch_files} "
        f"size={patch_bytes / (1024 ** 3):.2f}GB "
        f"linked={linked_patch_files} copied={copied_patch_files} "
        f"physical_copy={copied_patch_bytes / (1024 ** 3):.2f}GB "
        f"manifest={manifest_file}",
        log_file,
    )
    return manifest


def prune_checkpoint_history(model_path: str | Path, keep_last: int, log_file=None) -> list[Path]:
    """Delete older numeric checkpoint directories after a new checkpoint succeeds."""
    keep_last = int(keep_last)
    if keep_last == -1:
        return []
    if keep_last <= 0:
        raise ValueError("keep_last must be -1 or a positive integer")

    checkpoint_root = Path(model_path) / "checkpoints"
    checkpoints = sorted(
        (path for path in checkpoint_root.iterdir() if path.is_dir() and path.name.isdigit()),
        key=lambda path: int(path.name),
    ) if checkpoint_root.is_dir() else []
    removed = checkpoints[:-keep_last]
    for path in removed:
        shutil.rmtree(path)
        _log(f"[PURE SSD CHECKPOINT] Pruned checkpoint {path}", log_file)
    return removed
