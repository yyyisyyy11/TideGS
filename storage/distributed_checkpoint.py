"""Root manifest for rank-sharded TideGS incremental checkpoints."""

from __future__ import annotations

import hashlib
import json
import math
import os
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any, Dict, Mapping

import numpy as np

from storage.pure_ssd_checkpoint import (
    CHECKPOINT_MANIFEST,
    _atomic_json_dump,
    load_pure_ssd_checkpoint_manifest,
    write_pure_ssd_incremental_checkpoint,
)
from strategies.tide_engine.checkpoint_validation import (
    build_optimizer_provenance,
    _validate_state_codebook_id,
    validate_distributed_checkpoint_resume,
)


DISTRIBUTED_CHECKPOINT_MANIFEST = "pure_ssd_distributed_checkpoint.json"
DISTRIBUTED_CHECKPOINT_VERSION = 3


def is_distributed_checkpoint(path: str | Path) -> bool:
    return bool(path) and (Path(path) / DISTRIBUTED_CHECKPOINT_MANIFEST).is_file()


def _resolve_checkpoint_member(
    checkpoint_dir: Path,
    path_value: str | Path,
    *,
    label: str = "member",
    require_relative: bool = False,
) -> Path:
    path = Path(path_value)
    if require_relative and path.is_absolute():
        raise RuntimeError(
            f"Distributed checkpoint v3 {label} must be a relative path: {path}"
        )
    if not path.is_absolute():
        path = checkpoint_dir / path
    resolved = path.resolve()
    if require_relative:
        try:
            resolved.relative_to(checkpoint_dir.resolve())
        except ValueError as error:
            raise RuntimeError(
                f"Distributed checkpoint v3 {label} escapes the checkpoint tree: "
                f"{path_value}"
            ) from error
    return resolved


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _verify_sha256(path: Path, expected: Any, *, label: str) -> None:
    if not path.is_file():
        raise RuntimeError(f"Distributed checkpoint {label} not found: {path}")
    actual = _sha256_file(path)
    if actual != str(expected).lower():
        raise RuntimeError(
            f"Distributed checkpoint {label} SHA-256 mismatch: "
            f"expected={expected} actual={actual} path={path}"
        )


def _normalize_planner_state(value: Any) -> Dict[str, Any]:
    if is_dataclass(value):
        value = asdict(value)
    if not isinstance(value, Mapping):
        raise ValueError("Distributed checkpoint v3 requires a planner_state mapping")
    required = {"resident", "active", "recency"}
    missing = sorted(required.difference(value))
    if missing:
        raise ValueError(
            "Distributed checkpoint planner_state is missing: " + ", ".join(missing)
        )

    resident = [int(block_id) for block_id in value["resident"]]
    active = [int(block_id) for block_id in value["active"]]
    if any(block_id < 0 for block_id in resident + active):
        raise ValueError("Distributed checkpoint planner block IDs must be non-negative")
    if len(resident) != len(set(resident)):
        raise ValueError("Distributed checkpoint planner resident blocks must be unique")
    if len(active) != len(set(active)):
        raise ValueError("Distributed checkpoint planner active blocks must be unique")
    recency = {}
    for raw_block_id, raw_score in dict(value["recency"]).items():
        block_id = int(raw_block_id)
        if block_id < 0 or str(block_id) in recency:
            raise ValueError(
                "Distributed checkpoint planner recency block IDs must be unique "
                "non-negative integers"
            )
        score = float(raw_score)
        if not math.isfinite(score):
            raise ValueError(
                f"Distributed checkpoint planner recency is non-finite for block {block_id}"
            )
        recency[str(block_id)] = score
    return {
        "resident": resident,
        "active": active,
        "recency": recency,
    }


def planner_state_from_distributed_manifest(
    root: Mapping[str, Any],
) -> Dict[str, Any]:
    """Return planner state with integer recency keys for planner restoration."""

    if int(root.get("checkpoint_version", 1)) < 3:
        raise ValueError("Distributed checkpoint v1/v2 has no resumable planner state")
    normalized = _normalize_planner_state(root.get("planner_state"))
    normalized["recency"] = {
        int(block_id): float(score)
        for block_id, score in normalized["recency"].items()
    }
    return normalized


def _validate_resident_rank_snapshot(
    root, rank_manifest, rank_dir, rank, block_owner, *, verify_integrity=True,
    verify_optimizer_payloads=True,
) -> None:
    """Check resident snapshots against the saved planner and owner topology."""
    from storage.resident_optimizer_checkpoint import validate_resident_checkpoint

    expected = {
        "optimizer_state_mode": "resident_blocks",
        "optimizer_state_saved": True,
        "adam_moments_saved": True,
        "optimizer_state_format_version": 1,
        "state_storage": "resident_snapshot",
        "snapshot_scope": "resident_only",
        "state_quantization": "off",
    }
    if any(rank_manifest.get(key) != value for key, value in expected.items()):
        raise RuntimeError(f"Distributed checkpoint rank {rank} has invalid resident snapshot metadata")
    value = rank_manifest.get("optimizer_state_manifest")
    if not value:
        raise RuntimeError(f"Distributed checkpoint rank {rank} is missing optimizer_state_manifest")
    path = Path(str(value))
    if not path.is_absolute():
        path = rank_dir / path
    path = path.resolve()
    if not path.is_relative_to(rank_dir.resolve()):
        raise RuntimeError(f"Distributed checkpoint rank {rank} resident snapshot escapes the rank directory")
    if verify_integrity:
        _verify_sha256(path, rank_manifest.get("optimizer_state_manifest_sha256", ""),
                       label=f"rank {rank} resident snapshot manifest")
    snapshot = validate_resident_checkpoint(
        path, block_size=int(root["block_size"]), verify_payloads=verify_optimizer_payloads,
    )
    if int(snapshot["global_optimizer_step"]) != int(root["global_optimizer_step"]):
        raise RuntimeError(f"Distributed checkpoint rank {rank} resident global_optimizer_step mismatch")
    resident_ids = snapshot["resident_block_ids"]
    num_blocks = int(root["num_blocks"])
    for block_id in resident_ids:
        if block_id >= num_blocks:
            raise RuntimeError(f"Distributed checkpoint rank {rank} resident block {block_id} out-of-range")
        if int(block_owner[block_id]) != rank:
            raise RuntimeError(f"Distributed checkpoint rank {rank} resident snapshot contains non-owner block {block_id}")
    expected_resident = {
        int(block_id) for block_id in root["planner_state"]["resident"]
        if int(block_owner[int(block_id)]) == rank
    }
    if set(resident_ids) != expected_resident:
        raise RuntimeError(f"Distributed checkpoint rank {rank} resident snapshot differs from planner_state")
    for raw_block_id, metadata in snapshot["blocks"].items():
        block_id = int(raw_block_id)
        expected_rows = min(int(root["block_size"]), int(root["total_points"]) - block_id * int(root["block_size"]))
        if int(metadata["row_count"]) != expected_rows:
            raise RuntimeError(f"Distributed checkpoint rank {rank} resident block {block_id} row_count mismatch")
    for field in ("optimizer_state_bytes", "optimizer_state_raw_bytes"):
        if int(rank_manifest.get(field, -1)) != int(snapshot.get(field, -2)):
            raise RuntimeError(f"Distributed checkpoint rank {rank} resident {field} mismatch")


def load_distributed_checkpoint_root(
    path: str | Path,
    *,
    verify_integrity: bool = True,
    verify_optimizer_payloads: bool = True,
) -> Dict[str, Any]:
    """Load the root manifest and verify v3 rank/owner provenance hashes."""

    checkpoint_dir = Path(path).resolve()
    root_file = checkpoint_dir / DISTRIBUTED_CHECKPOINT_MANIFEST
    if not root_file.is_file():
        raise FileNotFoundError(f"Distributed checkpoint manifest not found: {root_file}")
    with open(root_file, "r", encoding="utf-8") as handle:
        root = json.load(handle)

    from strategies.tide_engine.checkpoint_validation import validate_checkpoint_optimizer_algorithm
    validate_checkpoint_optimizer_algorithm(root)
    _validate_state_codebook_id(root)
    version = int(root.get("checkpoint_version", 1))
    if version not in {1, 2, DISTRIBUTED_CHECKPOINT_VERSION}:
        raise RuntimeError(
            "Unsupported distributed checkpoint version: "
            f"{version}; supported versions are 1, 2, and "
            f"{DISTRIBUTED_CHECKPOINT_VERSION}"
        )
    for field in (
        "world_size",
        "global_bsz",
        "next_iteration",
        "rank_manifests",
        "block_owner",
        "block_bounds",
    ):
        if field not in root:
            raise KeyError(f"Distributed checkpoint manifest missing required key: {field}")

    world_size = int(root["world_size"])
    rank_manifests = list(root["rank_manifests"])
    if world_size <= 0 or len(rank_manifests) != world_size:
        raise RuntimeError("Distributed checkpoint has an invalid rank_manifests list")

    if version == 1 and "per_rank_capacity_blocks" not in root:
        raise KeyError(
            "Distributed checkpoint v1 manifest missing required key: "
            "per_rank_capacity_blocks"
        )
    if version == 2 and "global_capacity_blocks" not in root:
        raise KeyError(
            "Distributed checkpoint v2 manifest missing required key: "
            "global_capacity_blocks"
        )
    if version == DISTRIBUTED_CHECKPOINT_VERSION:
        required_v3 = (
            "global_capacity_blocks",
            "capacity_semantics",
            "owner_policy",
            "block_version_semantics",
            "camera_assignment",
            "camera_microbatch",
            "optimizer_provenance",
            "global_optimizer_step",
            "optimizer_state_mode",
            "optimizer_ema_saved",
            "optimizer_curvature_saved",
            "planner_state",
            "block_owner_sha256",
            "rank_manifest_sha256",
            "total_points",
            "num_blocks",
            "block_size",
            "param_dim",
        )
        missing = [field for field in required_v3 if field not in root]
        if missing:
            raise KeyError(
                "Distributed checkpoint v3 manifest missing required keys: "
                + ", ".join(missing)
            )
        if not isinstance(root["optimizer_provenance"], Mapping):
            raise RuntimeError(
                "Distributed checkpoint v3 optimizer_provenance must be a mapping"
            )
        if str(root["capacity_semantics"]) != "global":
            raise RuntimeError(
                "Distributed checkpoint v3 capacity_semantics must be 'global'"
            )
        if str(root["block_version_semantics"]) != "monotonic_gpu_cpu_ssd":
            raise RuntimeError(
                "Distributed checkpoint v3 block_version_semantics must be "
                "'monotonic_gpu_cpu_ssd'"
            )
        global_bsz = int(root["global_bsz"])
        global_capacity = int(root["global_capacity_blocks"])
        next_iteration = int(root["next_iteration"])
        total_points = int(root["total_points"])
        planner_state = _normalize_planner_state(root["planner_state"])
        num_blocks = int(root["num_blocks"])
        block_size = int(root["block_size"])
        param_dim = int(root["param_dim"])
        provenance = root["optimizer_provenance"]
        uncapped_active_set = (
            global_capacity == -1
            and int(provenance.get("paper_resident_capacity_blocks", 0)) == -1
            and str(provenance.get("paper_resident_selection_policy", "")) == "passthrough_active_set"
            and int(provenance.get("tide_resident_per_rank_capacity_blocks", 0)) == 0
        )
        if global_bsz <= 0 or (global_capacity <= 0 and not uncapped_active_set):
            raise RuntimeError(
                "Distributed checkpoint v3 batch size and global capacity must be positive"
            )
        if next_iteration < 1:
            raise RuntimeError(
                "Distributed checkpoint v3 next_iteration must be positive"
            )
        expected_num_blocks = (
            (total_points + block_size - 1) // block_size
            if total_points > 0 and block_size > 0
            else -1
        )
        if (
            total_points <= 0
            or block_size <= 0
            or num_blocks != expected_num_blocks
            or param_dim != 59
        ):
            raise RuntimeError(
                "Distributed checkpoint v3 has inconsistent Gaussian topology: "
                f"total_points={total_points} num_blocks={num_blocks} "
                f"block_size={block_size} param_dim={param_dim}"
            )
        planner_block_ids = (
            planner_state["resident"]
            + planner_state["active"]
            + [int(value) for value in planner_state["recency"]]
        )
        if num_blocks < 0 or any(block_id >= num_blocks for block_id in planner_block_ids):
            raise RuntimeError(
                "Distributed checkpoint planner_state contains an out-of-range block ID"
            )
        if global_capacity > 0 and len(planner_state["resident"]) > global_capacity:
            raise RuntimeError(
                "Distributed checkpoint planner_state exceeds global capacity: "
                f"resident={len(planner_state['resident'])} capacity={global_capacity}"
            )
        if uncapped_active_set and set(planner_state["resident"]) != set(planner_state["active"]):
            raise RuntimeError("Uncapped checkpoint residency must equal the complete active set")
        global_optimizer_step = int(root["global_optimizer_step"])
        expected_optimizer_step = max(0, (next_iteration - 1) // global_bsz)
        if global_optimizer_step != expected_optimizer_step:
            raise RuntimeError(
                "Distributed checkpoint global_optimizer_step mismatch: "
                f"checkpoint={global_optimizer_step} expected={expected_optimizer_step}"
            )
        optimizer_state_mode = str(root["optimizer_state_mode"])
        if optimizer_state_mode == "cold_start_per_rank":
            if bool(root["optimizer_ema_saved"]) or bool(
                root["optimizer_curvature_saved"]
            ):
                raise RuntimeError(
                    "Distributed checkpoint v3 cold_start_per_rank must not claim persisted optimizer state"
                )
        elif optimizer_state_mode == "resident_checkpoint_per_rank":
            required_snapshot = {
                "optimizer_ema_saved": True,
                "optimizer_curvature_saved": False,
                "optimizer_state_format_version": 1,
                "state_storage": "resident_snapshot",
                "snapshot_scope": "resident_only",
                "state_quantization": "off",
            }
            if any(root.get(key) != value for key, value in required_snapshot.items()):
                raise RuntimeError("Distributed resident checkpoint has invalid snapshot metadata")
            if str(root["optimizer_provenance"].get("paper_optimizer_algorithm", "")) != "adam":
                raise RuntimeError("Distributed resident checkpoint supports only Adam")
        elif optimizer_state_mode in {
            "resident_ssd_cache_per_rank",
            "resident_ssd_cache_in_patch",
        }:
            if not bool(root["optimizer_ema_saved"]):
                raise RuntimeError(
                    "Distributed checkpoint v3 resident_ssd_cache* must save optimizer EMA state"
                )
            if bool(root["optimizer_curvature_saved"]):
                raise RuntimeError(
                    "Distributed checkpoint v3 resident_ssd_cache* cannot claim curvature EMA state"
                )
            expected_formats = {3, 4} if optimizer_state_mode == "resident_ssd_cache_in_patch" else {2}
            if int(root.get("optimizer_state_format_version", -1)) not in expected_formats:
                raise RuntimeError(
                    f"Distributed checkpoint v3 {optimizer_state_mode} requires "
                    f"optimizer_state_format_version in {sorted(expected_formats)}"
                )
            if optimizer_state_mode == "resident_ssd_cache_in_patch" and str(
                root.get("state_storage", "")
            ) != "in_patch":
                raise RuntimeError(
                    "Distributed checkpoint v3 resident_ssd_cache_in_patch requires "
                    "state_storage=in_patch"
                )
            if (
                optimizer_state_mode == "resident_ssd_cache_in_patch"
                and int(root.get("optimizer_state_format_version", 3)) >= 4
            ):
                required_quantized = (
                    "state_quantization",
                    "state_codec",
                    "state_codebook_id",
                    "state_quant_tile_size",
                )
                missing_quantized = [
                    field for field in required_quantized if field not in root
                ]
                if missing_quantized:
                    raise RuntimeError(
                        "Distributed quantized checkpoint is missing: "
                        + ", ".join(missing_quantized)
                    )
                quantization = str(root["state_quantization"])
                codec = str(root["state_codec"])
                expected_codec = {
                    "int8": "fixed_int8_v1",
                    "fp16": "fp16_v1",
                    "int8_dynamic": "dynamic_int8_v1",
                    "int8_calibrated": "calibrated_int8_v1",
                }.get(quantization)
                if expected_codec is None or codec != expected_codec:
                    raise RuntimeError(
                        "Distributed quantized checkpoint has an invalid "
                        f"quantization/codec pair: {quantization!r}/{codec!r}"
                    )
                if str(root.get("state_quantization", "")) in {"int8", "int8_dynamic", "int8_calibrated"} and not str(
                    root["state_codebook_id"]
                ):
                    raise RuntimeError(
                        "Distributed INT8 checkpoint requires a codebook id"
                    )
                if int(root["state_quant_tile_size"]) <= 0:
                    raise RuntimeError(
                        "Distributed quantized checkpoint requires a positive tile size"
                    )
                _validate_state_codebook_id(root)
        else:
            raise RuntimeError(
                "Distributed checkpoint v3 optimizer_state_mode must be "
                "'cold_start_per_rank', 'resident_checkpoint_per_rank', 'resident_ssd_cache_per_rank' or "
                "'resident_ssd_cache_in_patch'"
            )
        rank_hashes = list(root["rank_manifest_sha256"])
        if len(rank_hashes) != world_size:
            raise RuntimeError(
                "Distributed checkpoint has an invalid rank_manifest_sha256 list"
            )
        for field in ("rank_state_bytes", "rank_state_raw_bytes", "rank_optimizer_state_bytes", "rank_optimizer_state_raw_bytes"):
            if field in root:
                values = list(root[field])
                if len(values) != world_size or any(int(value) < 0 for value in values):
                    raise RuntimeError(
                        f"Distributed checkpoint has an invalid {field} list"
                    )
        for field in ("state_bytes", "state_raw_bytes", "optimizer_state_bytes", "optimizer_state_raw_bytes"):
            if field in root and int(root[field]) < 0:
                raise RuntimeError(
                    f"Distributed checkpoint has a negative {field}"
                )
            list_field = f"rank_{field}"
            if field in root and list_field in root:
                if int(root[field]) != sum(int(value) for value in root[list_field]):
                    raise RuntimeError(
                        f"Distributed checkpoint {field} does not match {list_field}"
                    )
        owner_file = _resolve_checkpoint_member(
            checkpoint_dir,
            root["block_owner"],
            label="block_owner",
            require_relative=True,
        )
        bounds_file = _resolve_checkpoint_member(
            checkpoint_dir,
            root["block_bounds"],
            label="block_bounds",
            require_relative=True,
        )
        rank_dirs = [
            _resolve_checkpoint_member(
                checkpoint_dir,
                rank_dir_value,
                label=f"rank {rank} manifest directory",
                require_relative=True,
            )
            for rank, rank_dir_value in enumerate(rank_manifests)
        ]
        if len(rank_dirs) != len(set(rank_dirs)):
            raise RuntimeError(
                "Distributed checkpoint v3 rank_manifests must reference distinct directories"
            )
        if verify_integrity:
            _verify_sha256(
                owner_file,
                root["block_owner_sha256"],
                label="block_owner",
            )
            for rank, (rank_dir, expected_hash) in enumerate(
                zip(rank_dirs, rank_hashes)
            ):
                _verify_sha256(
                    rank_dir / CHECKPOINT_MANIFEST,
                    expected_hash,
                    label=f"rank {rank} manifest",
                )

        if not owner_file.is_file():
            raise RuntimeError(
                f"Distributed checkpoint block_owner not found: {owner_file}"
            )
        block_owner = np.load(owner_file, allow_pickle=False)
        if block_owner.shape != (num_blocks,):
            raise RuntimeError(
                "Distributed checkpoint block_owner shape mismatch: "
                f"expected={(num_blocks,)} actual={block_owner.shape}"
            )
        if not np.issubdtype(block_owner.dtype, np.integer):
            raise RuntimeError(
                "Distributed checkpoint block_owner must have an integer dtype, "
                f"got {block_owner.dtype}"
            )
        invalid_owner = np.flatnonzero(
            (block_owner < 0) | (block_owner >= world_size)
        )
        if invalid_owner.size:
            raise RuntimeError(
                "Distributed checkpoint block_owner contains invalid ranks at "
                f"blocks={invalid_owner[:8].tolist()}"
            )

        if not bounds_file.is_file():
            raise RuntimeError(
                f"Distributed checkpoint block_bounds not found: {bounds_file}"
            )
        block_bounds = np.load(bounds_file, allow_pickle=False)
        if block_bounds.shape != (num_blocks, 6):
            raise RuntimeError(
                "Distributed checkpoint block_bounds shape mismatch: "
                f"expected={(num_blocks, 6)} actual={block_bounds.shape}"
            )
        if not np.issubdtype(block_bounds.dtype, np.floating) or not np.all(
            np.isfinite(block_bounds)
        ):
            raise RuntimeError(
                "Distributed checkpoint block_bounds must contain finite floating-point values"
            )
        if np.any(block_bounds[:, :3] > block_bounds[:, 3:]):
            raise RuntimeError(
                "Distributed checkpoint block_bounds contains min/max inversions"
            )

        rank_metadata_fields = (
            "total_points",
            "num_blocks",
            "block_size",
            "param_dim",
            "next_iteration",
        )
        root_metadata = {
            field: int(root[field]) for field in rank_metadata_fields
        }
        active_sh_degree = None
        for rank, rank_dir in enumerate(rank_dirs):
            rank_manifest = load_pure_ssd_checkpoint_manifest(rank_dir)
            if str(rank_manifest.get("checkpoint_type")) != "pure_ssd_incremental":
                raise RuntimeError(
                    f"Distributed checkpoint rank {rank} must be incremental"
                )
            rank_state_mode = str(rank_manifest.get("optimizer_state_mode", "cold_start"))
            if optimizer_state_mode == "cold_start_per_rank" and (
                rank_state_mode in {"resident_ssd_cache", "resident_blocks"}
                or bool(rank_manifest.get("optimizer_state_saved", False))
                or bool(rank_manifest.get("adam_moments_saved", False))
            ):
                raise RuntimeError(
                    f"Distributed checkpoint rank {rank} has saved optimizer state "
                    "but the root manifest declares cold_start_per_rank"
                )
            if optimizer_state_mode == "resident_checkpoint_per_rank":
                _validate_resident_rank_snapshot(
                    root, rank_manifest, rank_dir, rank, block_owner,
                    verify_integrity=verify_integrity,
                    verify_optimizer_payloads=verify_optimizer_payloads,
                )
            elif optimizer_state_mode == "resident_ssd_cache_per_rank":
                if rank_state_mode != "resident_ssd_cache":
                    raise RuntimeError(
                        f"Distributed checkpoint rank {rank} must contain resident_ssd_cache state"
                    )
                if not bool(rank_manifest.get("optimizer_state_saved", False)):
                    raise RuntimeError(
                        f"Distributed checkpoint rank {rank} did not save optimizer state"
                    )
                if not bool(rank_manifest.get("adam_moments_saved", False)):
                    raise RuntimeError(
                        f"Distributed checkpoint rank {rank} did not save Adam moments"
                    )
                state_manifest_value = rank_manifest.get("optimizer_state_manifest")
                if not state_manifest_value:
                    raise RuntimeError(
                        f"Distributed checkpoint rank {rank} is missing optimizer_state_manifest"
                    )
                state_manifest_path = Path(str(state_manifest_value))
                if not state_manifest_path.is_absolute():
                    state_manifest_path = rank_dir / state_manifest_path
                state_manifest_path = state_manifest_path.resolve()
                try:
                    state_manifest_path.relative_to(rank_dir.resolve())
                except ValueError as error:
                    raise RuntimeError(
                        f"Distributed checkpoint rank {rank} optimizer state manifest "
                        "escapes the rank checkpoint directory"
                    ) from error
                if not state_manifest_path.is_file():
                    raise RuntimeError(
                        f"Distributed checkpoint rank {rank} optimizer state manifest not found: "
                        f"{state_manifest_path}"
                    )
                with open(state_manifest_path, "r", encoding="utf-8") as handle:
                    state_payload = json.load(handle)
                if str(state_payload.get("optimizer_state_mode")) != "resident_ssd_cache":
                    raise RuntimeError(
                        f"Distributed checkpoint rank {rank} optimizer state manifest "
                        "has an unexpected optimizer_state_mode"
                    )
                if not bool(state_payload.get("optimizer_state_saved", False)) or not bool(
                    state_payload.get("adam_moments_saved", False)
                ):
                    raise RuntimeError(
                        f"Distributed checkpoint rank {rank} optimizer state manifest "
                        "does not claim saved Adam moments"
                    )
                if int(state_payload.get("optimizer_state_format_version", -1)) != 2:
                    raise RuntimeError(
                        f"Distributed checkpoint rank {rank} optimizer state manifest "
                        "requires optimizer_state_format_version=2"
                    )
                state_index_path = Path(str(state_payload["index"]))
                if not state_index_path.is_absolute():
                    state_index_path = state_manifest_path.parent / state_index_path
                state_index_path = state_index_path.resolve()
                try:
                    state_index_path.relative_to(state_manifest_path.parent.resolve())
                except ValueError as error:
                    raise RuntimeError(
                        f"Distributed checkpoint rank {rank} optimizer state index "
                        "escapes the state directory"
                    ) from error
                if not state_index_path.is_file():
                    raise RuntimeError(
                        f"Distributed checkpoint rank {rank} optimizer state index not found: "
                        f"{state_index_path}"
                    )
                with open(state_index_path, "r", encoding="utf-8") as handle:
                    state_index = json.load(handle)
                if int(state_index.get("state_format_version", -1)) != 2:
                    raise RuntimeError(
                        f"Distributed checkpoint rank {rank} optimizer state index "
                        "requires state_format_version=2"
                    )
                for raw_block_id in dict(state_index.get("blocks", {})):
                    block_id = int(raw_block_id)
                    if block_id < 0 or block_id >= num_blocks:
                        raise RuntimeError(
                            f"Distributed checkpoint rank {rank} optimizer state has out-of-range block {block_id}"
                        )
                    if int(block_owner[block_id]) != int(rank):
                        raise RuntimeError(
                            f"Distributed checkpoint rank {rank} optimizer state contains non-owner block {block_id}"
                        )
                    metadata = dict(state_index["blocks"][raw_block_id])
                    state_file = Path(str(metadata.get("path", "")))
                    if not state_file.is_absolute():
                        state_file = state_index_path.parent / state_file
                    state_file = state_file.resolve()
                    try:
                        state_file.relative_to(state_index_path.parent.resolve())
                    except ValueError as error:
                        raise RuntimeError(
                            f"Distributed checkpoint rank {rank} optimizer state block "
                            f"{block_id} escapes the state directory"
                        ) from error
                    _verify_sha256(
                        state_file,
                        metadata.get("sha256", ""),
                        label=f"rank {rank} optimizer state block {block_id}",
                    )
            elif optimizer_state_mode == "resident_ssd_cache_in_patch":
                if rank_state_mode != "resident_ssd_cache":
                    raise RuntimeError(
                        f"Distributed checkpoint rank {rank} must contain "
                        "resident_ssd_cache state"
                    )
                if not bool(rank_manifest.get("optimizer_state_saved", False)):
                    raise RuntimeError(
                        f"Distributed checkpoint rank {rank} did not save optimizer state"
                    )
                if not bool(rank_manifest.get("adam_moments_saved", False)):
                    raise RuntimeError(
                        f"Distributed checkpoint rank {rank} did not save Adam moments"
                    )
                if int(rank_manifest.get("optimizer_state_format_version", -1)) not in {3, 4}:
                    raise RuntimeError(
                        f"Distributed checkpoint rank {rank} requires "
                        "optimizer_state_format_version=3 or 4 for in-patch state"
                    )
                if str(rank_manifest.get("state_storage", "")) != "in_patch":
                    raise RuntimeError(
                        f"Distributed checkpoint rank {rank} must record "
                        "state_storage=in_patch"
                    )
                if rank_manifest.get("optimizer_state_manifest"):
                    raise RuntimeError(
                        f"Distributed checkpoint rank {rank} must not reference a "
                        "legacy optimizer_state_manifest in extent mode"
                    )
                for field in (
                    "state_quantization",
                    "state_codec",
                    "state_codebook_id",
                    "state_quant_tile_size",
                ):
                    if field in root and field in rank_manifest and root[field] != rank_manifest[field]:
                        raise RuntimeError(
                            f"Distributed checkpoint rank {rank} {field} mismatch: "
                            f"root={root[field]!r} rank={rank_manifest[field]!r}"
                        )
            for field, expected in root_metadata.items():
                actual = int(rank_manifest[field])
                if actual != expected:
                    raise RuntimeError(
                        f"Distributed checkpoint rank {rank} {field} mismatch: "
                        f"root={expected} rank={actual}"
                    )
            rank_sh_degree = int(rank_manifest.get("active_sh_degree", 0))
            if active_sh_degree is None:
                active_sh_degree = rank_sh_degree
            elif rank_sh_degree != active_sh_degree:
                raise RuntimeError(
                    f"Distributed checkpoint rank {rank} active_sh_degree mismatch"
                )

    root["_tide_distributed_checkpoint_dir"] = str(checkpoint_dir)
    root["_tide_distributed_root_file"] = str(root_file)
    return root


def load_distributed_checkpoint_manifest(
    path: str | Path,
    *,
    rank: int,
    world_size: int,
    global_bsz: int | None = None,
    args=None,
    verify_integrity: bool = True,
) -> Dict[str, Any]:
    checkpoint_dir = Path(path).resolve()
    root = load_distributed_checkpoint_root(
        checkpoint_dir,
        verify_integrity=verify_integrity,
        # Each rank validates its own M/V payloads in restore_resident_checkpoint.
        # Do not read all ranks' multi-GiB resident snapshots on every process.
        verify_optimizer_payloads=False,
    )

    saved_world_size = int(root["world_size"])
    if saved_world_size != int(world_size):
        raise RuntimeError(
            f"Distributed checkpoint WORLD_SIZE mismatch: saved={saved_world_size}, "
            f"current={world_size}"
        )
    if global_bsz is not None and int(root.get("global_bsz", -1)) != int(global_bsz):
        raise RuntimeError(
            f"Distributed checkpoint global batch mismatch: "
            f"saved={root.get('global_bsz')} current={global_bsz}"
        )
    rank_manifests = list(root["rank_manifests"])
    if int(rank) < 0 or int(rank) >= saved_world_size:
        raise ValueError(
            f"Distributed checkpoint rank out of range: rank={rank}, "
            f"world_size={saved_world_size}"
        )
    rank_dir = _resolve_checkpoint_member(checkpoint_dir, rank_manifests[int(rank)])
    manifest = load_pure_ssd_checkpoint_manifest(rank_dir)

    owner_file = _resolve_checkpoint_member(checkpoint_dir, root["block_owner"])
    bounds_file = _resolve_checkpoint_member(checkpoint_dir, root["block_bounds"])
    manifest["block_bounds"] = str(bounds_file.resolve())
    manifest["next_iteration"] = int(root["next_iteration"])
    manifest["_tide_distributed_root"] = root
    manifest["_tide_distributed_checkpoint_dir"] = str(checkpoint_dir)
    manifest["_tide_block_owner_file"] = str(owner_file.resolve())
    checkpoint_version = int(root.get("checkpoint_version", 1))
    if checkpoint_version >= 2:
        global_capacity = int(root["global_capacity_blocks"])
    else:
        global_capacity = int(root["per_rank_capacity_blocks"]) * saved_world_size
    manifest["_tide_global_capacity_blocks"] = global_capacity
    manifest["_tide_owner_policy"] = str(
        root.get("owner_policy", "visibility_weighted_lpt")
    )
    if checkpoint_version >= 3:
        manifest["_tide_optimizer_provenance"] = dict(
            root["optimizer_provenance"]
        )
        manifest["_tide_global_optimizer_step"] = int(
            root["global_optimizer_step"]
        )
        manifest["_tide_optimizer_state_mode"] = str(
            root["optimizer_state_mode"]
        )
        manifest["_tide_planner_state"] = planner_state_from_distributed_manifest(root)
    if args is not None:
        validate_distributed_checkpoint_resume(
            args,
            root,
            world_size=world_size,
            global_bsz=global_bsz,
        )
    return manifest


def _atomic_numpy_save(array: np.ndarray, path: Path) -> None:
    temp = path.with_name(f".{path.name}.tmp")
    with open(temp, "wb") as handle:
        np.save(handle, array)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temp, path)


def write_distributed_incremental_checkpoint(
    *,
    context,
    storage_adapter,
    gaussians,
    checkpoint_dir: str | Path,
    iteration: int,
    next_iteration: int,
    args,
    block_owner,
    planner_state=None,
    global_optimizer_step: int | None = None,
    log_file=None,
) -> Dict[str, Any]:
    checkpoint_dir = Path(checkpoint_dir)
    setup_result = {
        "ok": True,
        "rank": int(context.rank),
    }
    if context.is_rank0:
        try:
            checkpoint_dir.mkdir(parents=True, exist_ok=True)
        except BaseException as error:
            setup_result = {
                "ok": False,
                "rank": int(context.rank),
                "error_type": type(error).__name__,
                "error_message": str(error),
            }
    setup_results = context.all_gather_object(setup_result)
    setup_errors = [
        value for value in setup_results if not bool(value.get("ok"))
    ]
    if setup_errors:
        details = "; ".join(
            f"rank {value['rank']}: {value['error_type']}: "
            f"{value['error_message']}"
            for value in setup_errors
        )
        raise RuntimeError(
            f"Distributed checkpoint directory setup failed: {details}"
        )
    context.barrier()

    rank_dir = checkpoint_dir / f"rank_{context.rank}"
    try:
        rank_manifest = write_pure_ssd_incremental_checkpoint(
            storage_adapter=storage_adapter,
            gaussians=gaussians,
            checkpoint_dir=rank_dir,
            iteration=iteration,
            next_iteration=next_iteration,
            args=args,
            log_file=log_file,
        )
        rank_result = {
            "ok": True,
            "rank": int(context.rank),
            "path": f"rank_{context.rank}",
            "manifest_sha256": _sha256_file(rank_dir / CHECKPOINT_MANIFEST),
            "patch_files": int(rank_manifest.get("patch_files", 0)),
            "patch_bytes": int(rank_manifest.get("patch_bytes", 0)),
            "optimizer_state_mode": str(
                rank_manifest.get("optimizer_state_mode", "cold_start")
            ),
            "optimizer_state_saved": bool(
                rank_manifest.get("optimizer_state_saved", False)
            ),
            "adam_moments_saved": bool(
                rank_manifest.get("adam_moments_saved", False)
            ),
            "optimizer_state_format_version": int(
                rank_manifest.get("optimizer_state_format_version", 0)
            ),
            "state_storage": str(rank_manifest.get("state_storage", "")),
            "snapshot_scope": str(rank_manifest.get("snapshot_scope", "")),
            "state_quantization": str(rank_manifest.get("state_quantization", "off")),
            "state_codec": str(rank_manifest.get("state_codec", "fp32_v1")),
            "state_codebook_id": str(rank_manifest.get("state_codebook_id", "")),
            "state_quant_tile_size": int(rank_manifest.get("state_quant_tile_size", 0)),
            "state_bytes": int(rank_manifest.get("state_bytes", 0)),
            "state_raw_bytes": int(rank_manifest.get("state_raw_bytes", 0)),
            "optimizer_state_bytes": int(rank_manifest.get("optimizer_state_bytes", 0)),
            "optimizer_state_raw_bytes": int(rank_manifest.get("optimizer_state_raw_bytes", 0)),
        }
    except Exception as error:
        rank_result = {
            "ok": False,
            "rank": int(context.rank),
            "error_type": type(error).__name__,
            "error_message": str(error),
        }
    rank_results = context.all_gather_object(rank_result)
    rank_errors = [value for value in rank_results if not bool(value.get("ok"))]
    if rank_errors:
        details = "; ".join(
            f"rank {value['rank']}: {value['error_type']}: {value['error_message']}"
            for value in rank_errors
        )
        raise RuntimeError(f"Distributed checkpoint rank write failed: {details}")
    context.barrier()

    root_manifest = None
    root_error = None
    if context.is_rank0:
        try:
            if planner_state is None:
                planner_state = getattr(args, "_tide_distributed_planner_state", None)
            normalized_planner_state = _normalize_planner_state(planner_state)
            if global_optimizer_step is None:
                global_optimizer_step = getattr(
                    gaussians,
                    "_tide_global_optimizer_step",
                    None,
                )
            if global_optimizer_step is None:
                global_optimizer_step = getattr(
                    args,
                    "_tide_global_optimizer_step",
                    None,
                )
            if global_optimizer_step is None:
                global_bsz = int(args.bsz)
                if global_bsz <= 0:
                    raise ValueError(
                        "Distributed checkpoint global batch size must be positive"
                    )
                global_optimizer_step = max(
                    0,
                    (int(next_iteration) - 1) // global_bsz,
                )
            global_optimizer_step = int(global_optimizer_step)
            if global_optimizer_step < 0:
                raise ValueError("global_optimizer_step must be non-negative")

            owner_file = checkpoint_dir / "block_owner.npy"
            bounds_file = checkpoint_dir / "block_bounds.npy"
            _atomic_numpy_save(np.asarray(block_owner, dtype=np.int32), owner_file)
            _atomic_numpy_save(
                np.asarray(storage_adapter.block_bounds, dtype=np.float32), bounds_file
            )
            ordered = sorted(rank_results, key=lambda value: int(value["rank"]))
            if [int(value["rank"]) for value in ordered] != list(
                range(int(context.world_size))
            ):
                raise RuntimeError(
                    "Distributed checkpoint rank results are incomplete or duplicated"
                )
            requested_state_mode = str(
                getattr(args, "paper_optimizer_state_mode", "resident_blocks")
            ).lower()
            root_optimizer_format_version = 2
            root_state_storage = ""
            root_state_quantization = "off"
            root_state_codec = "fp32_v1"
            root_state_codebook_id = ""
            root_state_quant_tile_size = 0
            root_snapshot_scope = ""
            if requested_state_mode == "resident_ssd_cache":
                in_patch = all(
                    value["optimizer_state_mode"] == "resident_ssd_cache"
                    and value["optimizer_state_saved"]
                    and value["adam_moments_saved"]
                    and int(value["optimizer_state_format_version"]) in {3, 4}
                    and str(value.get("state_storage", "")) == "in_patch"
                    for value in ordered
                )
                legacy = all(
                    value["optimizer_state_mode"] == "resident_ssd_cache"
                    and value["optimizer_state_saved"]
                    and value["adam_moments_saved"]
                    and int(value["optimizer_state_format_version"]) == 2
                    for value in ordered
                )
                if in_patch:
                    in_patch_formats = {int(value["optimizer_state_format_version"]) for value in ordered}
                    in_patch_codecs = {str(value.get("state_codec", "fp32_v1")) for value in ordered}
                    in_patch_codebook_ids = {str(value.get("state_codebook_id", "")) for value in ordered}
                    in_patch_quantization = {str(value.get("state_quantization", "off")) for value in ordered}
                    in_patch_tile_sizes = {int(value.get("state_quant_tile_size", 0)) for value in ordered}
                    if (
                        len(in_patch_formats) != 1
                        or len(in_patch_codecs) != 1
                        or len(in_patch_codebook_ids) != 1
                        or len(in_patch_quantization) != 1
                        or len(in_patch_tile_sizes) != 1
                    ):
                        raise RuntimeError(
                            "Distributed in-patch state requires every rank to use "
                            "the same format, codec, quantization and tile size"
                        )
                    root_optimizer_state_mode = "resident_ssd_cache_in_patch"
                    root_optimizer_format_version = next(iter(in_patch_formats))
                    root_state_storage = "in_patch"
                    root_state_quantization = next(iter(in_patch_quantization))
                    root_state_codec = next(iter(in_patch_codecs))
                    root_state_codebook_id = next(iter(in_patch_codebook_ids))
                    root_state_quant_tile_size = next(iter(in_patch_tile_sizes))
                elif legacy:
                    root_optimizer_state_mode = "resident_ssd_cache_per_rank"
                    root_state_quantization = "off"
                    root_state_codec = "fp32_v1"
                    root_state_quant_tile_size = 0
                    root_state_codebook_id = ""
                else:
                    raise RuntimeError(
                        "Distributed resident_ssd_cache checkpoint requires every rank "
                        "to save optimizer state consistently: either "
                        "optimizer_state_format_version=3 with state_storage=in_patch "
                        "or optimizer_state_format_version=2 per-rank state"
                    )
                root_optimizer_ema_saved = True
                root_optimizer_curvature_saved = False
            elif requested_state_mode == "resident_blocks" and str(
                getattr(args, "paper_optimizer_algorithm", "adam")
            ).lower() == "adam":
                if not all(
                    value["optimizer_state_mode"] == "resident_blocks"
                    and value["optimizer_state_saved"]
                    and value["adam_moments_saved"]
                    and int(value["optimizer_state_format_version"]) == 1
                    and value.get("state_storage") == "resident_snapshot"
                    and value.get("snapshot_scope") == "resident_only"
                    and value.get("state_quantization") == "off"
                    for value in ordered
                ):
                    raise RuntimeError("Distributed resident_blocks checkpoint requires every rank to save resident M/V")
                root_optimizer_state_mode = "resident_checkpoint_per_rank"
                root_optimizer_format_version = 1
                root_state_storage = "resident_snapshot"
                root_snapshot_scope = "resident_only"
                root_optimizer_ema_saved = True
                root_optimizer_curvature_saved = False
            else:
                root_optimizer_state_mode = "cold_start_per_rank"
                root_optimizer_ema_saved = False
                root_optimizer_curvature_saved = False
            root_manifest = {
                "checkpoint_version": DISTRIBUTED_CHECKPOINT_VERSION,
                "checkpoint_type": "pure_ssd_distributed_incremental",
                "iteration": int(iteration),
                "next_iteration": int(next_iteration),
                "world_size": int(context.world_size),
                "global_bsz": int(args.bsz),
                "global_capacity_blocks": int(
                    args.paper_resident_capacity_blocks
                ),
                "capacity_semantics": "global",
                "owner_policy": str(
                    getattr(args, "_tide_owner_policy", "stable_round_robin")
                ),
                "block_version_semantics": "monotonic_gpu_cpu_ssd",
                "camera_assignment": str(args.tide_camera_assignment),
                "camera_microbatch": int(args.tide_camera_microbatch),
                # Execution settings are recorded for reproducibility. They
                # do not affect checkpoint compatibility or optimizer state.
                "tile_schedule": str(getattr(args, "tide_tile_schedule", "heavy_first")),
                "cuda_graph": str(getattr(args, "tide_cuda_graph", "off")),
                "pair_overflow_policy": str(getattr(args, "tide_pair_overflow_policy", "eager_split")),
                "pair_capacity": int(getattr(args, "tide_pair_capacity", 0)),
                "block_owner": owner_file.name,
                "block_owner_sha256": _sha256_file(owner_file),
                "block_bounds": bounds_file.name,
                "rank_manifests": [value["path"] for value in ordered],
                "rank_manifest_sha256": [
                    value["manifest_sha256"] for value in ordered
                ],
                "rank_patch_files": [value["patch_files"] for value in ordered],
                "rank_patch_bytes": [value["patch_bytes"] for value in ordered],
                "optimizer_provenance": build_optimizer_provenance(args),
                "global_optimizer_step": global_optimizer_step,
                "optimizer_state_mode": root_optimizer_state_mode,
                "optimizer_ema_saved": root_optimizer_ema_saved,
                "optimizer_curvature_saved": root_optimizer_curvature_saved,
                "optimizer_state_format_version": int(root_optimizer_format_version),
                "state_storage": root_state_storage,
                "snapshot_scope": root_snapshot_scope,
                "state_quantization": root_state_quantization,
                "state_codec": root_state_codec,
                "state_codebook_id": root_state_codebook_id,
                "state_quant_tile_size": int(root_state_quant_tile_size),
                "rank_state_bytes": [int(value.get("state_bytes", 0)) for value in ordered],
                "rank_state_raw_bytes": [int(value.get("state_raw_bytes", 0)) for value in ordered],
                "state_bytes": int(sum(int(value.get("state_bytes", 0)) for value in ordered)),
                "state_raw_bytes": int(sum(int(value.get("state_raw_bytes", 0)) for value in ordered)),
                "rank_optimizer_state_bytes": [int(value.get("optimizer_state_bytes", 0)) for value in ordered],
                "optimizer_state_bytes": sum(int(value.get("optimizer_state_bytes", 0)) for value in ordered),
                "rank_optimizer_state_raw_bytes": [int(value.get("optimizer_state_raw_bytes", 0)) for value in ordered],
                "optimizer_state_raw_bytes": sum(int(value.get("optimizer_state_raw_bytes", 0)) for value in ordered),
                "planner_state": normalized_planner_state,
                "total_points": int(storage_adapter.num_points),
                "num_blocks": int(storage_adapter.num_blocks),
                "block_size": int(storage_adapter.block_size),
                "param_dim": 59,
            }
            _atomic_json_dump(
                root_manifest,
                checkpoint_dir / DISTRIBUTED_CHECKPOINT_MANIFEST,
            )
            # Re-open the just-written tree before allowing the other ranks to
            # continue.  This validates rank-local optimizer ownership and
            # checksums while failures can still be reported collectively.
            load_distributed_checkpoint_root(checkpoint_dir, verify_integrity=True)
        except Exception as error:
            root_error = {
                "error_type": type(error).__name__,
                "error_message": str(error),
            }
    root_result = context.broadcast_object(
        {"manifest": root_manifest, "error": root_error}
        if context.is_rank0
        else None
    )
    if root_result["error"] is not None:
        error = root_result["error"]
        raise RuntimeError(
            "Distributed checkpoint root manifest write failed: "
            f"{error['error_type']}: {error['error_message']}"
        )
    root_manifest = root_result["manifest"]
    context.barrier()
    return root_manifest
