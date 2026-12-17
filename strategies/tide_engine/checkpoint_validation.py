"""Optimizer provenance and strict checkpoint-resume validation."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Dict, Iterable


_MISSING = object()


def _validate_state_codebook_id(metadata: Mapping[str, Any]) -> None:
    identity = str(metadata.get("state_codebook_id", ""))
    if (metadata.get("state_quantization") == "int8"
            or metadata.get("state_codec") == "fixed_int8_v1"
            or identity.startswith("fixed_sha256:")):
        from storage.state_fixed_codebook import FIXED_CODEBOOK_ID
        if (metadata.get("state_quantization") != "int8"
                or metadata.get("state_codec") != "fixed_int8_v1"
                or identity != FIXED_CODEBOOK_ID):
            raise ValueError("Fixed INT8 checkpoint has an invalid codec/codebook identity")
        from storage.state_fixed_quantization import SUPPORTED_QTILE_SIZES
        if int(metadata.get("state_quant_tile_size", 0)) not in SUPPORTED_QTILE_SIZES:
            raise ValueError("Fixed INT8 checkpoint requires tile size 512 or 2048")
        return
    if metadata.get("state_quantization") != "int8_calibrated":
        return
    prefix = "calibrated_sha256:"
    digest = identity[len(prefix):] if identity.startswith(prefix) else ""
    if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
        raise ValueError("Calibrated state checkpoint requires its SHA256 codebook identity")


def normalize_optimizer_algorithm(value: Any) -> str:
    algorithm = str(value).strip().lower()
    if algorithm != "adam":
        raise ValueError(f"Unsupported legacy optimizer algorithm in checkpoint: {algorithm}")
    return algorithm


def validate_checkpoint_optimizer_algorithm(metadata: Mapping[str, Any]) -> None:
    """Reject unsupported algorithms before loading any checkpoint payload."""
    for name in ("paper_optimizer_algorithm", "optimizer_algorithm", "algorithm", "optimizer"):
        value = metadata.get(name)
        if value is not None and str(value).strip():
            normalize_optimizer_algorithm(value)
    for name in ("args", "optimizer_provenance", "_tide_distributed_root"):
        nested = metadata.get(name)
        if isinstance(nested, Mapping):
            validate_checkpoint_optimizer_algorithm(nested)


def normalize_resident_policy(value: Any) -> str:
    policy = str(value).strip().lower()
    return {
        "topc": "topc_strict",
        "topc_balanced_active_first": "topc_balanced",
        "topc_strict_active_first": "topc_strict",
    }.get(policy, policy)


_normalize_resident_policy = normalize_resident_policy




def _normalize_lower(value: Any) -> str:
    return str(value).strip().lower()


def _optimizer_step_count(iterations: Any, bsz: Any) -> int:
    iterations = int(iterations)
    bsz = int(bsz)
    if iterations <= 0:
        raise ValueError(f"iterations must be positive, got {iterations}")
    if bsz <= 0:
        raise ValueError(f"bsz must be positive, got {bsz}")
    return (iterations - 1) // bsz + 1


_ALIASES = {
    "paper_optimizer_algorithm": (
        "paper_optimizer_algorithm",
        "optimizer_algorithm",
        "optimizer",
    ),
}


_FIELD_SPECS = {
    "paper_optimizer_algorithm": (normalize_optimizer_algorithm, "adam"),
    "bsz": (int, _MISSING),
    "paper_optimizer_backend": (_normalize_lower, "gpu_resident"),
    "paper_optimizer_state_mode": (_normalize_lower, "resident_blocks"),
    "paper_resident_capacity_blocks": (int, 2048),
    "tide_resident_per_rank_capacity_blocks": (int, 0),
    "paper_resident_selection_policy": (_normalize_resident_policy, "topc_balanced"),
    "paper_resident_lambda": (float, 0.3),
    "paper_resident_recency_decay": (float, 0.95),
    "paper_balanced_seed_fraction": (float, 0.25),
    "lambda_dssim": (float, 0.2),
    "ssd_schedule_ordering": (_normalize_lower, "trajectory"),
}

_COMMON_FIELDS = (
    "paper_optimizer_algorithm",
    "bsz",
    "paper_optimizer_backend",
    "paper_optimizer_state_mode",
    "paper_resident_capacity_blocks",
    "tide_resident_per_rank_capacity_blocks",
    "paper_resident_selection_policy",
    "paper_resident_lambda",
    "paper_resident_recency_decay",
    "paper_balanced_seed_fraction",
    "lambda_dssim",
    "ssd_schedule_ordering",
)


def _get(source: Any, name: str, default: Any = _MISSING) -> Any:
    aliases = _ALIASES.get(name, (name,))
    if isinstance(source, Mapping):
        for alias in aliases:
            if alias in source:
                return source[alias]
    else:
        for alias in aliases:
            if hasattr(source, alias):
                return getattr(source, alias)
    if default is _MISSING:
        raise KeyError(name)
    return default


def _canonical_value(source: Any, name: str, *, use_default: bool) -> Any:
    normalize, default = _FIELD_SPECS[name]
    value = _get(source, name, default if use_default else _MISSING)
    if value is None:
        if default is _MISSING:
            raise KeyError(name)
        value = default
    return normalize(value)


def build_optimizer_provenance(args: Any) -> Dict[str, Any]:
    """Build the canonical optimizer configuration stored by v3 checkpoints."""

    provenance = {"provenance_version": 1}
    for name in _COMMON_FIELDS:
        provenance[name] = _canonical_value(args, name, use_default=True)

    iterations = _get(args, "iterations", None)
    if iterations is not None:
        provenance["iterations"] = int(iterations)
        provenance["optimizer_total_steps"] = _optimizer_step_count(
            iterations,
            provenance["bsz"],
        )
    return provenance


def _format_mismatches(prefix: str, mismatches: Iterable[str]) -> ValueError:
    return ValueError(f"{prefix}: " + "; ".join(mismatches))


def validate_optimizer_provenance(
    args: Any,
    provenance: Mapping[str, Any],
    *,
    strict: bool,
    context: str,
) -> None:
    """Validate an optimizer provenance mapping against requested arguments."""

    try:
        saved_algorithm = _canonical_value(
            provenance,
            "paper_optimizer_algorithm",
            use_default=False,
        )
    except KeyError:
        requested = _canonical_value(args, "paper_optimizer_algorithm", use_default=True)
        if requested != "adam":
            raise ValueError(
                f"{context} has no optimizer metadata; "
                "resume it with Adam"
            )
        return

    requested_algorithm = _canonical_value(
        args,
        "paper_optimizer_algorithm",
        use_default=True,
    )
    if saved_algorithm != requested_algorithm:
        raise ValueError(
            f"{context} optimizer mismatch: checkpoint={saved_algorithm!r}, "
            f"requested={requested_algorithm!r}"
        )

    fields = list(_COMMON_FIELDS)
    mismatches = []
    for name in fields:
        if name == "paper_optimizer_algorithm":
            continue
        try:
            # Older v3 checkpoints predate owner quotas and used global-only
            # selection. Treat the absent field as disabled even in strict
            # mode; enabling a quota on those checkpoints still mismatches 0.
            saved = _canonical_value(
                provenance, name,
                use_default=(not strict or name == "tide_resident_per_rank_capacity_blocks"),
            )
        except KeyError:
            mismatches.append(f"{name}: missing from checkpoint")
            continue
        try:
            requested = _canonical_value(args, name, use_default=True)
        except KeyError:
            mismatches.append(f"{name}: missing from requested configuration")
            continue
        if saved != requested:
            mismatches.append(f"{name}: checkpoint={saved!r}, requested={requested!r}")

    if mismatches:
        raise _format_mismatches(f"{context} configuration mismatch", mismatches)


def _validate_resident_snapshot_metadata(
    args: Any, metadata: Mapping[str, Any], *, distributed: bool
) -> None:
    if _canonical_value(args, "paper_optimizer_algorithm", use_default=True) != "adam":
        raise ValueError("Resident checkpoint supports only Adam")
    if _canonical_value(args, "paper_optimizer_state_mode", use_default=True) != "resident_blocks":
        raise ValueError("Resident checkpoint requires resident_blocks; requested mode differs")
    required = {
        "optimizer_state_format_version": 1,
        "state_storage": "resident_snapshot",
        "snapshot_scope": "resident_only",
        "state_quantization": "off",
    }
    for field, expected in required.items():
        if metadata.get(field) != expected:
            raise ValueError(f"Resident checkpoint requires {field}={expected!r}")
    if distributed:
        if not bool(metadata.get("optimizer_ema_saved", False)):
            raise ValueError("Resident checkpoint must save optimizer EMA state")
        if bool(metadata.get("optimizer_curvature_saved", True)):
            raise ValueError("Resident checkpoint cannot claim curvature EMA state")
    else:
        if not bool(metadata.get("optimizer_state_saved", False)) or not bool(
            metadata.get("adam_moments_saved", False)
        ):
            raise ValueError("Resident checkpoint must save Adam moments")
        if not metadata.get("optimizer_state_manifest"):
            raise ValueError("Resident checkpoint is missing optimizer_state_manifest")


def validate_pure_ssd_checkpoint_optimizer(args: Any, manifest: Mapping[str, Any]) -> None:
    """Validate optimizer semantics for a single-rank or wrapped checkpoint."""

    if bool(manifest.get("evaluation_only", False)):
        raise ValueError("Evaluation-only checkpoint views cannot resume training")
    validate_checkpoint_optimizer_algorithm(manifest)
    _validate_state_codebook_id(manifest)
    distributed_root = manifest.get("_tide_distributed_root")
    if distributed_root is not None:
        validate_distributed_checkpoint_resume(args, distributed_root)
        return
    if str(manifest.get("optimizer_state_mode", "")) == "resident_blocks":
        _validate_resident_snapshot_metadata(args, manifest, distributed=False)
    state_format = int(manifest.get("optimizer_state_format_version", 0))
    if state_format >= 4:
        required_quantized = (
            "state_quantization",
            "state_codec",
            "state_codebook_id",
            "state_quant_tile_size",
        )
        missing_quantized = [field for field in required_quantized if field not in manifest]
        if missing_quantized:
            raise ValueError(
                "Quantized Pure SSD checkpoint is missing: "
                + ", ".join(missing_quantized)
            )
        if manifest.get("state_quantization") not in {"int8", "fp16", "int8_dynamic", "int8_calibrated"}:
            raise ValueError("Quantized Pure SSD checkpoint has an invalid state_quantization")
        if manifest.get("state_codec") != {"int8": "fixed_int8_v1", "fp16": "fp16_v1", "int8_dynamic": "dynamic_int8_v1",
                                          "int8_calibrated": "calibrated_int8_v1"}[manifest["state_quantization"]]:
            raise ValueError("Quantized Pure SSD checkpoint has an invalid state_codec")
        if manifest.get("state_quantization") in {"int8", "int8_dynamic", "int8_calibrated"} and not str(
            manifest.get("state_codebook_id", "")
        ):
            raise ValueError("Quantized INT8 Pure SSD checkpoint requires a codebook id")
        if int(manifest.get("state_quant_tile_size", 0)) <= 0:
            raise ValueError("Quantized Pure SSD checkpoint requires a positive tile size")
        _validate_state_codebook_id(manifest)
    validate_optimizer_provenance(
        args,
        manifest.get("args") or {},
        strict=False,
        context="Pure SSD checkpoint",
    )


def validate_distributed_checkpoint_resume(
    args: Any,
    root: Mapping[str, Any],
    *,
    world_size: int | None = None,
    global_bsz: int | None = None,
) -> None:
    """Reject distributed resumes whose execution or optimizer semantics changed."""

    if bool(root.get("evaluation_only", False)):
        raise ValueError("Evaluation-only checkpoint views cannot resume training")
    validate_checkpoint_optimizer_algorithm(root)
    _validate_state_codebook_id(root)
    version = int(root.get("checkpoint_version", 1))
    if version not in {1, 2, 3}:
        raise ValueError(
            "Unsupported distributed checkpoint version: "
            f"{version}; supported versions are 1, 2, and 3"
        )
    requested_world_size = world_size
    if requested_world_size is None:
        requested_world_size = _get(args, "world_size", None)
    if requested_world_size is not None and int(root["world_size"]) != int(
        requested_world_size
    ):
        raise ValueError(
            "Distributed checkpoint world_size mismatch: "
            f"checkpoint={root['world_size']!r}, requested={requested_world_size!r}"
        )

    requested_bsz = global_bsz
    if requested_bsz is None:
        requested_bsz = _get(args, "bsz", None)
    if requested_bsz is not None and int(root["global_bsz"]) != int(requested_bsz):
        raise ValueError(
            "Distributed checkpoint global_bsz mismatch: "
            f"checkpoint={root['global_bsz']!r}, requested={requested_bsz!r}"
        )

    requested_algorithm = _canonical_value(
        args,
        "paper_optimizer_algorithm",
        use_default=True,
    )
    if version < 3:
        if requested_algorithm != "adam":
            raise ValueError(
                f"Distributed checkpoint v{version} predates optimizer provenance; "
                "legacy v1/v2 checkpoints can only resume with Adam"
            )
    else:
        provenance = root.get("optimizer_provenance")
        if not isinstance(provenance, Mapping):
            raise ValueError("Distributed checkpoint v3 is missing optimizer_provenance")
        validate_optimizer_provenance(
            args,
            provenance,
            strict=True,
            context="Distributed checkpoint",
        )
        state_mode = str(root.get("optimizer_state_mode"))
        if state_mode == "cold_start_per_rank":
            if bool(root.get("optimizer_ema_saved", True)):
                raise ValueError(
                    "Distributed checkpoint v3 unexpectedly claims persisted optimizer EMA state"
                )
            if bool(root.get("optimizer_curvature_saved", True)):
                raise ValueError(
                    "Distributed checkpoint v3 unexpectedly claims persisted curvature EMA state"
                )
        elif state_mode == "resident_checkpoint_per_rank":
            _validate_resident_snapshot_metadata(args, root, distributed=True)
        elif state_mode in {"resident_ssd_cache_per_rank", "resident_ssd_cache_in_patch"}:
            if not bool(root.get("optimizer_ema_saved", False)):
                raise ValueError(
                    "Distributed checkpoint v3 resident_ssd_cache* must save optimizer EMA state"
                )
            if bool(root.get("optimizer_curvature_saved", True)):
                raise ValueError(
                    "Distributed checkpoint v3 resident_ssd_cache* cannot claim curvature EMA state"
                )
            expected_formats = {3, 4} if state_mode == "resident_ssd_cache_in_patch" else {2}
            if int(root.get("optimizer_state_format_version", -1)) not in expected_formats:
                raise ValueError(
                    f"Distributed checkpoint v3 {state_mode} requires "
                    f"optimizer_state_format_version in {sorted(expected_formats)}"
                )
            if state_mode == "resident_ssd_cache_in_patch" and str(
                root.get("state_storage", "")
            ) != "in_patch":
                raise ValueError(
                    "Distributed checkpoint v3 resident_ssd_cache_in_patch requires "
                    "state_storage=in_patch"
                )
            if (
                state_mode == "resident_ssd_cache_in_patch"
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
                    raise ValueError(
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
                    raise ValueError(
                        "Distributed quantized checkpoint has an invalid "
                        f"quantization/codec pair: {quantization!r}/{codec!r}"
                    )
                if str(root.get("state_quantization", "")) in {"int8", "int8_dynamic", "int8_calibrated"} and not str(
                    root["state_codebook_id"]
                ):
                    raise ValueError(
                        "Distributed INT8 checkpoint requires a codebook id"
                    )
                if int(root["state_quant_tile_size"]) <= 0:
                    raise ValueError(
                        "Distributed quantized checkpoint requires a positive tile size"
                    )
                _validate_state_codebook_id(root)
            if str(_canonical_value(args, "paper_optimizer_state_mode", use_default=True)) != "resident_ssd_cache":
                raise ValueError(
                    "Distributed checkpoint contains resident_ssd_cache state but requested mode differs"
                )
        else:
            raise ValueError(
                "Distributed checkpoint v3 optimizer_state_mode must be "
                "'cold_start_per_rank', 'resident_checkpoint_per_rank', 'resident_ssd_cache_per_rank' or "
                "'resident_ssd_cache_in_patch'"
            )
        global_optimizer_step = int(root.get("global_optimizer_step", -1))
        if global_optimizer_step < 0:
            raise ValueError(
                "Distributed checkpoint v3 has an invalid global_optimizer_step"
            )
        expected_step = max(
            0,
            (int(root["next_iteration"]) - 1) // int(root["global_bsz"]),
        )
        if global_optimizer_step != expected_step:
            raise ValueError(
                "Distributed checkpoint global_optimizer_step mismatch: "
                f"checkpoint={global_optimizer_step!r}, expected={expected_step!r} "
                "from next_iteration/global_bsz"
            )
        saved_total_steps = int(provenance.get("optimizer_total_steps", 0))
        if saved_total_steps and global_optimizer_step > saved_total_steps:
            raise ValueError(
                "Distributed checkpoint global_optimizer_step exceeds "
                "optimizer_total_steps"
            )

    if version >= 2:
        saved_capacity = int(root["global_capacity_blocks"])
    else:
        saved_capacity = int(root["per_rank_capacity_blocks"]) * int(root["world_size"])
    requested_capacity = _get(args, "paper_resident_capacity_blocks", None)
    if requested_capacity is not None and saved_capacity != int(requested_capacity):
        raise ValueError(
            "Distributed checkpoint paper_resident_capacity_blocks mismatch: "
            f"checkpoint={saved_capacity!r}, requested={int(requested_capacity)!r}"
        )

    camera_fields = {
        "tide_camera_assignment": "camera_assignment",
        "tide_camera_microbatch": "camera_microbatch",
    }
    for argument_name, manifest_name in camera_fields.items():
        requested = _get(args, argument_name, None)
        if requested is None or manifest_name not in root:
            continue
        normalize = int if argument_name == "tide_camera_microbatch" else _normalize_lower
        saved_value = normalize(root[manifest_name])
        requested_value = normalize(requested)
        if saved_value != requested_value:
            raise ValueError(
                f"Distributed checkpoint {argument_name} mismatch: "
                f"checkpoint={saved_value!r}, requested={requested_value!r}"
            )
