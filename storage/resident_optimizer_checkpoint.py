"""Portable snapshots of GPU-resident Adam state, independent of eviction policy."""

from __future__ import annotations

import hashlib
import io
import json
import os
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

import torch

from storage.optimizer_state_ssd import _atomic_json_dump, _fsync_directory


RESIDENT_STATE_FORMAT_VERSION = 1


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_block_from_bytes(
    raw_bytes: bytes,
    block_id: int,
    metadata: Dict[str, Any],
    widths: Optional[Dict[str, int]] = None,
) -> Dict[str, Any]:
    """Deserialize and validate exactly the bytes checked by the caller."""
    if widths is None:
        widths = dict(xyz=3, opacity=1, scaling=3, rotation=4,
                      features_dc=3, features_rest=45)
    state = torch.load(io.BytesIO(raw_bytes), map_location="cpu", weights_only=True)
    if not isinstance(state, dict) or int(state.get("block_id", -1)) != block_id:
        raise ValueError(f"Resident snapshot block identity mismatch: {block_id}")
    for key in ("row_count", "step"):
        if int(state.get(key, -1)) != int(metadata[key]):
            raise ValueError(f"Resident snapshot block {block_id} {key} mismatch")
    for moment in ("exp_avg", "exp_avg_sq"):
        tensors = state.get(moment)
        if not isinstance(tensors, dict) or set(tensors) != set(widths):
            raise ValueError(f"Resident snapshot block {block_id} {moment} components mismatch")
        for name, width in widths.items():
            value = tensors[name]
            if (not torch.is_tensor(value) or value.dtype != torch.float32
                    or tuple(value.shape) != (int(metadata["row_count"]), width)):
                raise ValueError(f"Resident snapshot block {block_id} {moment}.{name} shape/dtype mismatch")
    return state


def validate_resident_checkpoint_metadata(
    manifest_path: str | Path,
    *,
    component_widths: Mapping[str, int] | None = None,
    block_size: int | None = None,
    expected_algorithm: str | None = "adam",
) -> dict[str, Any]:
    """Validate manifest metadata and file sizes without reading block payloads."""
    manifest_path = Path(manifest_path).resolve()
    raw_manifest = manifest_path.read_bytes()
    manifest_sha256 = hashlib.sha256(raw_manifest).hexdigest()
    manifest = json.loads(raw_manifest.decode("utf-8"))
    required = {
        "optimizer_state_mode": "resident_blocks",
        "optimizer_state_format_version": RESIDENT_STATE_FORMAT_VERSION,
        "state_format_version": RESIDENT_STATE_FORMAT_VERSION,
        "state_storage": "resident_snapshot",
        "snapshot_scope": "resident_only",
        "state_quantization": "off",
        "optimizer_state_saved": True,
        "adam_moments_saved": True,
    }
    if not isinstance(manifest, dict):
        raise ValueError("Resident optimizer checkpoint manifest must be an object")
    for key, expected in required.items():
        if manifest.get(key) != expected:
            raise ValueError(f"Invalid resident optimizer checkpoint {key}: {manifest.get(key)!r}")
    from strategies.tide_engine.checkpoint_validation import normalize_optimizer_algorithm
    algorithm = normalize_optimizer_algorithm(manifest.get("optimizer_algorithm", ""))
    if expected_algorithm is not None and algorithm != expected_algorithm:
        raise ValueError("Resident optimizer checkpoint algorithm mismatch")
    saved_block_size = int(manifest.get("block_size", 0))
    if saved_block_size <= 0 or (block_size is not None and saved_block_size != int(block_size)):
        raise ValueError("Resident optimizer checkpoint block_size mismatch")
    widths = {str(k): int(v) for k, v in dict(manifest.get("component_widths", {})).items()}
    if not widths or any(width <= 0 for width in widths.values()):
        raise ValueError("Resident optimizer checkpoint has invalid component widths")
    if component_widths is not None and widths != dict(component_widths):
        raise ValueError("Resident optimizer checkpoint component widths mismatch")
    global_step = int(manifest.get("global_optimizer_step", -1))
    if global_step < 0:
        raise ValueError("Resident optimizer checkpoint has invalid global_optimizer_step")
    resident_ids = manifest.get("resident_block_ids")
    if (not isinstance(resident_ids, list)
            or any(type(block) is not int or block < 0 for block in resident_ids)
            or resident_ids != sorted(set(resident_ids))):
        raise ValueError("Resident optimizer checkpoint resident_block_ids must be sorted unique IDs")
    blocks = manifest.get("blocks")
    if not isinstance(blocks, dict) or int(manifest.get("state_block_count", -1)) != len(blocks):
        raise ValueError("Resident optimizer checkpoint state_block_count mismatch")
    normalized = {}
    for key, entry in blocks.items():
        block_id = int(key)
        if str(block_id) != key or block_id not in resident_ids or not isinstance(entry, dict):
            raise ValueError("Resident optimizer checkpoint contains an invalid state block")
        metadata = dict(entry)
        row_count = int(metadata.get("row_count", 0))
        step = int(metadata.get("step", 0))
        if not 0 < row_count <= saved_block_size or not 0 < step <= global_step:
            raise ValueError(f"Resident optimizer checkpoint block {block_id} has invalid row_count/step")
        relative_path = Path(str(metadata.get("path", "")))
        path = (manifest_path.parent / relative_path).resolve()
        if relative_path.is_absolute() or not path.is_relative_to(manifest_path.parent):
            raise ValueError("Resident optimizer checkpoint payload must be inside its snapshot directory")
        if not path.is_file():
            raise FileNotFoundError(path)
        if int(metadata.get("bytes", -1)) != path.stat().st_size:
            raise ValueError(f"Resident optimizer checkpoint block {block_id} size mismatch")
        checksum = str(metadata.get("sha256", ""))
        if len(checksum) != 64 or any(c not in "0123456789abcdef" for c in checksum):
            raise ValueError(f"Resident optimizer checkpoint block {block_id} has invalid checksum metadata")
        metadata["path"] = str(path)
        normalized[key] = metadata
    state_bytes = sum(entry["bytes"] for entry in normalized.values())
    raw_bytes = sum(entry["row_count"] * sum(widths.values()) * 2 * 4
                    for entry in normalized.values())
    if int(manifest.get("optimizer_state_bytes", -1)) != state_bytes:
        raise ValueError("Resident optimizer checkpoint optimizer_state_bytes mismatch")
    if int(manifest.get("optimizer_state_raw_bytes", -1)) != raw_bytes:
        raise ValueError("Resident optimizer checkpoint optimizer_state_raw_bytes mismatch")
    result = dict(manifest, blocks=normalized, component_widths=widths)
    result["manifest"] = str(manifest_path)
    result["optimizer_state_manifest"] = str(manifest_path)
    result["checkpoint_dir"] = str(manifest_path.parent)
    result["optimizer_state_manifest_sha256"] = manifest_sha256
    return result


def iter_verified_resident_blocks(
    manifest_path: str | Path,
    *,
    component_widths: Mapping[str, int] | None = None,
    block_size: int | None = None,
    expected_algorithm: str | None = "adam",
    precheck_fn=None,
):
    """Yield validated blocks, reading and deserializing each payload once."""
    manifest = validate_resident_checkpoint_metadata(
        manifest_path, component_widths=component_widths, block_size=block_size,
        expected_algorithm=expected_algorithm,
    )
    if precheck_fn is not None:
        precheck_fn(manifest)
    for key in sorted(manifest["blocks"], key=int):
        block_id = int(key)
        entry = manifest["blocks"][key]
        raw_bytes = Path(entry["path"]).read_bytes()
        if len(raw_bytes) != entry["bytes"]:
            raise ValueError(f"Resident optimizer checkpoint block {block_id} size mismatch")
        if hashlib.sha256(raw_bytes).hexdigest() != entry["sha256"]:
            raise ValueError(f"Resident optimizer checkpoint block {block_id} checksum mismatch")
        state = _load_block_from_bytes(
            raw_bytes, block_id, entry, manifest["component_widths"],
        )
        del raw_bytes
        yield block_id, entry, state, manifest
        del state


def validate_resident_checkpoint(
    manifest_path: str | Path,
    *,
    component_widths: Mapping[str, int] | None = None,
    block_size: int | None = None,
    expected_algorithm: str | None = "adam",
    verify_payloads: bool = True,
) -> dict[str, Any]:
    """Validate a snapshot, optionally deferring payload reads to its owner rank."""
    if not verify_payloads:
        return validate_resident_checkpoint_metadata(
            manifest_path, component_widths=component_widths, block_size=block_size,
            expected_algorithm=expected_algorithm,
        )

    # Capture metadata even for empty snapshots, without rereading the manifest.
    manifest = None

    def capture_manifest(validated_manifest):
        nonlocal manifest
        manifest = validated_manifest

    for block in iter_verified_resident_blocks(
        manifest_path, component_widths=component_widths, block_size=block_size,
        expected_algorithm=expected_algorithm, precheck_fn=capture_manifest,
    ):
        del block
    return manifest


def write_resident_checkpoint(optimizer, checkpoint_dir: str | Path) -> dict[str, Any]:
    """Write one block at a time, bounding CPU staging to a single GPU slot."""
    root = Path(checkpoint_dir) / "optimizer_state_resident"
    manifest_path = root / "manifest.json"
    if manifest_path.exists():
        # Block filenames are stable inside one immutable snapshot. Reusing a
        # committed directory could otherwise corrupt its old manifest before
        # the replacement manifest is atomically published.
        raise FileExistsError(f"Resident optimizer snapshot already exists: {manifest_path}")
    blocks_dir = root / "blocks"
    blocks_dir.mkdir(parents=True, exist_ok=True)
    entries = {}
    for block_id in sorted(optimizer._resident_blocks):
        slot = optimizer._block_to_slot[block_id]
        if not optimizer._slot_initialized[slot]:
            continue
        state = optimizer._snapshot_slot_state(block_id, slot)
        state["block_id"] = int(block_id)
        path = blocks_dir / f"block_{block_id}.pt"
        temporary = path.with_name(f".{path.name}.tmp")
        torch.save(state, temporary)
        with temporary.open("rb") as handle:
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        entries[str(block_id)] = dict(
            path=f"blocks/{path.name}", bytes=path.stat().st_size,
            sha256=_sha256(path), row_count=state["row_count"], step=state["step"],
        )
    _fsync_directory(blocks_dir)
    manifest = {
        "optimizer_state_mode": "resident_blocks",
        "optimizer_state_format_version": RESIDENT_STATE_FORMAT_VERSION,
        "state_format_version": RESIDENT_STATE_FORMAT_VERSION,
        "optimizer_state_saved": True,
        "adam_moments_saved": True,
        "state_storage": "resident_snapshot",
        "snapshot_scope": "resident_only",
        "state_quantization": "off",
        "optimizer_algorithm": str(getattr(optimizer, "_paper_optimizer_algorithm", "adam")),
        "global_optimizer_step": int(getattr(
            optimizer, "_global_optimizer_step", max(optimizer._slot_steps, default=0)
        )),
        "block_size": optimizer.block_size,
        "component_widths": {name: width for name, _, width, _ in optimizer.COMPONENT_SPECS},
        "resident_block_ids": sorted(optimizer._resident_blocks),
        "state_block_count": len(entries),
        "optimizer_state_bytes": sum(entry["bytes"] for entry in entries.values()),
        "optimizer_state_raw_bytes": sum(
            entry["row_count"] * optimizer.TOTAL_WIDTH * 2 * 4 for entry in entries.values()
        ),
        "blocks": entries,
        "manifest": "manifest.json",
        "optimizer_state_manifest": "manifest.json",
    }
    _atomic_json_dump(manifest, manifest_path)
    return dict(manifest, manifest=str(manifest_path.resolve()),
                optimizer_state_manifest=str(manifest_path.resolve()),
                optimizer_state_manifest_sha256=_sha256(manifest_path))
