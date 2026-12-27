#!/usr/bin/env python3
"""Render Pure SSD checkpoints without materializing the full Gaussian table.

Read-only with respect to the checkpoint and the training cache: it restores
the checkpoint shell, loads only the blocks visible to each test camera from
the checkpoint's own patch files, and renders with the existing gsplat
pipeline.  Outputs (all inside --output_dir):

  metrics_summary.json        mean/median/min/max PSNR, mean SSIM (+LPIPS when available)
  metrics_per_camera.csv      one row per view, committed in configurable batches
  selected_cameras.json       the exact camera protocol (eval index -> dataset frame)
  evaluation_status.json      running / complete / failed / interrupted
  diagnostics/                10 fixed views: render, GT and side-by-side comparison
  console.log, native_eval.log, env.txt
  cache/                      evaluation-owned SSD cache, removed on success

Correctness notes (do not regress):
  * GT arrives as uint8 [0,255] from the raw decoded cache and is divided by
    255 before any metric, exactly like the training loss.
  * active_sh_degree is restored from the checkpoint manifest; the
    PREBUILT/base-reuse bind path does not do it.
  * mean_psnr is the mean of per-image PSNR (psnr_of_mean_mse is secondary).
"""
from __future__ import annotations

import argparse, datetime as _dt, hashlib, json, math, os, shutil, socket, subprocess, sys, time
from contextlib import ExitStack, redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools import eval_protocol as proto
from tools.eval_pipeline import prefetch_one, score_views
from tools.eval_execution import (BatchedResultWriter, camera_windows, launch_workers,
                                  read_camera_rows, validate_diagnostic_indices)


def _load_runtime():
    # Keep --help and the CPU-side evaluation protocol usable without CUDA extensions.
    global utils, OffloadSceneDataset, Scene, load_pure_ssd_checkpoint_manifest
    global TideStorageAdapter, TieredCacheBlockReader, TideGaussianModel
    global calculate_filters, pipeline_forward_one_step, gaussian_window_ssim
    import utils.general_utils as utils
    from scene import OffloadSceneDataset, Scene
    from storage.pure_ssd_checkpoint import load_pure_ssd_checkpoint_manifest
    from storage.tide_storage_adapter import TideStorageAdapter
    from storage.block_reader import TieredCacheBlockReader
    from strategies.tide_engine.gaussian_model import TideGaussianModel
    from strategies.tide_engine.engine import calculate_filters
    from strategies.base_engine import pipeline_forward_one_step
    from utils.loss_utils import ssim as gaussian_window_ssim


# --------------------------------------------------------------------------- #
# small helpers
# --------------------------------------------------------------------------- #
class _Tee:
    """Duplicate a text stream into a file (console.log)."""

    def __init__(self, stream, fh):
        self._stream, self._fh = stream, fh

    def write(self, data):
        self._stream.write(data)
        self._fh.write(data)

    def flush(self):
        self._stream.flush()
        self._fh.flush()

    def isatty(self):
        return self._stream.isatty()

    def fileno(self):
        return self._stream.fileno()


def _now_iso() -> str:
    return _dt.datetime.now().astimezone().isoformat(timespec="seconds")


def _fmt_hms(seconds: float) -> str:
    seconds = max(0, int(seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h:d}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def _write_json_atomic(path: Path, payload: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2))
    os.replace(tmp, path)


def _git_head() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "unknown"


def _move_camera(camera):
    camera.world_view_transform = camera.world_view_transform.cuda(non_blocking=True)
    camera.original_image = camera.original_image_backup.cuda(non_blocking=True)


def _active_slot_rows(manager):
    """Select only current blocks, in the same Gaussian order as a cold load."""
    if not getattr(manager, "_persistent_slot_capacity", 0):
        return None
    slices = [manager.block_to_gpu_slice[block] for block in manager.loaded_blocks]
    if not slices:
        return torch.empty(0, dtype=torch.long, device=manager.device)
    starts = torch.tensor([item.start for item in slices], device=manager.device)
    lengths = torch.tensor([item.stop - item.start for item in slices], device=manager.device)
    lanes = torch.arange(manager.block_size, device=manager.device)
    return (starts[:, None] + lanes)[lanes[None, :] < lengths[:, None]]


def _render_one(camera, model, scene, background, *, reuse_projection=False):
    manager = model.gpu_working_set_manager
    active_rows = _active_slot_rows(manager)
    if active_rows is None:
        xyz, opacity, scaling, rotation = (model.get_xyz, model.get_opacity,
                                           model.get_scaling, model.get_rotation)
    else:
        # Persistent buffers can contain unused slots. Activate only the current
        # rows, preserving sorted block order even when slot assignments change.
        xyz = manager.gpu_xyz.index_select(0, active_rows)
        opacity = model.opacity_activation(manager.gpu_opacity.index_select(0, active_rows))
        scaling = model.scaling_activation(manager.gpu_scaling.index_select(0, active_rows))
        rotation = model.rotation_activation(manager.gpu_rotation.index_select(0, active_rows))
    projection = None
    if reuse_projection:
        (filt, projection), = calculate_filters(
            [camera], xyz, opacity, scaling, rotation, return_projection=True)
    else:
        filters, _, _ = calculate_filters([camera], xyz, opacity, scaling, rotation)
        filt = filters[0]
    if filt.numel() == 0:
        return torch.zeros_like(camera.original_image, dtype=torch.float32)
    xyz = xyz.index_select(0, filt)
    opacity = opacity.index_select(0, filt)
    if projection is None:
        scaling = scaling.index_select(0, filt)
        rotation = rotation.index_select(0, filt)
    else:
        scaling = rotation = None
    if active_rows is None:
        features = model.get_features.index_select(0, filt)
    else:
        feature_rows = active_rows.index_select(0, filt)
        features = torch.cat((manager.gpu_features_dc.index_select(0, feature_rows),
                              manager.gpu_features_rest.index_select(0, feature_rows)), dim=1)
    rendered, _, _ = pipeline_forward_one_step(
        filtered_opacity_gpu=opacity,
        filtered_scaling_gpu=scaling,
        filtered_rotation_gpu=rotation,
        filtered_xyz_gpu=xyz,
        filtered_shs=features,
        camera=camera,
        scene=scene,
        gaussians=model,
        background=background,
        pipe_args=None,
        eval=True, eval_projection=projection,
    )
    return rendered.float().clamp(0.0, 1.0)


def _gt_unit_range(camera) -> torch.Tensor:
    """uint8 [0,255] -> float [0,1]; the training loss does exactly this."""
    img = camera.original_image
    assert img.dtype == torch.uint8, f"expected uint8 raw GT, got {img.dtype}"
    return img.float().div(255.0).clamp(0.0, 1.0)


def _to_uint8_hwc(img: torch.Tensor) -> np.ndarray:
    """[3,H,W] float in [0,1] -> HxWx3 uint8 (plain scaling, no other processing)."""
    return (img.detach().clamp(0, 1).mul(255.0).round().to(torch.uint8)
            .permute(1, 2, 0).contiguous().cpu().numpy())


def _save_diagnostic_images(diag_dir: Path, stem: str, rendered, gt, label_left: str, label_right: str,
                            image_mode="all"):
    from PIL import Image, ImageDraw
    r = Image.fromarray(_to_uint8_hwc(rendered))
    r.save(diag_dir / f"{stem}_render.png")
    if image_mode == "render":
        return
    g = Image.fromarray(_to_uint8_hwc(gt))
    g.save(diag_dir / f"{stem}_gt.png")
    bar = 28
    w, h = r.size
    comp = Image.new("RGB", (2 * w + 8, h + bar), (32, 32, 32))
    comp.paste(r, (0, bar))
    comp.paste(g, (w + 8, bar))
    draw = ImageDraw.Draw(comp)
    draw.text((6, 7), label_left, fill=(255, 255, 255))
    draw.text((w + 14, 7), label_right, fill=(255, 255, 255))
    comp.save(diag_dir / f"{stem}_comparison.png")


# --------------------------------------------------------------------------- #
# LPIPS (optional, never downloads)
# --------------------------------------------------------------------------- #
LPIPS_REQUIREMENTS = (
    "pip package 'lpips' (bundles the learned linear layers) and the torchvision "
    "AlexNet backbone weights present offline at $TORCH_HOME/hub/checkpoints/"
    "alexnet-owt-7be5be79.pth (default TORCH_HOME=~/.cache/torch)"
)


def _probe_lpips():
    """Return (metric_fn or None, reason). Never triggers a download."""
    try:
        import importlib.util as iu
        if iu.find_spec("lpips") is None:
            return None, "python package 'lpips' is not installed"
        torch_home = os.environ.get("TORCH_HOME", os.path.join(os.path.expanduser("~"), ".cache", "torch"))
        weight = Path(torch_home) / "hub" / "checkpoints" / "alexnet-owt-7be5be79.pth"
        if not weight.is_file():
            return None, f"AlexNet backbone weights not found offline at {weight}"
        import lpips  # type: ignore
        net = lpips.LPIPS(net="alex", verbose=False).cuda().eval()
        for p in net.parameters():
            p.requires_grad_(False)

        def metric(render, gt):
            # lpips expects [-1, 1]
            return net(render * 2 - 1, gt * 2 - 1)

        return metric, "lpips alex (offline weights)"
    except Exception as exc:  # pragma: no cover - environment dependent
        return None, f"lpips unavailable: {exc}"


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def _summarize(rows, *, checkpoint, manifest, cameras, camera_hash, lpips_info, timing, sample_mode):
    def col(k):
        vals = []
        for r in rows:
            try:
                v = float(r.get(k))
            except (TypeError, ValueError):
                continue
            if math.isfinite(v):
                vals.append(v)
        return vals

    psnr, ssim_v, lp, mse = col("psnr"), col("ssim"), col("lpips"), col("mse")
    mean_mse = float(np.mean(mse)) if mse else float("nan")
    return {
        "checkpoint": str(checkpoint),
        "checkpoint_iteration": int(manifest.get("checkpoint_iter", manifest.get("iteration", -1))),
        "checkpoint_type": manifest.get("checkpoint_type"),
        "total_points": int(manifest["total_points"]),
        "num_test_cameras": len(rows),
        "camera_sample_mode": sample_mode,
        "camera_protocol_version": proto.PROTOCOL_VERSION,
        "camera_protocol_hash": camera_hash,
        "num_cameras_in_protocol": len(cameras),
        "mean_mse": mean_mse,
        "mean_psnr": float(np.mean(psnr)) if psnr else None,
        "median_psnr": float(np.median(psnr)) if psnr else None,
        "min_psnr": float(np.min(psnr)) if psnr else None,
        "max_psnr": float(np.max(psnr)) if psnr else None,
        "psnr_of_mean_mse": (-10.0 * math.log10(mean_mse)) if mse and mean_mse > 0 else None,
        "num_images_in_mean_psnr": len(psnr),
        "mean_ssim": float(np.mean(ssim_v)) if ssim_v else None,
        "mean_lpips": float(np.mean(lp)) if lp else None,
        "lpips_status": lpips_info,
        "ssim_implementation": "utils.loss_utils.ssim (11x11 gaussian window, sigma 1.5; same as training)",
        "psnr_definition": "mean over views of -10*log10(mean((render-gt)^2)), images in [0,1]",
        "active_sh_degree": int(manifest.get("active_sh_degree", -1)),
        "max_visible_blocks": max((int(r["visible_blocks"]) for r in rows), default=0),
        "evaluation_start_time": timing["start"],
        "evaluation_end_time": timing["end"],
        "evaluation_runtime_seconds": timing["seconds"],
    }


def _diagnostic_indices(ns, total):
    if ns.diagnostic_indices:
        payload = json.loads(Path(ns.diagnostic_indices).read_text())
        indices = payload["eval_indices"] if isinstance(payload, dict) else payload
    else:
        indices = proto.diagnostic_eval_indices(total, ns.diagnostic_views)
    return validate_diagnostic_indices(indices, total)


def _diagnostic_stem(position, camera):
    return f"diag{position:02d}_{camera['image_id'].replace('/', '_')}"


def _diagnostic_kinds(ns):
    return ("render",) if ns.diagnostic_images == "render" else ("render", "gt", "comparison")


def _diagnostic_payload(checkpoint_iteration, camera_hash, cameras, indices, rows, ns):
    by_index = {int(camera["eval_index"]): camera for camera in cameras}
    return {
        "checkpoint_iteration": checkpoint_iteration,
        "camera_protocol_hash": camera_hash,
        "selection": "Explicit global indices" if ns.diagnostic_indices else "Fixed global evaluation indices",
        "views": [{
            "diagnostic_index": position, "eval_index": index,
            "dataset_frame_index": by_index[index]["dataset_frame_index"],
            "image_id": by_index[index]["image_id"],
            "psnr": float(rows[index]["psnr"]), "ssim": float(rows[index]["ssim"]),
            "lpips": float(rows[index]["lpips"]) if rows[index].get("lpips") else None,
            "files": [f"{_diagnostic_stem(position, by_index[index])}_{kind}.png"
                      for kind in _diagnostic_kinds(ns)],
        } for position, index in enumerate(indices)],
    }


def _evaluation_paths(ns):
    checkpoint, out = Path(ns.checkpoint).resolve(), Path(ns.output_dir).resolve()
    cache = Path(ns.ssd_cache_dir).resolve() if ns.ssd_cache_dir else out / "cache"
    training_cache = checkpoint.parent.parent / "cache"
    for path in (out, cache):
        if path == training_cache or training_cache in path.parents:
            raise ValueError(f"evaluation path lies inside the training cache: {path}")
        if path == checkpoint or path in checkpoint.parents or checkpoint in path.parents:
            raise ValueError(f"evaluation path overlaps the checkpoint: {path}")
    return checkpoint, out, cache


def _render_options(ns):
    return {"reuse_projection": getattr(ns, "reuse_projection", False),
            "metric_batch_size": getattr(ns, "metric_batch_size", 1)}


def _check_resume_options(previous, ns):
    for key, value in _render_options(ns).items():
        if previous.get(key, 1 if key == "metric_batch_size" else False) != value:
            raise ValueError(f"cannot resume evaluation with a changed {key}")


def _run_distributed(ns):
    """Each worker owns a contiguous window of the canonical camera list."""
    checkpoint, out, _ = _evaluation_paths(ns)
    out.mkdir(parents=True, exist_ok=True)
    if (out / proto.PER_CAMERA_FILE).exists() and not ns.resume:
        raise RuntimeError(f"refusing to overwrite {out}; use --resume or a new --output_dir")
    arguments_path = Path(ns.args_json).resolve()
    arguments = json.loads(arguments_path.read_text())
    transforms = Path(arguments["source_path"]) / "transforms_test.json"
    cameras = proto.select_test_frames(transforms, ns.max_test_cameras,
                                      ns.camera_sample_mode, ns.camera_sample_start)
    windows = camera_windows(len(cameras), ns.eval_workers)
    if len(windows) > torch.cuda.device_count():
        raise ValueError(f"{len(windows)} evaluation workers need that many visible CUDA devices")
    camera_hash = proto.camera_protocol_hash(cameras)
    diagnostic_indices = _diagnostic_indices(ns, len(cameras))
    manifest = load_pure_ssd_checkpoint_manifest(checkpoint)
    plan = {
        "checkpoint": str(checkpoint),
        "checkpoint_manifest_sha256": hashlib.sha256((checkpoint / proto.CHECKPOINT_MANIFEST).read_bytes()).hexdigest(),
        "arguments_sha256": hashlib.sha256(arguments_path.read_bytes()).hexdigest(),
        "camera_protocol_hash": camera_hash, "worker_count": len(windows),
        "lpips": ns.lpips,
        "windows": windows, "diagnostic_indices": diagnostic_indices, **_render_options(ns),
    }
    plan_path = out / "evaluation_workers.json"
    if ns.resume and not plan_path.exists() and (out / proto.PER_CAMERA_FILE).exists():
        raise ValueError("cannot resume a serial evaluation as parallel workers; use a new output_dir")
    if plan_path.exists():
        previous = json.loads(plan_path.read_text())
        if not ns.resume:
            raise RuntimeError(f"evaluation workers already exist in {out}; use --resume")
        _check_resume_options(previous, ns)
        for field in ("checkpoint", "checkpoint_manifest_sha256", "arguments_sha256",
                      "camera_protocol_hash", "worker_count", "lpips"):
            if previous.get(field) != plan[field]:
                raise ValueError(f"cannot resume evaluation with a changed {field}")
    if (ns.resume and (out / proto.STATUS_FILE).is_file()
            and (out / proto.SUMMARY_FILE).is_file()
            and (out / proto.SELECTED_CAMERAS_FILE).is_file()
            and (out / proto.DIAGNOSTICS_DIR / proto.DIAGNOSTIC_VIEWS_FILE).is_file()):
        previous_status = json.loads((out / proto.STATUS_FILE).read_text())
        previous_selection = json.loads((out / proto.SELECTED_CAMERAS_FILE).read_text())
        complete_previews = all((out / proto.DIAGNOSTICS_DIR /
            f"{_diagnostic_stem(position, cameras[index])}_{kind}.png").is_file()
            for position, index in enumerate(diagnostic_indices) for kind in _diagnostic_kinds(ns))
        if (previous_status.get("status") == "complete" and complete_previews
                and previous_selection.get("diagnostic_eval_indices") == diagnostic_indices):
            read_camera_rows(out / proto.PER_CAMERA_FILE, cameras, complete=True,
                             lpips_required=ns.lpips == "required")
            print(f"[RESUME] complete evaluation already present in {out}")
            return
    _write_json_atomic(plan_path, plan)
    status = {"status": "running", "checkpoint": str(checkpoint),
              "checkpoint_iteration": int(manifest.get("checkpoint_iter", manifest.get("iteration", -1))),
              "expected_views": len(cameras), "completed_views": 0,
              "camera_protocol_hash": camera_hash, "workers": len(windows),
              "start_time": _now_iso(), "end_time": None, "resumed": ns.resume, "error": None}
    _write_json_atomic(out / proto.STATUS_FILE, status)
    started = time.time()
    worker_outputs, commands, logs = [], [], []
    cache_root = Path(ns.ssd_cache_dir).resolve() if ns.ssd_cache_dir else None
    for rank in range(len(windows)):
        worker_out = out / "workers" / f"rank_{rank:04d}"
        worker_outputs.append(worker_out)
        command = [sys.executable, str(Path(__file__).resolve()),
                   "--checkpoint", str(checkpoint), "--args_json", str(arguments_path),
                   "--output_dir", str(worker_out), "--max_test_cameras", str(ns.max_test_cameras),
                   "--camera_sample_mode", ns.camera_sample_mode,
                   "--camera_sample_start", str(ns.camera_sample_start),
                   "--diagnostic_images", ns.diagnostic_images, "--lpips", ns.lpips,
                   "--flush_every", str(ns.flush_every), "--progress_every", str(ns.progress_every),
                   "--metric_batch_size", str(plan["metric_batch_size"]),
                   "--worker_rank", str(rank), "--worker_plan", str(plan_path)]
        if cache_root:
            command += ["--ssd_cache_dir", str(cache_root / f"rank_{rank:04d}")]
        for enabled, flag in ((ns.resume, "--resume"), (ns.keep_cache, "--keep_cache"),
                              (plan["reuse_projection"], "--reuse_projection"),
                              (getattr(ns, "disable_prefetch", False), "--disable_prefetch"),
                              (ns.disable_retention, "--disable_retention")):
            if enabled:
                command.append(flag)
        commands.append(command)
        logs.append(worker_out / "process.log")
    counts = [0] * len(windows)

    def progress():
        for rank, worker_out in enumerate(worker_outputs):
            try:
                worker_status = json.loads((worker_out / proto.STATUS_FILE).read_text())
                counts[rank] = int(worker_status.get("completed_views", 0))
            except (OSError, ValueError):
                continue
        if status["completed_views"] != sum(counts):
            status["completed_views"] = sum(counts)
            _write_json_atomic(out / proto.STATUS_FILE, status)

    try:
        launch_workers(commands, logs, resume=ns.resume, progress=progress)
        rows_by_index, lpips_statuses = {}, []
        working_set_stats = {"views_rendered": 0, "retained_blocks": 0, "cold_blocks": 0, "h2d_bytes": 0}
        for worker_out, (start, stop) in zip(worker_outputs, windows):
            worker_status = json.loads((worker_out / proto.STATUS_FILE).read_text())
            if worker_status.get("status") != "complete":
                raise ValueError(f"incomplete evaluation worker {worker_out}")
            selected = json.loads((worker_out / proto.SELECTED_CAMERAS_FILE).read_text())
            if selected.get("global_camera_protocol_hash") != camera_hash:
                raise ValueError(f"worker camera protocol differs in {worker_out}")
            worker_cameras = selected["cameras"]
            if proto.camera_protocol_hash(worker_cameras) != proto.camera_protocol_hash(cameras[start:stop]):
                raise ValueError(f"worker camera coverage differs in {worker_out}")
            rows_by_index.update(read_camera_rows(worker_out / proto.PER_CAMERA_FILE,
                                                  cameras[start:stop], complete=True,
                                                  lpips_required=ns.lpips == "required"))
            cameras[start:stop] = worker_cameras
            worker_summary = json.loads((worker_out / proto.SUMMARY_FILE).read_text())
            lpips_statuses.append(worker_summary["lpips_status"])
            for field in working_set_stats:
                working_set_stats[field] += int(worker_summary.get("working_set", {}).get(field, 0))
        if len(set(lpips_statuses)) != 1:
            raise ValueError("workers used different LPIPS configurations")
        writer = BatchedResultWriter(out / proto.PER_CAMERA_FILE, initial_rows=rows_by_index)
        writer.close()
        selected_payload = json.loads((worker_outputs[0] / proto.SELECTED_CAMERAS_FILE).read_text())
        for key in ("worker_rank", "worker_count", "global_camera_protocol_hash"):
            selected_payload.pop(key, None)
        selected_payload.update(cameras=cameras, views=len(cameras), camera_protocol_hash=camera_hash,
                                diagnostic_eval_indices=diagnostic_indices)
        _write_json_atomic(out / proto.SELECTED_CAMERAS_FILE, selected_payload)
        diagnostics = out / proto.DIAGNOSTICS_DIR
        diagnostics.mkdir(exist_ok=True)
        for rank, (start, stop) in enumerate(windows):
            for position, index in enumerate(diagnostic_indices):
                if not start <= index < stop:
                    continue
                for kind in _diagnostic_kinds(ns):
                    name = f"{_diagnostic_stem(position, cameras[index])}_{kind}.png"
                    source = worker_outputs[rank] / proto.DIAGNOSTICS_DIR / name
                    target = diagnostics / name
                    temporary = target.with_suffix(target.suffix + ".tmp")
                    if temporary.exists():
                        temporary.unlink()
                    try:
                        os.link(source, temporary)
                    except OSError:
                        shutil.copyfile(source, temporary)
                    os.replace(temporary, target)
                    source.unlink()
        timing = {"start": status["start_time"], "end": _now_iso(), "seconds": round(time.time() - started, 1)}
        rows = [rows_by_index[index] for index in sorted(rows_by_index)]
        summary = _summarize(rows, checkpoint=checkpoint, manifest=manifest, cameras=cameras,
                             camera_hash=camera_hash, lpips_info=lpips_statuses[0], timing=timing,
                             sample_mode=ns.camera_sample_mode)
        summary.update(evaluation_workers=len(windows), retention=not ns.disable_retention,
                       flush_every=ns.flush_every, working_set=working_set_stats, **_render_options(ns),
                       prefetch=not getattr(ns, "disable_prefetch", False),
                       working_set_scope="current worker invocations, including diagnostic rerenders",
                       evaluation_runtime_scope="parent launch through merged outputs")
        _write_json_atomic(out / proto.SUMMARY_FILE, summary)
        _write_json_atomic(diagnostics / proto.DIAGNOSTIC_VIEWS_FILE,
                           _diagnostic_payload(status["checkpoint_iteration"], camera_hash, cameras,
                                               diagnostic_indices, rows_by_index, ns))
        status.update(status="complete", completed_views=len(rows), end_time=timing["end"])
        _write_json_atomic(out / proto.STATUS_FILE, status)
        print(json.dumps(summary, indent=2))
    except BaseException as error:
        status.update(status="interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
                      error=f"{type(error).__name__}: {error}", end_time=_now_iso())
        _write_json_atomic(out / proto.STATUS_FILE, status)
        raise


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--args_json", required=True)
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--max_test_cameras", type=int, default=proto.FULL_VIEWS,
                    help="number of selected views; -1 evaluates every test camera")
    ap.add_argument("--camera_sample_mode", choices=["linspace", "contiguous", "window"], default="linspace")
    ap.add_argument("--camera_sample_start", type=int, default=0)
    ap.add_argument("--ssd_cache_dir", default="", help="default: <output_dir>/cache (evaluation-owned)")
    ap.add_argument("--diagnostic_views", type=int, default=proto.DEFAULT_DIAGNOSTIC_VIEWS)
    ap.add_argument("--lpips", choices=["auto", "off", "required"], default="auto")
    ap.add_argument("--resume", action="store_true",
                    help="continue a partial evaluation already present in --output_dir")
    ap.add_argument("--keep_cache", action="store_true")
    ap.add_argument("--progress_every", type=int, default=20, help="plain-text progress line interval")
    ap.add_argument("--eval_workers", type=int, default=1, help="one process per visible GPU, partitioned by camera")
    ap.add_argument("--flush_every", type=int, default=32, help="commit CSV rows and status after this many new views")
    ap.add_argument("--metric_batch_size", type=int, default=1, help="views per SSIM/LPIPS call per GPU")
    ap.add_argument("--reuse_projection", action="store_true", help="reuse packed visibility projections for rendering")
    ap.add_argument("--disable_prefetch", action="store_true", help="disable one-view image and block lookahead")
    ap.add_argument("--disable_retention", action="store_true", help="reload all visible blocks for each camera")
    ap.add_argument("--diagnostic_images", choices=("all", "render"), default="all",
                    help="save render only, or render/GT/comparison for each diagnostic view")
    ap.add_argument("--diagnostic_indices", help="JSON eval_indices list, or an object containing eval_indices")
    ap.add_argument("--worker_rank", type=int, help=argparse.SUPPRESS)
    ap.add_argument("--worker_plan", help=argparse.SUPPRESS)
    ns = ap.parse_args()
    if min(ns.eval_workers, ns.flush_every, ns.metric_batch_size) < 1:
        ap.error("eval_workers, flush_every and metric_batch_size must be positive")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    if ns.worker_rank is not None:
        torch.cuda.set_device(ns.worker_rank)
    _load_runtime()
    if ns.eval_workers > 1 and ns.worker_rank is None:
        return _run_distributed(ns)
    return _run_single(ns)


def _shutdown_storage(storage):
    try:
        storage.shutdown(compact_storage=False)
    except Exception as exc:
        print(f"[WARN] storage shutdown: {exc}")


def _run_single(ns):
    cp, out, cache_dir = _evaluation_paths(ns)
    out.mkdir(parents=True, exist_ok=True)
    per_camera_path = out / proto.PER_CAMERA_FILE
    if per_camera_path.exists() and not ns.resume:
        raise RuntimeError(f"refusing to overwrite existing results in {out}; use --resume or a new --output_dir")
    lifecycle = {}
    try:
        with ExitStack() as resources:
            # Restore the caller's streams even when initialization fails.
            console = resources.enter_context((out / proto.CONSOLE_LOG).open("a", encoding="utf-8"))
            real_stderr = sys.stderr
            resources.enter_context(redirect_stdout(_Tee(sys.stdout, console)))
            resources.enter_context(redirect_stderr(_Tee(sys.stderr, console)))
            return _run_single_evaluation(ns, cp, out, cache_dir, real_stderr, resources, lifecycle)
    except BaseException as error:
        if "status" in lifecycle:
            status = lifecycle["status"]
            status.update(status="interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
                          error=f"{type(error).__name__}: {error}", end_time=_now_iso())
            if "writer" in lifecycle:
                status["completed_views"] = lifecycle["writer"].committed
            _write_json_atomic(out / proto.STATUS_FILE, status)
        raise


def _run_single_evaluation(ns, cp, out, cache_dir, real_stderr, resources, lifecycle):
    cache_dir.mkdir(parents=True, exist_ok=True)
    per_camera_path = out / proto.PER_CAMERA_FILE

    manifest = load_pure_ssd_checkpoint_manifest(cp)
    ckpt_iter = int(manifest.get("checkpoint_iter", manifest.get("iteration", -1)))
    args = SimpleNamespace(**json.loads(Path(ns.args_json).read_text()))
    worker_plan = None
    if ns.worker_rank is not None:
        if not ns.worker_plan:
            raise ValueError("worker_rank requires worker_plan")
        worker_plan = json.loads(Path(ns.worker_plan).read_text())
        if not 0 <= ns.worker_rank < worker_plan["worker_count"]:
            raise ValueError("worker rank is outside the evaluation plan")
        if (worker_plan["checkpoint"] != str(cp)
                or worker_plan["checkpoint_manifest_sha256"] != hashlib.sha256((cp / proto.CHECKPOINT_MANIFEST).read_bytes()).hexdigest()
                or worker_plan["arguments_sha256"] != hashlib.sha256(Path(ns.args_json).read_bytes()).hexdigest()):
            raise ValueError("worker checkpoint or arguments differ from the evaluation plan")
        args.gpu = ns.worker_rank
    args.model_path = str(out)
    args.log_folder = args.model_path
    args.eval = True
    args.num_train_cameras = 0
    args.num_test_cameras = int(ns.max_test_cameras) if ns.max_test_cameras > 0 else -1
    args.debug_max_train_cameras = 0
    args.debug_max_test_cameras = int(ns.max_test_cameras)
    args.debug_camera_sample_mode = ns.camera_sample_mode
    args.debug_camera_sample_start = int(ns.camera_sample_start)
    args.decode_dataset_path = getattr(args, "decode_dataset_path", "")
    args.dataset_cache_and_stream_mode = "load_from_disk_on_demand"
    args.pure_ssd_offload = True
    args.pure_ssd_init_backend = "streaming"
    args.pure_ssd_prebuilt_manifest = ""
    args.start_checkpoint = ""
    args._pure_ssd_resume_manifest = manifest
    args.paper_debug_logging = False
    args.tide_debug_logging = False
    args.paper_block_reader_backend = "tiered_cache"
    args.paper_free_unified_params = True
    args.paper_optimizer_backend = "gpu_resident"
    args.paper_optimizer_state_mode = "resident_blocks"
    args.paper_optimizer_deferred_mode = "off"
    resident_capacity = int(getattr(args, "paper_resident_capacity_blocks", 2048))
    if resident_capacity != -1 and resident_capacity <= 0:
        raise ValueError(f"resident capacity must be -1 or positive, got {resident_capacity}")
    args.paper_resident_capacity_blocks = resident_capacity
    args.gaussian_block_size = int(manifest["block_size"])
    args.ssd_cache_dir = str(cache_dir)
    args.use_ssd_offload = True
    args.clm_offload = True
    args.naive_offload = False
    args.no_offload = False
    args.quiet = True
    # This branch's TideGaussianModel/Scene read their args through utils.get_args()
    # rather than taking an explicit `args` parameter, so the schedule cache has to be
    # disabled here: evaluation must not write into the training run's cache directory.
    args.pure_ssd_disable_schedule_cache = True

    start_wall = time.time()
    start_iso = _now_iso()
    (out / "env.txt").write_text(
        f"start={start_iso}\nhost={socket.gethostname()}\nslurm_job_id={os.environ.get('SLURM_JOB_ID', '')}\n"
        f"cuda_visible_devices={os.environ.get('CUDA_VISIBLE_DEVICES', '')}\ngit_head={_git_head()}\n"
        f"python={sys.executable}\ntorch={torch.__version__}\ncheckpoint={cp}\ncheckpoint_iteration={ckpt_iter}\n"
        f"views={ns.max_test_cameras}\ncamera_sample_mode={ns.camera_sample_mode}\ncache_dir={cache_dir}\n"
        f"paper_resident_capacity_blocks={resident_capacity}\n"
        f"paper_resident_selection_policy={getattr(args, 'paper_resident_selection_policy', 'passthrough_active_set')}\n"
        f"resume={ns.resume}\nargv={' '.join(sys.argv)}\n")

    log = resources.enter_context((out / "native_eval.log").open("a", encoding="utf-8"))
    utils.set_args(args); utils.set_log_file(log)
    torch.cuda.set_device(args.gpu)

    # Only the single-GPU model constructor gets a positive placeholder. Restore
    # the original capacity before Scene/storage setup and provenance reporting.
    args.paper_resident_capacity_blocks = 1 if resident_capacity == -1 else resident_capacity
    try:
        model = TideGaussianModel(sh_degree=int(args.sh_degree), only_for_rendering=True)
    finally:
        args.paper_resident_capacity_blocks = resident_capacity
    scene = Scene(args, model, shuffle=False, only_for_rendering=True)
    test_infos = scene.getTestCamerasInfo()
    if args.debug_max_test_cameras > 0:
        test_infos = test_infos[:args.debug_max_test_cameras]
    if ns.max_test_cameras > 0 and ns.camera_sample_mode == "linspace" and len(test_infos) > ns.max_test_cameras:
        ids = np.linspace(0, len(test_infos) - 1, ns.max_test_cameras, dtype=int)
        test_infos = [test_infos[int(i)] for i in ids]

    # ---- camera protocol audit: recompute the selection from transforms_test.json
    # with the reader's own formula and verify it matches what the Scene loaded.
    transforms_test = Path(args.source_path) / "transforms_test.json"
    cameras = proto.select_test_frames(transforms_test, ns.max_test_cameras,
                                       ns.camera_sample_mode, ns.camera_sample_start)
    if len(cameras) != len(test_infos):
        raise RuntimeError(f"camera protocol mismatch: expected {len(cameras)} cameras, Scene loaded {len(test_infos)}")
    for c, info in zip(cameras, test_infos):
        key = getattr(info, "image_cache_key", None) or info.image_name
        if key != c["image_id"] or os.path.basename(c["file"]) != info.image_name:
            raise RuntimeError(f"camera protocol mismatch at eval_index {c['eval_index']}: "
                               f"protocol {c['image_id']} vs loaded {key}")
        c["source_image_path"] = str(info.image_path)
        c["dataset_uid"] = int(info.uid)
    camera_hash = proto.camera_protocol_hash(cameras)
    global_camera_hash = camera_hash
    all_diag_indices = _diagnostic_indices(ns, len(cameras))
    if worker_plan:
        if camera_hash != worker_plan["camera_protocol_hash"]:
            raise ValueError("worker camera selection differs from the evaluation plan")
        start, stop = worker_plan["windows"][ns.worker_rank]
        cameras, test_infos = cameras[start:stop], test_infos[start:stop]
        all_diag_indices = worker_plan["diagnostic_indices"]
        camera_hash = proto.camera_protocol_hash(cameras)
    cameras_by_index = {int(camera["eval_index"]): camera for camera in cameras}
    local_indices = {int(camera["eval_index"]): local for local, camera in enumerate(cameras)}
    diag_positions = {index: position for position, index in enumerate(all_diag_indices)}
    diag_indices = [index for index in all_diag_indices if index in cameras_by_index]
    selected_payload = {
        "protocol_version": proto.PROTOCOL_VERSION,
        "transforms_test": str(transforms_test),
        "num_test_frames_in_dataset": None,
        "views": len(cameras),
        "camera_sample_mode": ns.camera_sample_mode,
        "camera_sample_start": int(ns.camera_sample_start),
        "camera_protocol_hash": camera_hash,
        "diagnostic_eval_indices": diag_indices,
        "cameras": cameras,
        "checkpoint_manifest_sha256": hashlib.sha256((cp / proto.CHECKPOINT_MANIFEST).read_bytes()).hexdigest(),
        "arguments_sha256": hashlib.sha256(Path(ns.args_json).read_bytes()).hexdigest(),
        "checkpoint": str(cp), "lpips": ns.lpips, **_render_options(ns),
    }
    if worker_plan:
        selected_payload.update(global_camera_protocol_hash=global_camera_hash,
                                worker_rank=ns.worker_rank, worker_count=worker_plan["worker_count"])
    with open(transforms_test, "r", encoding="utf-8") as f:
        selected_payload["num_test_frames_in_dataset"] = len(json.load(f)["frames"])
    existing_sel = out / proto.SELECTED_CAMERAS_FILE
    if ns.resume and existing_sel.is_file():
        prev = json.loads(existing_sel.read_text())
        _check_resume_options(prev, ns)
        if prev.get("camera_protocol_hash") != camera_hash:
            raise RuntimeError("cannot resume: existing selected_cameras.json uses a different camera protocol")
        for field in ("checkpoint", "checkpoint_manifest_sha256", "arguments_sha256", "lpips"):
            if prev.get(field) not in (None, selected_payload[field]):
                raise ValueError(f"cannot resume evaluation with a changed {field}")
    _write_json_atomic(existing_sel, selected_payload)

    # ---- resume bookkeeping
    done_rows = read_camera_rows(per_camera_path, cameras, lpips_required=ns.lpips == "required") if ns.resume else {}
    if done_rows:
        print(f"[RESUME] {len(done_rows)}/{len(cameras)} views already evaluated in {out}; continuing")

    status = {
        "status": "running", "checkpoint": str(cp), "checkpoint_iteration": ckpt_iter,
        "expected_views": len(cameras), "completed_views": len(done_rows),
        "camera_protocol_hash": camera_hash, "start_time": start_iso, "end_time": None,
        "resumed": bool(done_rows), "error": None,
    }
    status_path = out / proto.STATUS_FILE
    lifecycle["status"] = status
    _write_json_atomic(status_path, status)

    # ---- storage (evaluation-owned cache; checkpoint patches are read in place)
    # On this branch the adapter takes its configuration as keyword arguments rather
    # than a StorageConfig object, and it rejects any execution_mode other than "paper".
    storage = TideStorageAdapter(
        gaussians=model,
        cameras=test_infos,
        storage_dir=str(cache_dir),
        block_size=int(args.gaussian_block_size),
        max_ram_gb=float(getattr(args, "max_ram_gb", 16.0)),
        num_clusters=1,
        use_6plane=True,
        skip_camera_clustering=True,
        execution_mode="paper",
        storage_mode="append",
        max_patch_files=32,
        max_patch_gb=64.0,
    )
    storage_resources = resources.enter_context(ExitStack())
    storage_resources.callback(_shutdown_storage, storage)
    model._block_reader = TieredCacheBlockReader(
        cache_manager=storage.cache, total_gaussians=int(manifest["total_points"]),
        block_size=int(manifest["block_size"]), before_read=storage.wait_for_cache_blocks,
        filter_hint=storage.filter_cache_prefetch_candidates,
    )
    # The PREBUILT/base-reuse bind path does not restore the trained SH degree;
    # render with the degree recorded in the checkpoint manifest.
    model.active_sh_degree = int(manifest.get("active_sh_degree", model.max_sh_degree))
    print(f"[EVAL] checkpoint {ckpt_iter} | views {len(cameras)} ({ns.camera_sample_mode}) | "
          f"active_sh_degree {model.active_sh_degree} | protocol {camera_hash[:19]}... | diag {diag_indices}")

    lpips_fn, lpips_info = (None, "disabled by --lpips off")
    if ns.lpips != "off":
        lpips_fn, lpips_info = _probe_lpips()
        if lpips_fn is None:
            msg = f"[INFO] LPIPS disabled: {lpips_info}. Requires: {LPIPS_REQUIREMENTS}"
            if ns.lpips == "required":
                raise RuntimeError(msg)
            print(msg)
    dataset = OffloadSceneDataset(test_infos)
    background = torch.ones(3, device="cuda") if args.white_background else None

    diag_dir = out / proto.DIAGNOSTICS_DIR
    diag_dir.mkdir(exist_ok=True)
    diag_set = set(diag_indices)

    writer = BatchedResultWriter(per_camera_path, flush_every=ns.flush_every,
                                 initial_rows=done_rows if ns.resume else None)
    lifecycle["writer"] = writer
    resources.callback(writer.close)

    rows_by_index = {int(k): dict(v) for k, v in done_rows.items()}
    todo = [index for index in cameras_by_index if index not in rows_by_index]
    # Diagnostic views whose images are missing are re-rendered even when their
    # metrics row already exists (render is deterministic; the row is kept).
    redo_diag = [index for index in diag_indices if index in rows_by_index and any(
        not (diag_dir / f"{_diagnostic_stem(diag_positions[index], cameras_by_index[index])}_{kind}.png").exists()
        for kind in _diagnostic_kinds(ns))]
    order = sorted(set(todo) | set(redo_diag))

    from tqdm import tqdm
    run_psnr, run_ssim, run_lp = [], [], []
    for r in rows_by_index.values():
        run_psnr.append(float(r["psnr"])); run_ssim.append(float(r["ssim"]))
        if r.get("lpips") not in (None, "", "nan"):
            run_lp.append(float(r["lpips"]))
    bar = tqdm(total=len(cameras), initial=len(rows_by_index), desc=f"ckpt {ckpt_iter}", file=real_stderr,
               dynamic_ncols=True, mininterval=1.0, unit="view")
    t_loop = time.time()
    n_new = 0
    working_set_stats = {"views_rendered": 0, "retained_blocks": 0, "cold_blocks": 0, "h2d_bytes": 0}

    prefetch = not getattr(ns, "disable_prefetch", False)

    def render_views(camera_stream):
        next_blocks = None
        for position, (i, camera) in enumerate(zip(order, camera_stream)):
            _move_camera(camera)
            block_ids = next_blocks if next_blocks is not None else storage.get_visible_blocks(local_indices[i])
            _, load_stats = model.gpu_working_set_manager.load_visible_blocks_with_retention(
                block_ids, block_reader=model._block_reader,
                enable_retention=not ns.disable_retention, allow_gpu_hotspots=not ns.disable_retention,
            )
            if load_stats.get("ready_event") is not None:
                torch.cuda.current_stream().wait_event(load_stats["ready_event"])
            if "h2d_bytes" not in load_stats:
                # The older cold-load path does not expose byte counts.
                load_stats["h2d_bytes"] = int(model.gpu_working_set_manager.gpu_xyz.shape[0]) * 59 * 4
            working_set_stats["views_rendered"] += 1
            for field, source in (("retained_blocks", "data_reused_count"),
                                  ("cold_blocks", "cold_count"), ("h2d_bytes", "h2d_bytes")):
                working_set_stats[field] += int(load_stats.get(source, 0))
            if prefetch and position + 1 < len(order):
                # Only hint the CPU cache. GPU slot replacement must remain
                # ordered with respect to the current view's render.
                next_blocks = storage.get_visible_blocks(local_indices[order[position + 1]])
                resident = set(block_ids) if not ns.disable_retention else set()
                missing = [block for block in next_blocks if block not in resident]
                if missing:
                    model._block_reader.hint_future(missing)
            rendered = _render_one(camera, model, scene, background,
                                   reuse_projection=selected_payload["reuse_projection"])
            gt = _gt_unit_range(camera)
            camera.original_image = None
            yield (i, len(block_ids)), rendered, gt

    try:
        indices = (local_indices[i] for i in order)
        with torch.no_grad(), prefetch_one(indices, dataset.__getitem__, enabled=prefetch) as stream:
            scored = score_views(render_views(stream), selected_payload["metric_batch_size"],
                                 gaussian_window_ssim, lpips_fn)
            for (i, visible_count), rendered, gt, mse, ssim_val, lp_val in scored:
                psnr = float("inf") if mse == 0 else -10.0 * math.log10(mse)
                cam = cameras_by_index[i]
                if i in diag_set:
                    stem = _diagnostic_stem(diag_positions[i], cam)
                    _save_diagnostic_images(
                        diag_dir, stem, rendered, gt,
                        f"Render | iter {ckpt_iter} | eval {i} | PSNR {psnr:.2f} dB | SSIM {ssim_val:.3f}",
                        f"Ground truth | frame {cam['dataset_frame_index']} | {cam['image_id']}",
                        image_mode=ns.diagnostic_images)
                if i not in rows_by_index:
                    row = {"eval_index": i, "dataset_frame_index": cam["dataset_frame_index"],
                           "image_id": cam["image_id"], "image_name": cam["image_name"],
                           "mse": f"{mse:.8g}", "psnr": f"{psnr:.6f}", "ssim": f"{ssim_val:.6f}",
                           "lpips": "" if lp_val is None else f"{lp_val:.6f}",
                           "visible_blocks": visible_count}
                    committed = writer.add(row)
                    rows_by_index[i] = row
                    run_psnr.append(psnr); run_ssim.append(ssim_val)
                    if lp_val is not None:
                        run_lp.append(lp_val)
                    n_new += 1
                    if committed:
                        status["completed_views"] = writer.committed
                        _write_json_atomic(status_path, status)
                bar.update(0 if i in done_rows else 1)
                post = {"PSNR": f"{np.mean(run_psnr):.2f}", "SSIM": f"{np.mean(run_ssim):.3f}"}
                if run_lp:
                    post["LPIPS"] = f"{np.mean(run_lp):.3f}"
                bar.set_postfix(post, refresh=False)
                done = len(rows_by_index)
                if n_new and (n_new % max(1, ns.progress_every) == 0 or done == len(cameras)):
                    el = time.time() - t_loop
                    rate = el / max(1, n_new)
                    eta = rate * (len(cameras) - done)
                    print(f"[PROGRESS] ckpt {ckpt_iter} | {done}/{len(cameras)} | {100.0 * done / len(cameras):.0f}% | "
                          f"PSNR {np.mean(run_psnr):.2f} | SSIM {np.mean(run_ssim):.3f}"
                          + (f" | LPIPS {np.mean(run_lp):.3f}" if run_lp else "")
                          + f" | elapsed {_fmt_hms(el)} | ETA {_fmt_hms(eta)}", flush=True)
    finally:
        bar.close()
        writer.close()

    storage_resources.close()
    rows = [rows_by_index[i] for i in sorted(rows_by_index)]
    end_wall = time.time()
    timing = {"start": start_iso, "end": _now_iso(), "seconds": round(end_wall - start_wall, 1)}
    summary = _summarize(rows, checkpoint=cp, manifest=manifest, cameras=cameras, camera_hash=camera_hash,
                         lpips_info=lpips_info, timing=timing, sample_mode=ns.camera_sample_mode)
    summary.update(evaluation_workers=1, retention=not ns.disable_retention,
                   flush_every=ns.flush_every, working_set=working_set_stats, **_render_options(ns),
                   prefetch=prefetch,
                   working_set_scope="current invocation, including diagnostic rerenders")
    _write_json_atomic(out / proto.SUMMARY_FILE, summary)
    diag_payload = _diagnostic_payload(ckpt_iter, camera_hash, cameras, diag_indices, rows_by_index, ns)
    for view in diag_payload["views"]:
        view["diagnostic_index"] = diag_positions[view["eval_index"]]
        camera = cameras_by_index[view["eval_index"]]
        view["files"] = [f"{_diagnostic_stem(diag_positions[view['eval_index']], camera)}_{kind}.png"
                         for kind in _diagnostic_kinds(ns)]
    _write_json_atomic(diag_dir / proto.DIAGNOSTIC_VIEWS_FILE, diag_payload)
    print(json.dumps({k: summary[k] for k in ("checkpoint_iteration", "num_test_cameras", "mean_psnr", "median_psnr",
                                                 "min_psnr", "max_psnr", "mean_ssim", "mean_lpips",
                                                 "evaluation_runtime_seconds")}, indent=2))

    if not ns.keep_cache:
        # Only the evaluation-owned cache is removed: it must live inside output_dir.
        if cache_dir.exists() and out in cache_dir.parents:
            shutil.rmtree(cache_dir, ignore_errors=True)
        else:
            print(f"[INFO] cache {cache_dir} is outside {out}; left in place")
    status.update(status="complete", completed_views=writer.committed, end_time=_now_iso())
    _write_json_atomic(status_path, status)


if __name__ == "__main__":
    main()
