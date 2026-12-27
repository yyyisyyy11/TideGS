"""CPU regressions for parallel evaluation, recovery and persistent-slot rendering."""
import csv
from contextlib import contextmanager, ExitStack
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np
import torch

from tools import eval_execution as execution
from tools import eval_protocol as proto
from tools import evaluate_pure_ssd_native as evaluator


def _json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def _row(camera, psnr=None):
    index = camera["eval_index"]
    return {key: camera[key] for key in ("eval_index", "dataset_frame_index", "image_id", "image_name")} | {
        "mse": 0.01, "psnr": index + 1 if psnr is None else psnr,
        "ssim": 0.8, "lpips": "", "visible_blocks": 2,
    }


def _fixture(root, total=10, workers=3):
    checkpoint = root / "checkpoints" / "100"
    manifest = {"checkpoint_iter": 100, "total_points": 40, "block_size": 4, "active_sh_degree": 3}
    _json(checkpoint / proto.CHECKPOINT_MANIFEST, manifest)
    source = root / "source"
    _json(source / "transforms_test.json", {"frames": [{"file_name": f"block/{i}.png"} for i in range(total)]})
    args_path = root / "args.json"
    _json(args_path, {"source_path": str(source), "gpu": 0, "sh_degree": 3, "white_background": False})
    cameras = proto.select_test_frames(source / "transforms_test.json", -1)
    ns = SimpleNamespace(checkpoint=str(checkpoint), output_dir=str(root / "evaluation"),
                         args_json=str(args_path), ssd_cache_dir="", resume=False,
                         max_test_cameras=-1, eval_workers=workers, camera_sample_mode="linspace",
                         camera_sample_start=0, diagnostic_views=0, diagnostic_indices=None,
                         diagnostic_images="render", lpips="off", flush_every=3, progress_every=20,
                         keep_cache=False, disable_retention=False, worker_rank=None, worker_plan=None)
    return ns, manifest, cameras


class ExecutionHelpersTest(unittest.TestCase):
    def test_balanced_contiguous_windows_cover_every_camera_once(self):
        for total, workers in ((9066, 4), (10, 3), (2, 4), (1, 1)):
            with self.subTest(total=total, workers=workers):
                windows = execution.camera_windows(total, workers)
                indices = [i for start, stop in windows for i in range(start, stop)]
                self.assertEqual(indices, list(range(total)))
                sizes = [stop - start for start, stop in windows]
                self.assertLessEqual(max(sizes) - min(sizes), 1)
                self.assertEqual(len(windows), min(total, workers))
        self.assertEqual([b - a for a, b in execution.camera_windows(9066, 4)], [2267, 2267, 2266, 2266])
        for total, workers in ((0, 4), (5, 0)):
            with self.assertRaises(ValueError):
                execution.camera_windows(total, workers)

    def test_diagnostic_indices_reject_duplicates_and_out_of_range(self):
        self.assertEqual(execution.validate_diagnostic_indices([5, 1], 6), [5, 1])
        for indices in ([1, 1], [-1], [6]):
            with self.assertRaises(ValueError):
                execution.validate_diagnostic_indices(indices, 6)

    def test_batch_commit_and_close_flush_tail(self):
        with tempfile.TemporaryDirectory() as directory:
            ns, _, cameras = _fixture(Path(directory), total=4)
            path = Path(directory) / "rows.csv"
            writer = execution.BatchedResultWriter(path, flush_every=3)
            self.assertFalse(writer.add(_row(cameras[0])))
            self.assertFalse(writer.add(_row(cameras[1])))
            self.assertEqual(execution.read_camera_rows(path, cameras), {})
            self.assertTrue(writer.add(_row(cameras[2])))
            self.assertEqual(writer.committed, 3)
            writer.add(_row(cameras[3]))
            writer.close()
            writer.close()
            self.assertEqual(len(execution.read_camera_rows(path, cameras, complete=True)), 4)

    def test_resume_rewrites_duplicates_and_truncated_tail(self):
        with tempfile.TemporaryDirectory() as directory:
            _, _, cameras = _fixture(Path(directory), total=3)
            path = Path(directory) / "rows.csv"
            writer = execution.BatchedResultWriter(path)
            writer.add(_row(cameras[0])); writer.add(_row(cameras[0])); writer.close()
            with path.open("a") as stream:
                stream.write("1,1,test/block/1.png,1.png,0.01,")
            with self.assertRaises(ValueError):
                execution.read_camera_rows(path, cameras, complete=True)
            initial = execution.read_camera_rows(path, cameras)
            self.assertEqual(set(initial), {0})
            writer = execution.BatchedResultWriter(path, initial_rows=initial)
            writer.add(_row(cameras[1])); writer.add(_row(cameras[2])); writer.close()
            rows = execution.read_camera_rows(path, cameras, complete=True)
            self.assertEqual(sorted(rows), [0, 1, 2])
            self.assertEqual(len(path.read_text().splitlines()), 4)

    def test_invalid_metrics_and_camera_identity_are_not_trusted(self):
        with tempfile.TemporaryDirectory() as directory:
            _, _, cameras = _fixture(Path(directory), total=1)
            path = Path(directory) / "rows.csv"
            for change in ({"psnr": "nan"}, {"visible_blocks": ""}, {"lpips": "nan"}):
                writer = execution.BatchedResultWriter(path, initial_rows={})
                writer.add(_row(cameras[0]) | change); writer.close()
                self.assertEqual(execution.read_camera_rows(path, cameras), {})
                with self.assertRaises(ValueError):
                    execution.read_camera_rows(path, cameras, complete=True)
            for change in ({"eval_index": 7}, {"dataset_frame_index": 9}, {"image_id": "wrong"}):
                writer = execution.BatchedResultWriter(path, initial_rows={})
                writer.add(_row(cameras[0]) | change); writer.close()
                with self.assertRaisesRegex(ValueError, "identity"):
                    execution.read_camera_rows(path, cameras)

    def test_required_lpips_and_perfect_render(self):
        with tempfile.TemporaryDirectory() as directory:
            _, _, cameras = _fixture(Path(directory), total=1)
            path = Path(directory) / "rows.csv"
            writer = execution.BatchedResultWriter(path)
            writer.add(_row(cameras[0]) | {"mse": 0, "psnr": "inf"}); writer.close()
            self.assertEqual(len(execution.read_camera_rows(path, cameras, complete=True)), 1)
            with self.assertRaises(ValueError):
                execution.read_camera_rows(path, cameras, complete=True, lpips_required=True)

    def test_failed_worker_terminates_other_workers(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            marker = root / "started"
            sleeper = [sys.executable, "-c",
                       "import pathlib,time; pathlib.Path(__import__('sys').argv[1]).touch(); time.sleep(30)", str(marker)]
            failure = [sys.executable, "-c",
                       "import pathlib,sys,time\nfor _ in range(200):\n"
                       " if pathlib.Path(sys.argv[1]).exists(): break\n time.sleep(.01)\nsys.exit(7)", str(marker)]
            real_popen = subprocess.Popen
            with mock.patch.object(execution.subprocess, "Popen", wraps=real_popen) as popen:
                processes = []
                # Capture the actual process handles, not mock return-value placeholders.
                popen.side_effect = lambda *a, **kw: processes.append(real_popen(*a, **kw)) or processes[-1]
                with self.assertRaisesRegex(RuntimeError, "worker 1 failed"):
                    execution.launch_workers([sleeper, failure], [root / "0.log", root / "1.log"])
            self.assertTrue(marker.exists())
            self.assertTrue(all(process.poll() is not None for process in processes))

    def test_successful_workers_and_progress(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            progress = mock.Mock()
            execution.launch_workers([[sys.executable, "-c", "import time; time.sleep(.15)"]],
                                     [root / "0.log"], progress=progress)
            self.assertGreaterEqual(progress.call_count, 1)


class ParallelEvaluationTest(unittest.TestCase):
    def _fake_workers(self, ns, cameras, psnr_values=None, partial=False):
        def launch(commands, log_paths, *, resume=False, progress=None):
            plan = json.loads(Path(commands[0][commands[0].index("--worker_plan") + 1]).read_text())
            for rank, command in enumerate(commands):
                output = Path(command[command.index("--output_dir") + 1])
                output.mkdir(parents=True, exist_ok=True)
                start, stop = plan["windows"][rank]
                existing = execution.read_camera_rows(output / proto.PER_CAMERA_FILE, cameras[start:stop]) if resume else {}
                writer = execution.BatchedResultWriter(output / proto.PER_CAMERA_FILE, initial_rows=existing)
                for camera in cameras[start:stop]:
                    if camera["eval_index"] not in existing:
                        psnr = psnr_values[camera["eval_index"]] if psnr_values else None
                        writer.add(_row(camera, psnr))
                    if partial and rank == 1:
                        break
                writer.close()
                _json(output / proto.SELECTED_CAMERAS_FILE, {
                    "cameras": cameras[start:stop], "global_camera_protocol_hash": plan["camera_protocol_hash"],
                    "worker_rank": rank, "worker_count": len(commands),
                })
                _json(output / proto.STATUS_FILE, {"status": "complete", "completed_views": writer.committed})
                _json(output / proto.SUMMARY_FILE, {"lpips_status": "disabled", "mean_psnr": -999,
                                                   "working_set": {"retained_blocks": rank + 1}})
                for position, index in enumerate(plan["diagnostic_indices"]):
                    if start <= index < stop:
                        for kind in evaluator._diagnostic_kinds(ns):
                            target = output / proto.DIAGNOSTICS_DIR / f"{evaluator._diagnostic_stem(position, cameras[index])}_{kind}.png"
                            target.parent.mkdir(exist_ok=True)
                            target.write_bytes(b"preview")
                if partial and rank == 1:
                    if progress:
                        progress()
                    raise RuntimeError("injected worker failure")
        return launch

    def _run(self, ns, manifest, cameras, **kwargs):
        with mock.patch.object(evaluator, "load_pure_ssd_checkpoint_manifest", return_value=manifest, create=True), \
                mock.patch.object(evaluator.torch.cuda, "device_count", return_value=ns.eval_workers), \
                mock.patch.object(evaluator, "launch_workers", side_effect=self._fake_workers(ns, cameras, **kwargs)) as launch, \
                mock.patch("builtins.print"):
            evaluator._run_distributed(ns)
            return launch

    def test_worker_flags_and_resume_guard(self):
        with tempfile.TemporaryDirectory() as directory:
            ns, manifest, cameras = _fixture(Path(directory))
            ns.reuse_projection = ns.disable_prefetch = True
            ns.metric_batch_size = 2
            launch = self._run(ns, manifest, cameras)
            for command in launch.call_args.args[0]:
                self.assertIn("--reuse_projection", command)
                self.assertIn("--disable_prefetch", command)
                self.assertEqual(command[command.index("--metric_batch_size") + 1], "2")
            ns.resume = True
            ns.metric_batch_size = 1
            with self.assertRaisesRegex(ValueError, "metric_batch_size"):
                self._run(ns, manifest, cameras)
            ns.metric_batch_size = 2
            ns.reuse_projection = False
            with self.assertRaisesRegex(ValueError, "reuse_projection"):
                self._run(ns, manifest, cameras)

    def test_merge_uses_all_camera_rows_and_preserves_global_order(self):
        with tempfile.TemporaryDirectory() as directory:
            ns, manifest, cameras = _fixture(Path(directory))
            values = [1, 2, 3, 4, 20, 21, 22, 23, 24, 25]
            ns.diagnostic_views = 4
            self._run(ns, manifest, cameras, psnr_values=values)
            output = Path(ns.output_dir)
            summary = json.loads((output / proto.SUMMARY_FILE).read_text())
            self.assertAlmostEqual(summary["mean_psnr"], float(np.mean(values)))
            self.assertEqual(summary["median_psnr"], float(np.median(values)))
            self.assertEqual(summary["working_set"]["retained_blocks"], 6)
            with (output / proto.PER_CAMERA_FILE).open() as stream:
                self.assertEqual([int(row["eval_index"]) for row in csv.DictReader(stream)], list(range(10)))
            selected = json.loads((output / proto.SELECTED_CAMERAS_FILE).read_text())
            self.assertEqual(selected["cameras"], cameras)
            self.assertNotIn("worker_rank", selected)
            diagnostics = json.loads((output / proto.DIAGNOSTICS_DIR / proto.DIAGNOSTIC_VIEWS_FILE).read_text())
            self.assertEqual([view["diagnostic_index"] for view in diagnostics["views"]], list(range(4)))
            self.assertEqual(len(list((output / proto.DIAGNOSTICS_DIR).glob("*.png"))), 4)

    def test_explicit_100_previews_are_global_and_complete_resume_skips_workers(self):
        with tempfile.TemporaryDirectory() as directory:
            ns, manifest, cameras = _fixture(Path(directory), total=103, workers=4)
            ns.diagnostic_indices = str(Path(directory) / "non_sea.json")
            indices = list(range(2, 102))
            _json(Path(ns.diagnostic_indices), {"eval_indices": indices})
            self._run(ns, manifest, cameras)
            output = Path(ns.output_dir)
            self.assertEqual(len(list((output / proto.DIAGNOSTICS_DIR).glob("*_render.png"))), 100)
            self.assertEqual(len(list((output / "workers").glob("rank_*/diagnostics/*.png"))), 0)
            ns.resume = True
            self.assertEqual(self._run(ns, manifest, cameras).call_count, 0)

    def test_partial_worker_failure_resumes_without_losing_committed_rows(self):
        with tempfile.TemporaryDirectory() as directory:
            ns, manifest, cameras = _fixture(Path(directory))
            with self.assertRaisesRegex(RuntimeError, "injected"):
                self._run(ns, manifest, cameras, partial=True)
            status = json.loads((Path(ns.output_dir) / proto.STATUS_FILE).read_text())
            self.assertEqual(status["status"], "failed")
            self.assertEqual(status["completed_views"], 5)
            ns.resume = True
            launch = self._run(ns, manifest, cameras)
            self.assertTrue(all("--resume" in command for command in launch.call_args.args[0]))
            self.assertEqual(len(execution.read_camera_rows(Path(ns.output_dir) / proto.PER_CAMERA_FILE,
                                                            cameras, complete=True)), 10)

    def test_changed_arguments_refuse_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            ns, manifest, cameras = _fixture(Path(directory))
            self._run(ns, manifest, cameras)
            ns.resume = True
            with Path(ns.args_json).open("a") as stream:
                stream.write("\n")
            with self.assertRaisesRegex(ValueError, "arguments_sha256"):
                self._run(ns, manifest, cameras)

    def test_missing_root_selection_can_be_reconstructed(self):
        with tempfile.TemporaryDirectory() as directory:
            ns, manifest, cameras = _fixture(Path(directory))
            self._run(ns, manifest, cameras)
            (Path(ns.output_dir) / proto.SELECTED_CAMERAS_FILE).unlink()
            ns.resume = True
            self.assertEqual(self._run(ns, manifest, cameras).call_count, 1)

    def test_serial_results_cannot_silently_be_resumed_with_a_parallel_plan(self):
        with tempfile.TemporaryDirectory() as directory:
            ns, manifest, cameras = _fixture(Path(directory))
            self._run(ns, manifest, cameras)
            (Path(ns.output_dir) / "evaluation_workers.json").unlink()
            ns.resume = True
            with self.assertRaisesRegex(ValueError, "serial evaluation"):
                self._run(ns, manifest, cameras)


class PersistentRenderTest(unittest.TestCase):
    def test_slot_holes_tail_and_order_match_cold_render_inputs(self):
        manager = SimpleNamespace(_persistent_slot_capacity=4, block_size=4, device="cpu",
                                  loaded_blocks=[1, 2], block_to_gpu_slice={1: slice(8, 12), 2: slice(0, 2)})
        widths = {"xyz": 3, "opacity": 1, "scaling": 3, "rotation": 4,
                  "features_dc": 3, "features_rest": 45}
        rows = [8, 9, 10, 11, 0, 1]
        for name, width in widths.items():
            tensor = torch.full((16, width), float("nan"))
            tensor[rows] = torch.arange(6 * width, dtype=torch.float32).reshape(6, width) / 100
            setattr(manager, f"gpu_{name}", tensor)
        self.assertEqual(evaluator._active_slot_rows(manager).tolist(), rows)
        activations = {"opacity_activation": torch.sigmoid, "scaling_activation": torch.exp,
                       "rotation_activation": lambda value: torch.nn.functional.normalize(value, dim=-1)}
        persistent = SimpleNamespace(gpu_working_set_manager=manager, **activations)
        cold = SimpleNamespace(gpu_working_set_manager=SimpleNamespace(_persistent_slot_capacity=0),
                               get_xyz=manager.gpu_xyz[rows], get_opacity=torch.sigmoid(manager.gpu_opacity[rows]),
                               get_scaling=torch.exp(manager.gpu_scaling[rows]),
                               get_rotation=activations["rotation_activation"](manager.gpu_rotation[rows]),
                               get_features=torch.cat((manager.gpu_features_dc[rows], manager.gpu_features_rest[rows]), dim=1))
        captures = []

        def filters(cameras, xyz, opacity, scaling, rotation):
            self.assertEqual(xyz.shape[0], 6)
            self.assertTrue(all(torch.isfinite(value).all() for value in (xyz, opacity, scaling, rotation)))
            return [torch.tensor([5, 1, 3])], None, None

        def render(**kwargs):
            captures.append({key: value for key, value in kwargs.items() if key.startswith("filtered_")})
            return torch.zeros(3, 2, 2), None, None

        with mock.patch.object(evaluator, "calculate_filters", side_effect=filters, create=True), \
                mock.patch.object(evaluator, "pipeline_forward_one_step", side_effect=render, create=True):
            evaluator._render_one(SimpleNamespace(), persistent, None, None)
            evaluator._render_one(SimpleNamespace(), cold, None, None)
        for name in captures[0]:
            torch.testing.assert_close(captures[0][name], captures[1][name], rtol=0, atol=0)
        manager.loaded_blocks = []
        self.assertEqual(evaluator._active_slot_rows(manager).numel(), 0)

    def test_render_only_diagnostics_do_not_write_gt_or_comparison(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            evaluator._save_diagnostic_images(root, "test", torch.zeros(3, 2, 2), None,
                                              "render", "gt", image_mode="render")
            self.assertEqual([path.name for path in root.iterdir()], ["test_render.png"])

    def test_checkpoint_and_training_cache_paths_are_protected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            ns, _, _ = _fixture(root)
            for path in (root, Path(ns.checkpoint), Path(ns.checkpoint) / "eval", root / "cache" / "eval"):
                with self.subTest(path=path):
                    ns.output_dir = str(path)
                    with self.assertRaises(ValueError):
                        evaluator._evaluation_paths(ns)


class SingleEvaluationTest(unittest.TestCase):
    @contextmanager
    def _runtime(self, ns, manifest, cameras):
        infos = [SimpleNamespace(image_cache_key=c["image_id"], image_name=c["image_name"],
                                 image_path=f"/images/{c['image_name']}", uid=c["eval_index"])
                 for c in cameras]
        manager = SimpleNamespace(gpu_xyz=torch.zeros(4, 3), load_visible_blocks_with_retention=mock.Mock(
            return_value=({}, {"ready_event": object(), "cold_count": 1, "h2d_bytes": 944})))
        model = SimpleNamespace(gpu_working_set_manager=manager, max_sh_degree=3)
        storage = mock.Mock()
        storage.get_visible_blocks.side_effect = lambda index: [index]
        stream = mock.Mock()

        def dataset(infos):
            return [SimpleNamespace(original_image=torch.full((3, 2, 2), 64, dtype=torch.uint8),
                                    image_name=info.image_name) for info in infos]

        with ExitStack() as stack:
            for name, value in {
                "utils": SimpleNamespace(set_args=mock.Mock(), set_log_file=mock.Mock()),
                "load_pure_ssd_checkpoint_manifest": mock.Mock(return_value=manifest),
                "TideGaussianModel": mock.Mock(return_value=model),
                "Scene": mock.Mock(return_value=SimpleNamespace(getTestCamerasInfo=lambda: infos)),
                "TideStorageAdapter": mock.Mock(return_value=storage),
                "TieredCacheBlockReader": mock.Mock(), "OffloadSceneDataset": dataset,
                "gaussian_window_ssim": mock.Mock(return_value=torch.tensor(0.8)),
            }.items():
                stack.enter_context(mock.patch.object(evaluator, name, value, create=True))
            stack.enter_context(mock.patch.object(evaluator, "_move_camera"))
            stack.enter_context(mock.patch.object(torch.cuda, "set_device"))
            stack.enter_context(mock.patch.object(torch.cuda, "current_stream", return_value=stream))
            render = stack.enter_context(mock.patch.object(evaluator, "_render_one", return_value=torch.full((3, 2, 2), .25)))
            stack.enter_context(mock.patch.dict(sys.modules, {"tqdm": SimpleNamespace(tqdm=mock.Mock())}))
            stack.enter_context(mock.patch("builtins.print"))
            yield SimpleNamespace(manager=manager, storage=storage, stream=stream, render=render,
                                  reader=evaluator.TieredCacheBlockReader.return_value)

    def test_full_protocol_batches_status_and_waits_for_load_stream(self):
        with tempfile.TemporaryDirectory() as directory:
            ns, manifest, cameras = _fixture(Path(directory), total=5, workers=1)
            statuses = []
            write_json = evaluator._write_json_atomic

            def record(path, payload):
                if path.name == proto.STATUS_FILE:
                    statuses.append((payload["status"], payload["completed_views"]))
                write_json(path, payload)

            stdout, stderr = sys.stdout, sys.stderr
            with self._runtime(ns, manifest, cameras) as runtime, \
                    mock.patch.object(evaluator, "_write_json_atomic", side_effect=record):
                evaluator._run_single(ns)
            self.assertIs(sys.stdout, stdout)
            self.assertIs(sys.stderr, stderr)
            self.assertEqual(runtime.render.call_count, 5)
            self.assertEqual(runtime.stream.wait_event.call_count, 5)
            self.assertTrue(all(call.kwargs["allow_gpu_hotspots"] for call in
                                runtime.manager.load_visible_blocks_with_retention.call_args_list))
            self.assertEqual(statuses, [("running", 0), ("running", 3), ("complete", 5)])
            runtime.storage.shutdown.assert_called_once_with(compact_storage=False)
            output = Path(ns.output_dir)
            summary = json.loads((output / proto.SUMMARY_FILE).read_text())
            self.assertEqual(summary["working_set"]["h2d_bytes"], 5 * 944)
            self.assertEqual(summary["num_test_cameras"], 5)
            self.assertFalse((output / "cache").exists())

    def test_failure_flushes_pending_rows_and_resume_skips_completed_views(self):
        with tempfile.TemporaryDirectory() as directory:
            ns, manifest, cameras = _fixture(Path(directory), total=5, workers=1)
            with self._runtime(ns, manifest, cameras) as runtime:
                runtime.render.side_effect = [torch.full((3, 2, 2), .25), RuntimeError("render failed")]
                with self.assertRaisesRegex(RuntimeError, "render failed"):
                    evaluator._run_single(ns)
            output = Path(ns.output_dir)
            status = json.loads((output / proto.STATUS_FILE).read_text())
            self.assertEqual((status["status"], status["completed_views"]), ("failed", 1))
            self.assertEqual(set(execution.read_camera_rows(output / proto.PER_CAMERA_FILE, cameras)), {0})
            runtime.storage.shutdown.assert_called_once()
            ns.resume = True
            with self._runtime(ns, manifest, cameras) as runtime:
                evaluator._run_single(ns)
            self.assertEqual(runtime.render.call_count, 4)
            self.assertEqual(len(execution.read_camera_rows(output / proto.PER_CAMERA_FILE, cameras, complete=True)), 5)

    def test_prefetch_only_new_blocks_and_keep_rows_in_camera_order(self):
        from utils.loss_utils import ssim

        for disabled in (False, True):
            with self.subTest(disabled=disabled), tempfile.TemporaryDirectory() as directory:
                ns, manifest, cameras = _fixture(Path(directory), total=5, workers=1)
                ns.disable_prefetch = disabled
                ns.metric_batch_size = 2
                blocks = [[1, 2], [2, 3], [3], [], [1, 3]]
                with self._runtime(ns, manifest, cameras) as runtime:
                    runtime.storage.get_visible_blocks.side_effect = lambda index: blocks[index]
                    runtime.render.side_effect = [torch.full((3, 2, 2), i / 10) for i in range(5)]
                    with mock.patch.object(evaluator, "gaussian_window_ssim", wraps=ssim) as metric:
                        evaluator._run_single(ns)
                    self.assertEqual(metric.call_count, 3)
                    self.assertEqual(runtime.reader.hint_future.call_args_list,
                                     [] if disabled else [mock.call([3]), mock.call([1, 3])])
                rows = execution.read_camera_rows(Path(ns.output_dir) / proto.PER_CAMERA_FILE, cameras, complete=True)
                for i, row in rows.items():
                    self.assertEqual(int(row["visible_blocks"]), len(blocks[i]))
                    self.assertAlmostEqual(float(row["mse"]), (i / 10 - 64 / 255) ** 2, places=6)

    def test_disable_retention_uses_cold_path_and_accounts_for_transfer_bytes(self):
        with tempfile.TemporaryDirectory() as directory:
            ns, manifest, cameras = _fixture(Path(directory), total=2, workers=1)
            ns.disable_retention = True
            with self._runtime(ns, manifest, cameras) as runtime:
                runtime.manager.load_visible_blocks_with_retention.return_value = ({}, {"cold_count": 1})
                evaluator._run_single(ns)
            self.assertEqual(runtime.stream.wait_event.call_count, 0)
            for call in runtime.manager.load_visible_blocks_with_retention.call_args_list:
                self.assertFalse(call.kwargs["enable_retention"])
                self.assertFalse(call.kwargs["allow_gpu_hotspots"])
            summary = json.loads((Path(ns.output_dir) / proto.SUMMARY_FILE).read_text())
            self.assertFalse(summary["retention"])
            self.assertEqual(summary["working_set"]["h2d_bytes"], 2 * 4 * 59 * 4)

    def test_summary_failure_never_leaves_a_complete_status(self):
        with tempfile.TemporaryDirectory() as directory:
            ns, manifest, cameras = _fixture(Path(directory), total=1, workers=1)
            write_json = evaluator._write_json_atomic

            def fail_summary(path, payload):
                if path.name == proto.SUMMARY_FILE:
                    status = json.loads((Path(ns.output_dir) / proto.STATUS_FILE).read_text())
                    self.assertEqual(status["status"], "running")
                    raise OSError("summary failed")
                write_json(path, payload)

            with self._runtime(ns, manifest, cameras), \
                    mock.patch.object(evaluator, "_write_json_atomic", side_effect=fail_summary):
                with self.assertRaisesRegex(OSError, "summary failed"):
                    evaluator._run_single(ns)
            status = json.loads((Path(ns.output_dir) / proto.STATUS_FILE).read_text())
            self.assertEqual((status["status"], status["completed_views"]), ("failed", 1))

    def test_lpips_initialization_failure_cleans_up_storage(self):
        with tempfile.TemporaryDirectory() as directory:
            ns, manifest, cameras = _fixture(Path(directory), total=1, workers=1)
            ns.lpips = "required"
            with self._runtime(ns, manifest, cameras) as runtime, \
                    mock.patch.object(evaluator, "_probe_lpips", return_value=(None, "no weights")):
                with self.assertRaisesRegex(RuntimeError, "no weights"):
                    evaluator._run_single(ns)
            runtime.storage.shutdown.assert_called_once_with(compact_storage=False)
            status = json.loads((Path(ns.output_dir) / proto.STATUS_FILE).read_text())
            self.assertEqual(status["status"], "failed")

    def test_worker_maps_global_cameras_to_local_storage_and_global_previews(self):
        with tempfile.TemporaryDirectory() as directory:
            ns, manifest, cameras = _fixture(Path(directory), total=5, workers=2)
            ns.worker_rank, ns.worker_plan = 1, str(Path(directory) / "plan.json")
            _json(Path(ns.worker_plan), {
                "worker_count": 2, "windows": [[0, 3], [3, 5]], "diagnostic_indices": [0, 4],
                "checkpoint": str(Path(ns.checkpoint).resolve()),
                "checkpoint_manifest_sha256": hashlib.sha256((Path(ns.checkpoint) / proto.CHECKPOINT_MANIFEST).read_bytes()).hexdigest(),
                "arguments_sha256": hashlib.sha256(Path(ns.args_json).read_bytes()).hexdigest(),
                "camera_protocol_hash": proto.camera_protocol_hash(cameras),
            })
            with self._runtime(ns, manifest, cameras) as runtime:
                evaluator._run_single(ns)
            self.assertEqual([call.args[0] for call in runtime.storage.get_visible_blocks.call_args_list], [0, 1])
            self.assertEqual([call.args[0].image_name for call in runtime.render.call_args_list], ["3.png", "4.png"])
            output = Path(ns.output_dir)
            self.assertEqual(set(execution.read_camera_rows(output / proto.PER_CAMERA_FILE, cameras[3:], complete=True)), {3, 4})
            preview = json.loads((output / proto.DIAGNOSTICS_DIR / proto.DIAGNOSTIC_VIEWS_FILE).read_text())["views"][0]
            self.assertEqual((preview["eval_index"], preview["diagnostic_index"]), (4, 1))
            self.assertTrue((output / proto.DIAGNOSTICS_DIR / preview["files"][0]).exists())


@unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
class EvaluationRetentionCUDATest(unittest.TestCase):
    def test_reuse_only_reads_new_blocks_and_matches_cold_load(self):
        from storage.block_reader import BlockLayout, _pack_block_batch
        from strategies.tide_engine.gpu_working_set import GPUWorkingSet

        class Reader:
            layout = BlockLayout.CACHE
            total_gaussians = 10

            def __init__(self):
                self.calls = []
                self.data = torch.arange(10 * 59, dtype=torch.float32).reshape(10, 59) / 100

            def read_blocks(self, blocks):
                self.calls.append(list(blocks))
                return {block: self.data[block * 4:min(block * 4 + 4, 10)] for block in blocks}

            def read_batch(self, blocks, out=None):
                return _pack_block_batch(self.read_blocks(blocks), blocks, self.layout, out)

        torch.cuda.set_device(0)
        retained = GPUWorkingSet(num_total_gaussians=10, block_size=4, device="cuda", verbose=False)
        cold = GPUWorkingSet(num_total_gaussians=10, block_size=4, device="cuda", verbose=False)
        self.addCleanup(retained.clear)
        self.addCleanup(cold.clear)
        reader, cold_reader = Reader(), Reader()
        with torch.no_grad():
            for blocks in ([0, 1], [1, 2], [2], [0, 2], []):
                values, stats = retained.load_visible_blocks_with_retention(
                    blocks, block_reader=reader, enable_retention=True, allow_gpu_hotspots=True)
                torch.cuda.current_stream().wait_event(stats["ready_event"])
                reference, _ = cold.load_visible_blocks_with_retention(
                    blocks, block_reader=cold_reader, enable_retention=False)
                rows = evaluator._active_slot_rows(retained)
                if rows is None:
                    rows = torch.empty(0, dtype=torch.long, device="cuda")
                for name in values:
                    torch.testing.assert_close(values[name].index_select(0, rows), reference[name], rtol=0, atol=0)
                expected = [row for block in blocks for row in range(block * 4, min(block * 4 + 4, 10))]
                self.assertEqual(retained.local_to_global_idx[rows].tolist(), expected)
        self.assertEqual(reader.calls, [[0, 1], [2], [0]])


class UncappedCheckpointEvaluationTest(unittest.TestCase):
    """Keep the native evaluator reader fixtures independent of quality evaluation."""

    def _evaluate(self, directory, override, *, policy="passthrough_active_set", capacity=-1):
        from tools import eval_pure_ssd_checkpoint as quality

        root = Path(directory)
        cli = quality.build_argparser().parse_args([
            "--run-dir", str(root / "run"), "--iteration", "100",
            "--output-dir", str(root / "output"), "--eval-batch-size", "1",
            "--preview-count", "0",
            *([] if override is None else ["--resident_capacity_blocks", str(override)]),
        ])
        training = SimpleNamespace(
            bsz=8, sh_degree=3, white_background=False,
            paper_resident_capacity_blocks=capacity,
            paper_resident_selection_policy=policy)
        checkpoint = {
            "kind": "single", "world_size": 1,
            "manifest": {"block_size": 4}, "rank_manifests": [{}],
            "root_manifest": {"checkpoint_version": 3, "global_capacity_blocks": capacity},
        }
        # Grow, shrink, then clear: uncapped must replace the working set each batch.
        active = [[0], [0, 1, 2], [2], []]
        infos = [SimpleNamespace(image_name=f"{i}.png") for i in range(len(active))]
        manager = mock.Mock()
        manager.load_visible_blocks_with_retention.return_value = (
            {key: torch.zeros(1, 1) for key in ("xyz", "opacity", "scaling", "rotation")}, {})
        model = mock.Mock(gpu_working_set_manager=manager)
        storage = mock.Mock()
        storage.get_training_schedule.return_value = list(range(len(active)))
        storage.get_visible_blocks.side_effect = lambda index: active[index]
        image = torch.zeros(3, 2, 2)
        lpips_model = mock.Mock(return_value=torch.tensor(0.1))
        lpips_model.cuda.return_value.eval.return_value = lpips_model
        reader = object()
        # These constructors are imported inside evaluate_checkpoint. No CUDA or
        # renderer execution is needed to exercise its real resident selection loop.
        modules = {
            "lpips": SimpleNamespace(LPIPS=mock.Mock(return_value=lpips_model)),
            "storage.tide_storage_adapter": SimpleNamespace(TideStorageAdapter=mock.Mock(return_value=storage)),
            "strategies.base_engine": SimpleNamespace(calculate_filters=lambda *a: ([torch.zeros(1)], None, None)),
            "strategies.tide_engine.gaussian_model": SimpleNamespace(TideGaussianModel=mock.Mock(return_value=model)),
            "utils.loss_utils": SimpleNamespace(ssim=lambda *a: torch.tensor(0.8)),
        }
        with ExitStack() as stack:
            stack.enter_context(mock.patch.dict(sys.modules, modules))
            stack.enter_context(mock.patch.dict("os.environ"))
            for name, value in {
                "checkpoint_tree_fingerprint": mock.Mock(return_value="unchanged"),
                "_load_evaluation_checkpoint": mock.Mock(return_value=checkpoint),
                "_load_run_args": mock.Mock(return_value=training),
                "_optimizer_provenance": mock.Mock(return_value={}),
                "_checkpoint_block_reader": mock.Mock(return_value=reader),
                "load_test_scene_metadata": mock.Mock(return_value=(infos, 1.0, 2, 2)),
                "load_evaluation_camera": mock.Mock(side_effect=lambda *a, **kw: SimpleNamespace(
                    camera=SimpleNamespace(), source="source", fallback_reason="raw_disabled")),
                "_prepare_camera": mock.Mock(side_effect=lambda camera, *a: camera),
                "_render_camera": mock.Mock(return_value=(image, image + 0.1, None)),
            }.items():
                stack.enter_context(mock.patch.object(quality, name, value))
            stack.enter_context(mock.patch.object(torch.cuda, "is_available", return_value=True))
            stack.enter_context(mock.patch.object(torch.cuda, "set_device"))
            stack.enter_context(mock.patch.object(torch, "manual_seed"))
            stack.enter_context(mock.patch("utils.general_utils.set_args"))
            stack.enter_context(mock.patch("utils.general_utils.set_log_file"))
            stack.enter_context(mock.patch("builtins.print"))
            initial = stack.enter_context(mock.patch.object(
                quality, "select_initial_resident_blocks", wraps=quality.select_initial_resident_blocks))
            transition = stack.enter_context(mock.patch.object(
                quality, "compute_next_resident_transition", wraps=quality.compute_next_resident_transition))
            summary = quality.evaluate_checkpoint(cli)
        calls = manager.load_visible_blocks_with_retention.call_args_list
        self.assertTrue(all(call.kwargs["block_reader"] is reader for call in calls))
        self.assertTrue(summary["read_only_verified"])
        return summary, active, [call.kwargs["visible_block_ids"] for call in calls], initial, transition

    def test_uncapped_checkpoint_eval_loads_complete_active_set_without_topc(self):
        for override in (None, -1):
            with self.subTest(override=override), tempfile.TemporaryDirectory() as directory:
                summary, active, resident, initial, transition = self._evaluate(directory, override)
                self.assertEqual(resident, active)
                self.assertEqual(summary["resident"]["capacity_blocks"], -1)
                self.assertEqual(summary["resident"]["selection_policy"], "passthrough_active_set")
                initial.assert_not_called()
                transition.assert_not_called()

    def test_positive_capacity_override_switches_uncapped_checkpoint_eval_to_topc(self):
        with tempfile.TemporaryDirectory() as directory:
            summary, active, resident, initial, transition = self._evaluate(directory, 1)
            self.assertEqual(summary["resident"]["capacity_blocks"], 1)
            self.assertEqual(summary["resident"]["selection_policy"], "topc_balanced")
            self.assertTrue(all(len(blocks) <= 1 for blocks in resident))
            self.assertLess(len(resident[1]), len(active[1]))
            initial.assert_called_once()
            self.assertEqual(initial.call_args.kwargs["capacity"], 1)
            self.assertEqual(initial.call_args.kwargs["policy"], "topc_balanced")
            self.assertEqual(transition.call_count, len(active) - 1)
            self.assertTrue(all(call.kwargs["policy"] == "topc_balanced"
                                for call in transition.call_args_list))
            self.assertTrue(all(call.kwargs["capacity"] == 1 for call in transition.call_args_list))

    def test_legacy_active_first_run_args_normalize_in_eval(self):
        cases = (
            ("topc_balanced_active_first", "topc_balanced"),
            ("topc_strict_active_first", "topc_strict"),
            ("topc", "topc_strict"),
        )
        for legacy_policy, expected_policy in cases:
            with self.subTest(legacy_policy=legacy_policy), tempfile.TemporaryDirectory() as directory:
                summary, _, resident, initial, transition = self._evaluate(
                    directory, None, policy=legacy_policy, capacity=2
                )
                self.assertEqual(summary["resident"]["selection_policy"], expected_policy)
                self.assertTrue(all(len(blocks) <= 2 for blocks in resident))
                self.assertEqual(initial.call_args.kwargs["policy"], expected_policy)
                self.assertTrue(all(call.kwargs["policy"] == expected_policy
                                    for call in transition.call_args_list))


if __name__ == "__main__":
    unittest.main()
