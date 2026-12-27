import os
from pathlib import Path
import subprocess
import tempfile
import unittest


REPO_ROOT = Path(__file__).resolve().parents[1]
RUNNER = REPO_ROOT / "scripts" / "train_matrixcity_1b.sh"


class MatrixCityRunnerTest(unittest.TestCase):
    def _dry_run(self, *extra_args):
        with tempfile.TemporaryDirectory() as root:
            env = os.environ.copy()
            for name in (
                "OPTIMIZER_ALGORITHM",
            ):
                env.pop(name, None)
            command = [
                "bash",
                str(RUNNER),
                "--mode",
                "train",
                "--root",
                root,
                "--run-tag",
                "test-run",
                "--src",
                "/tmp/matrixcity",
                "--ply",
                "/tmp/matrixcity.ply",
                "--manifest",
                "/tmp/prebuilt.json",
                "--iterations",
                "176",
                "--bsz",
                "16",
                "--capacity",
                "64",
                "--dry-run",
            ]
            command.extend(extra_args)
            subprocess.run(
                command,
                cwd=REPO_ROOT,
                env=env,
                check=True,
                capture_output=True,
                text=True,
            )
            run_root = Path(root) / "output" / "runs" / "test-run"
            return (
                (run_root / "commands.sh").read_text(encoding="utf-8"),
                (run_root / "planned_runs.tsv").read_text(encoding="utf-8"),
            )

    def test_default_dry_run_keeps_adam(self):
        commands, plan = self._dry_run()

        self.assertIn("--optimizer adam", commands)
        self.assertIn("_adam_iter176", plan)

    def test_explicit_adam_and_checkpoint_are_rendered(self):
        commands, plan = self._dry_run(
            "--optimizer",
            "adam",
            "--checkpoint-iter",
            "160",
        )

        self.assertIn("--optimizer adam", commands)
        self.assertIn("--checkpoint_iterations 160", commands)
        self.assertIn("_adam_iter176", plan)


    def test_four_gpu_command_uses_generic_torchrun(self):
        commands, plan = self._dry_run(
            "--optimizer",
            "adam",
            "--gpus",
            "0,1,2,3",
            "--camera-microbatch",
            "2",
        )

        self.assertIn("-m torch.distributed.run", commands)
        self.assertIn("--nproc_per_node=4", commands)
        self.assertIn("--tide_distributed_mode gaussian_sharded", commands)
        self.assertIn("--tide_camera_microbatch 2", commands)
        self.assertIn("_dist4_gaussian_balanced", plan)
        self.assertIn("--tide_tile_schedule heavy_first", commands)
        self.assertIn("--tide_cuda_graph off", commands)
        self.assertIn("--tide_pair_overflow_policy eager_split", commands)
        self.assertIn("--tide_pair_capacity 0", commands)

    def test_distributed_render_overrides(self):
        commands, _ = self._dry_run(
            "--gpus", "0,1", "--tile-schedule", "off",
            "--cuda-graph", "render_loss_backward",
            "--pair-overflow-policy", "error", "--pair-capacity", "4096",
        )
        self.assertIn("--tide_tile_schedule off", commands)
        self.assertIn("--tide_cuda_graph render_loss_backward", commands)
        self.assertIn("--tide_pair_overflow_policy error", commands)
        self.assertIn("--tide_pair_capacity 4096", commands)
        for flag, invalid in (("--tile-schedule", "bad"), ("--cuda-graph", "bad"),
                              ("--pair-overflow-policy", "bad"), ("--pair-capacity", "-1")):
            with self.subTest(flag=flag), self.assertRaises(subprocess.CalledProcessError):
                self._dry_run("--gpus", "0,1", flag, invalid)

    def test_resume_does_not_emit_prebuilt_manifest(self):
        commands, _ = self._dry_run(
            "--mode",
            "resume",
            "--start-checkpoint",
            "/tmp/checkpoint",
            "--resume-to-iter",
            "1000",
            "--checkpoint-iter",
            "1000",
        )

        self.assertIn("--start_checkpoint /tmp/checkpoint", commands)
        self.assertIn("--checkpoint_iterations 1000", commands)
        self.assertNotIn("--pure_ssd_prebuilt_manifest", commands)


if __name__ == "__main__":
    unittest.main()
