"""Exercise the actual CLI parser and init_args validation for uncapped mode."""
import argparse
import os
import tempfile
import unittest
from unittest import mock

import arguments


class UncappedArgsTest(unittest.TestCase):
    def _parse(self, directory, *overrides, per_rank=0):
        parser = argparse.ArgumentParser()
        for group in (arguments.ModelParams, arguments.PipelineParams,
                      arguments.OptimizationParams, arguments.AuxiliaryParams,
                      arguments.BenchmarkParams, arguments.DebugParams):
            group(parser)
        args = parser.parse_args([
            "--model_path", directory, "--pure_ssd_offload",
            "--debug_fast_init_scales", "--start_checkpoint", directory,
            "--bsz", "8", "--tide_camera_microbatch", "1",
            "--tide_distributed_mode", "gaussian_sharded",
            "--paper_resident_selection_policy", "passthrough_active_set",
            "--paper_resident_capacity_blocks", "-1",
            *overrides,
        ])
        # Legacy per-rank capacity is a restored namespace field, not a public flag.
        args.tide_resident_per_rank_capacity_blocks = per_rank
        return args

    def test_uncapped_distributed_cli_is_accepted(self):
        with tempfile.TemporaryDirectory() as directory:
            args = self._parse(directory)
            with mock.patch.dict(os.environ, {"WORLD_SIZE": "4"}), \
                    mock.patch.object(arguments.utils, "set_args") as set_args:
                arguments.init_args(args)
            set_args.assert_called_once_with(args)
            self.assertEqual(args.paper_resident_capacity_blocks, -1)
            self.assertEqual(args.paper_resident_selection_policy, "passthrough_active_set")
            self.assertEqual(args.tide_resident_per_rank_capacity_blocks, 0)

    def test_removed_policy_names_are_rejected(self):
        for policy in ("topc_balanced_active_first", "topc_strict_active_first"):
            with self.subTest(policy=policy), tempfile.TemporaryDirectory() as directory:
                args = self._parse(directory, "--paper_resident_selection_policy", policy)
                with self.assertRaisesRegex(AssertionError, "Invalid paper_resident_selection_policy"):
                    arguments.init_args(args)

    def test_invalid_uncapped_cli_combinations_are_rejected(self):
        cases = [
            (["--tide_distributed_mode", "off"], 0, "1", "TopC resident selection policy"),
            (["--paper_resident_selection_policy", "topc_balanced"], 0, "4", "positive --paper_resident_capacity_blocks"),
            ([], 1, "4", "TopC resident selection policy"),
        ]
        for overrides, per_rank, world_size, message in cases:
            with self.subTest(overrides=overrides, per_rank=per_rank), tempfile.TemporaryDirectory() as directory:
                args = self._parse(directory, *overrides, per_rank=per_rank)
                with mock.patch.dict(os.environ, {"WORLD_SIZE": world_size}), \
                        mock.patch.object(arguments.utils, "set_args") as set_args:
                    with self.assertRaisesRegex(AssertionError, message):
                        arguments.init_args(args)
                set_args.assert_not_called()


if __name__ == "__main__":
    unittest.main()
