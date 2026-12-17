"""Fixed writer identity and backward-compatible checkpoint metadata readers."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from storage.distributed_checkpoint import load_distributed_checkpoint_root
from storage.pure_ssd_checkpoint import (
    _export_optimizer_state,
    _optimizer_manifest_args,
    load_pure_ssd_checkpoint_manifest,
)
from storage.state_fixed_codebook import FIXED_CODEBOOK_ID, get_fixed_profile
from strategies.tide_engine.checkpoint_validation import (
    validate_distributed_checkpoint_resume,
    validate_pure_ssd_checkpoint_optimizer,
)
from tests.test_checkpoint_optimizer_validation import _args, _v3_root


def fixed_metadata(**overrides):
    data = dict(optimizer_state_format_version=4, state_storage="in_patch",
                state_quantization="int8", state_codec="fixed_int8_v1",
                state_codebook_id=FIXED_CODEBOOK_ID, state_quant_tile_size=512)
    data.update(overrides)
    return data


class FixedStateCheckpointMetadataTest(unittest.TestCase):
    def fixed_args(self):
        return _args(paper_optimizer_algorithm="adam",
                     paper_optimizer_state_mode="resident_ssd_cache",
                     paper_optimizer_state_quantization="int8")

    def optimizer(self, **overrides):
        values = dict(_state_extent_enabled=True, _state_quantization="int8",
                      _state_fixed_profile=get_fixed_profile(), _state_quant_tile_size=512)
        values.update(overrides)
        return SimpleNamespace(**values)

    def test_new_export_uses_fixed_codec_and_omits_artifact_paths(self):
        model = SimpleNamespace(_paper_gpu_resident_optimizer=self.optimizer())
        metadata = _export_optimizer_state(model, Path("unused"))
        for key, expected in fixed_metadata().items():
            self.assertEqual(metadata[key], expected)
        validate_pure_ssd_checkpoint_optimizer(self.fixed_args(), metadata)
        args = self.fixed_args()
        args.paper_optimizer_state_codebook = "/old/profile.json"
        args.tide_optimizer_state_codebook = "/other/profile.json"
        self.assertNotIn("paper_optimizer_state_codebook", _optimizer_manifest_args(args))
        self.assertNotIn("tide_optimizer_state_codebook", _optimizer_manifest_args(args))

    def test_new_export_rejects_historical_writer_modes_and_wrong_fixed_identity(self):
        for mode in ("fp16", "int8_dynamic", "int8_calibrated"):
            model = SimpleNamespace(_paper_gpu_resident_optimizer=self.optimizer(_state_quantization=mode))
            with self.subTest(mode=mode), self.assertRaisesRegex(ValueError, "only off or fixed int8"):
                _export_optimizer_state(model, Path("unused"))
        model = SimpleNamespace(_paper_gpu_resident_optimizer=self.optimizer(
            _state_fixed_profile=SimpleNamespace(codebook_id="fixed_sha256:" + "0" * 64)))
        with self.assertRaisesRegex(ValueError, "fixed codebook identity"):
            _export_optimizer_state(model, Path("unused"))

    def test_matching_distributed_fixed_metadata_is_accepted(self):
        args = self.fixed_args()
        root = _v3_root(args, optimizer_state_mode="resident_ssd_cache_in_patch",
                        optimizer_ema_saved=True, **fixed_metadata())
        validate_distributed_checkpoint_resume(args, root, world_size=2, global_bsz=16)

    def test_2048_export_and_distributed_checkpoint_metadata_roundtrip(self):
        args = self.fixed_args()
        args.paper_optimizer_state_quant_tile_size = 2048
        model = SimpleNamespace(_paper_gpu_resident_optimizer=self.optimizer(_state_quant_tile_size=2048))
        metadata = _export_optimizer_state(model, Path("unused"))
        self.assertEqual(metadata["state_quant_tile_size"], 2048)
        self.assertEqual(metadata["state_codebook_id"], FIXED_CODEBOOK_ID)
        validate_pure_ssd_checkpoint_optimizer(args, metadata)
        root = _v3_root(args, **dict(metadata, optimizer_state_mode="resident_ssd_cache_in_patch",
                                    optimizer_ema_saved=True))
        validate_distributed_checkpoint_resume(args, root, world_size=2, global_bsz=16)

    def test_wrong_or_missing_fixed_identity_is_rejected_by_all_metadata_readers(self):
        bad_ids = ("", "fixed_sha256:" + "0" * 64, "calibrated_sha256:" + "0" * 64,
                   FIXED_CODEBOOK_ID[:-1], FIXED_CODEBOOK_ID.upper())
        for identity in bad_ids:
            metadata = fixed_metadata(state_codebook_id=identity)
            with self.subTest(identity=identity):
                with self.assertRaisesRegex(ValueError, "identity"):
                    validate_pure_ssd_checkpoint_optimizer(self.fixed_args(), metadata)
                with self.assertRaisesRegex(ValueError, "identity"):
                    validate_distributed_checkpoint_resume(self.fixed_args(), metadata)
                with tempfile.TemporaryDirectory() as directory:
                    path = Path(directory)
                    (path / "pure_ssd_checkpoint.json").write_text(json.dumps(metadata))
                    (path / "pure_ssd_distributed_checkpoint.json").write_text(json.dumps(metadata))
                    with self.assertRaisesRegex(ValueError, "identity"):
                        load_pure_ssd_checkpoint_manifest(path)
                    with self.assertRaisesRegex(ValueError, "identity"):
                        load_distributed_checkpoint_root(path, verify_integrity=False)

    def test_fixed_codec_pair_and_tile_layout_cannot_be_misdeclared(self):
        for changes in (dict(state_codec="dynamic_int8_v1"),
                        dict(state_quantization="off"), dict(state_quant_tile_size=16)):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                validate_pure_ssd_checkpoint_optimizer(self.fixed_args(), fixed_metadata(**changes))

    def test_historical_quantized_metadata_and_old_args_remain_readable(self):
        for mode, codec, identity in (
                ("fp16", "fp16_v1", ""),
                ("int8_dynamic", "dynamic_int8_v1", "dynamic_signed_positive_v1"),
                ("int8_calibrated", "calibrated_int8_v1", "calibrated_sha256:" + "1" * 64)):
            metadata = fixed_metadata(state_quantization=mode, state_codec=codec, state_codebook_id=identity)
            metadata["args"] = dict(vars(self.fixed_args()),
                                    paper_optimizer_state_quantization=mode,
                                    paper_optimizer_state_codebook="/removed/experiment.json")
            with self.subTest(mode=mode):
                validate_pure_ssd_checkpoint_optimizer(self.fixed_args(), metadata)


if __name__ == "__main__":
    unittest.main()
