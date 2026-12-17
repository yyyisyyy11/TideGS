"""The fixed codebook survives residency, SSD index and checkpoint paths."""
import argparse
import contextlib
import io
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import torch

from storage.state_fixed_codebook import get_fixed_profile
from storage.state_fixed_quantization import CODEC_FIXED
from storage.state_quantization import encode_state, decode_state
from storage.log_storage_manager import LogStorageManager
from storage.pure_ssd_checkpoint import _export_optimizer_state
from strategies.tide_engine.gpu_resident_optimizer import GPUResidentAdam
from strategies.tide_engine.checkpoint_validation import validate_pure_ssd_checkpoint_optimizer
from tests.test_state_extent_optimizer import FakeExtentCache


class FixedPersistenceTest(unittest.TestCase):
    def test_residency_uses_fixed_profile_without_external_artifact(self):
        selected=get_fixed_profile()
        with mock.patch.dict(os.environ,{'TIDE_STATE_CALIBRATED_CODEBOOK_PATH':'/missing/experimental.json'}):
            optimizer=GPUResidentAdam(batch_size=64,block_size=4,device='cpu')
            cache=FakeExtentCache();optimizer.enable_state_extent(cache,quantization='int8')
            try:
                optimizer.set_resident_blocks([0]);slot=optimizer._block_to_slot[0]
                optimizer._slot_initialized[slot]=True;optimizer._slot_row_counts[slot]=4;optimizer._slot_steps[slot]=9
                for name,_,width,_ in optimizer.COMPONENT_SPECS:
                    optimizer._exp_avg[name].view(-1,4,width)[slot].fill_(1e-9)
                    optimizer._exp_avg_sq[name].view(-1,4,width)[slot].fill_(1e-18)
                optimizer.set_resident_blocks([1]);optimizer.wait_for_state_encode([0])
                payload=cache.state_payloads[0][0]
                self.assertEqual(payload.codec,CODEC_FIXED)
                self.assertEqual(payload.codebook_id,selected.codebook_id)
                expected=decode_state(payload)
                optimizer.set_resident_blocks([0]);slot=optimizer._block_to_slot[0]
                restored,step=optimizer._snapshot_slot_flat(0,slot)
                self.assertEqual(step,9);torch.testing.assert_close(restored,expected,rtol=0,atol=0)
                self.assertTrue(torch.all(restored[:,59:]>0))
            finally:optimizer.close()

    def test_ssd_index_and_compaction_keep_fixed_codebook_identity(self):
        with tempfile.TemporaryDirectory()as directory:
            root=Path(directory);state=torch.zeros(2,118);state[:,:59],state[:,59:]=1e-9,1e-18
            payload=encode_state(state,quantization='int8')
            storage=LogStorageManager(str(root/'cache'),2,4,point_dim=3,verbose=False,max_patch_gb=0,idle_compaction_seconds=0,mode='append')
            loaded=None
            try:
                storage.file_paths[0].write_bytes(torch.zeros(8,3).numpy().tobytes())
                storage.write_patch({0:torch.ones(2,3)},block_states={0:(payload,9)})
                storage.write_patch({1:torch.ones(2,3)*2});self.assertTrue(storage.compact_patches(force=True))
                index=root/'snapshot/storage_index.json';manifest=storage.export_index_manifest(index,root/'snapshot/patches')
                self.assertEqual(manifest['index']['0']['state']['encoding'],CODEC_FIXED)
                loaded=LogStorageManager(str(root/'reload'),2,4,point_dim=3,verbose=False,idle_compaction_seconds=0)
                loaded.load_index_manifest(index);record=loaded.read_block_states([0])[0]
                self.assertEqual(record['payload'].payload,payload.payload);self.assertEqual(record['step'],9)
                torch.testing.assert_close(decode_state(record['payload']),decode_state(payload),rtol=0,atol=0)
            finally:
                if loaded is not None:loaded.close()
                storage.close()

    def test_checkpoint_records_fixed_identity_and_rejects_wrong_codec(self):
        selected=get_fixed_profile()
        optimizer=SimpleNamespace(_state_extent_enabled=True,_state_quantization='int8',
            _state_fixed_profile=selected,_state_quant_tile_size=512)
        metadata=_export_optimizer_state(SimpleNamespace(_paper_gpu_resident_optimizer=optimizer),Path('/unused'))
        self.assertEqual(metadata['state_codec'],CODEC_FIXED)
        self.assertEqual(metadata['state_codebook_id'],selected.codebook_id)
        validate_pure_ssd_checkpoint_optimizer(SimpleNamespace(),metadata)
        with self.assertRaisesRegex(ValueError,'codec'):
            validate_pure_ssd_checkpoint_optimizer(SimpleNamespace(),dict(metadata,state_codec='dynamic_int8_v1'))
        with self.assertRaises(ValueError):
            validate_pure_ssd_checkpoint_optimizer(SimpleNamespace(),dict(metadata,state_codebook_id='dynamic_signed_positive_v1'))

    def test_live_codebook_cli_options_are_rejected(self):
        from arguments import AuxiliaryParams
        parser=argparse.ArgumentParser();AuxiliaryParams(parser)
        for option in ('--paper_optimizer_state_codebook','--tide_optimizer_state_codebook'):
            with self.subTest(option=option),contextlib.redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):
                parser.parse_args([option,'/tmp/profile.json'])
        args=parser.parse_args(['--paper_optimizer_state_quantization','int8'])
        self.assertFalse(hasattr(args,'paper_optimizer_state_codebook'))
        self.assertFalse(hasattr(args,'tide_optimizer_state_codebook'))
        self.assertEqual(args.paper_optimizer_state_quantization,'int8')

    def test_saved_config_legacy_writer_does_not_select_runtime_codec(self):
        from arguments import get_combined_args
        with tempfile.TemporaryDirectory() as directory:
            parser=argparse.ArgumentParser()
            parser.add_argument('--model_path',default=directory)
            parser.add_argument('--paper_optimizer_state_quantization',default=None)
            config=Path(directory)/'cfg_args'
            for legacy_mode in ('fp16','int8_dynamic','int8_calibrated','int8'):
                config.write_text(repr(argparse.Namespace(
                    paper_optimizer_state_quantization=legacy_mode,
                    paper_optimizer_state_quant_tile_size=8,
                    paper_optimizer_state_codebook='/missing/codebook.json',
                    tide_optimizer_state_codebook='/missing/alias.json',
                )))
                with self.subTest(mode=legacy_mode),mock.patch('sys.argv',['test']):
                    args=get_combined_args(parser)
                    self.assertEqual(args.paper_optimizer_state_quantization,'int8')
                    self.assertEqual(args.paper_optimizer_state_quant_tile_size,512)
                    self.assertFalse(hasattr(args,'paper_optimizer_state_codebook'))
                    self.assertFalse(hasattr(args,'tide_optimizer_state_codebook'))
            with mock.patch('sys.argv',['test','--paper_optimizer_state_quantization','fp16']):
                self.assertEqual(get_combined_args(parser).paper_optimizer_state_quantization,'fp16')

    def test_saved_fixed_2048_config_preserves_tile_size(self):
        from arguments import get_combined_args
        with tempfile.TemporaryDirectory() as directory:
            parser=argparse.ArgumentParser()
            parser.add_argument('--model_path',default=directory)
            parser.add_argument('--paper_optimizer_state_quantization',default=None)
            (Path(directory)/'cfg_args').write_text(repr(argparse.Namespace(
                paper_optimizer_state_quantization='int8', paper_optimizer_state_quant_tile_size=2048)))
            with mock.patch('sys.argv',['test']):
                args=get_combined_args(parser)
            self.assertEqual(args.paper_optimizer_state_quant_tile_size,2048)

    def test_2048_state_extent_evicts_and_restores_without_precision_fallback(self):
        optimizer=GPUResidentAdam(batch_size=64,block_size=19,device='cpu')
        cache=FakeExtentCache();optimizer.enable_state_extent(cache,quantization='int8',qtile_size=2048)
        try:
            optimizer.set_resident_blocks([0]);slot=optimizer._block_to_slot[0]
            optimizer._slot_initialized[slot]=True;optimizer._slot_row_counts[slot]=19;optimizer._slot_steps[slot]=9
            for name,_,width,_ in optimizer.COMPONENT_SPECS:
                optimizer._exp_avg[name].view(-1,19,width)[slot].fill_(1e-9)
                optimizer._exp_avg_sq[name].view(-1,19,width)[slot].fill_(1e-18)
            optimizer.set_resident_blocks([1]);optimizer.wait_for_state_encode([0])
            payload=cache.state_payloads[0][0]
            self.assertEqual(payload.qtile_size,2048)
            self.assertEqual((payload.fp16_fallback_tiles,payload.fp32_fallback_tiles),(0,0))
            expected=decode_state(payload)
            optimizer.set_resident_blocks([0]);slot=optimizer._block_to_slot[0]
            restored,step=optimizer._snapshot_slot_flat(0,slot)
            self.assertEqual(step,9)
            torch.testing.assert_close(restored,expected,rtol=0,atol=0)
        finally:optimizer.close()

    def test_optimizer_rejects_removed_modes_and_arbitrary_tile_size(self):
        optimizer=GPUResidentAdam(device='cpu')
        try:
            for mode in ('fp16','int8_dynamic','int8_calibrated'):
                with self.subTest(mode=mode),self.assertRaisesRegex(ValueError,'off or int8'):
                    optimizer.enable_state_extent(FakeExtentCache(),quantization=mode)
            with self.assertRaisesRegex(ValueError,'tile size 512'):
                optimizer.enable_state_extent(FakeExtentCache(),quantization='int8',qtile_size=8)
            with self.assertRaises(TypeError):
                optimizer.enable_state_extent(FakeExtentCache(),quantization='int8',codebook_path='/tmp/profile.json')
        finally:optimizer.close()


if __name__=='__main__':unittest.main()
