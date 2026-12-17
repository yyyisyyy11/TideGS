import hashlib
import json
from pathlib import Path
import shutil
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import torch

from storage.resident_optimizer_checkpoint import validate_resident_checkpoint
from strategies.tide_engine.gpu_resident_optimizer import GPUResidentAdam


def _gaussians(rows=4, device="cpu"):
    manager = SimpleNamespace(
        loaded_blocks=[2], block_to_gpu_slice={2: slice(0, rows)},
        local_to_global_idx=torch.arange(rows, device=device),
    )
    model = SimpleNamespace(gpu_working_set_manager=manager)
    for name, attr, width, _ in GPUResidentAdam.COMPONENT_SPECS:
        setattr(model, attr, torch.nn.Parameter(torch.zeros(rows, width, device=device)))
    model.optimizer = SimpleNamespace(columns_lr=torch.ones(6) * 0.01,
                                     param_groups=[dict(betas=(0.9, 0.999), eps=1e-8)])
    return model


def _step(optimizer, model, iteration):
    return optimizer.step(
        iteration=iteration, gaussians=model,
        sparse_grad_local_ids=torch.arange(model._xyz.shape[0], device=model._xyz.device),
        sparse_grad_components={
            name: torch.full((model._xyz.shape[0], width), iteration * 0.3, device=model._xyz.device)
            for name, _, width, _ in GPUResidentAdam.COMPONENT_SPECS
        },
    )


class ResidentOptimizerCheckpointTest(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required for the GPU checkpoint roundtrip")
    def test_cuda_roundtrip_next_update_matches_on_restored_stream(self):
        device = torch.device("cuda", torch.cuda.device_count() - 1)
        with torch.cuda.device(device), tempfile.TemporaryDirectory() as directory:
            original = GPUResidentAdam(block_size=4, device=device, update_clip_lr_multiple=4.1)
            original.set_resident_blocks([2, 3])
            model = _gaussians(rows=3, device=device)
            _step(original, model, 1)
            _step(original, model, 2)
            original._global_optimizer_step = 2
            metadata = original.export_persistent_state(directory)
            restored = GPUResidentAdam(block_size=4, device=device, update_clip_lr_multiple=4.1)
            # Restoration must complete all H2D/clear work before it returns,
            # including when its caller supplies a non-default CUDA stream.
            restore_stream = torch.cuda.Stream(device=device)
            with torch.cuda.stream(restore_stream):
                restored.restore_resident_checkpoint(metadata["manifest"])
            resumed_model = _gaussians(rows=3, device=device)
            for _, attr, _, _ in original.COMPONENT_SPECS:
                getattr(resumed_model, attr).data.copy_(getattr(model, attr).data)
            self.assertEqual(_step(restored, resumed_model, 3)["cold_rows"], 0)
            _step(original, model, 3)
            for name, attr, _, _ in original.COMPONENT_SPECS:
                self.assertEqual(restored._exp_avg[name].device, device)
                torch.testing.assert_close(getattr(model, attr), getattr(resumed_model, attr), rtol=0, atol=0)
                torch.testing.assert_close(original._exp_avg[name], restored._exp_avg[name], rtol=0, atol=0)
                torch.testing.assert_close(original._exp_avg_sq[name], restored._exp_avg_sq[name], rtol=0, atol=0)
            self.assertFalse(restored._persistent_state_enabled)
            self.assertIsNone(restored._ssd_state_store)

    def _populated(self):
        optimizer = GPUResidentAdam(block_size=4, device="cpu")
        optimizer.set_resident_blocks([2, 3])
        model = _gaussians(rows=3)
        _step(optimizer, model, 1)
        _step(optimizer, model, 2)
        optimizer._global_optimizer_step = 7
        return optimizer, model

    def test_resumed_next_update_matches_uninterrupted_and_eviction_still_discards(self):
        original, model = self._populated()
        with tempfile.TemporaryDirectory() as directory:
            metadata = original.export_persistent_state(directory)
            restored = GPUResidentAdam(block_size=4, device="cpu")
            restored.restore_resident_checkpoint(metadata["manifest"])
            self.assertEqual(restored._resident_blocks, {2, 3})
            self.assertEqual(restored._global_optimizer_step, 7)
            self.assertEqual(restored._slot_steps[restored._block_to_slot[2]], 2)
            self.assertEqual(restored._slot_row_counts[restored._block_to_slot[2]], 3)
            self.assertFalse(restored._slot_initialized[restored._block_to_slot[3]])
            self.assertFalse(restored._persistent_state_enabled)
            self.assertIsNone(restored._ssd_state_store)
            resumed_model = _gaussians(rows=3)
            for _, attr, _, _ in original.COMPONENT_SPECS:
                getattr(resumed_model, attr).data.copy_(getattr(model, attr).data)
            expected = _step(original, model, 3)
            actual = _step(restored, resumed_model, 3)
            self.assertEqual(actual["cold_rows"], 0)
            self.assertEqual(actual, expected)
            for name, attr, _, _ in original.COMPONENT_SPECS:
                torch.testing.assert_close(getattr(model, attr), getattr(resumed_model, attr), rtol=0, atol=0)
                torch.testing.assert_close(original._exp_avg[name], restored._exp_avg[name], rtol=0, atol=0)
                torch.testing.assert_close(original._exp_avg_sq[name], restored._exp_avg_sq[name], rtol=0, atol=0)
            restored.set_resident_blocks([3])
            restored.set_resident_blocks([2, 3])
            self.assertFalse(restored._slot_initialized[restored._block_to_slot[2]])
            self.assertEqual(restored._cpu_state_cache, {})
            self.assertEqual(_step(restored, resumed_model, 4)["cold_rows"], 3)

    def test_checkpoint_empty_and_uninitialized_sets_are_complete(self):
        for ids in ([], [2, 3]):
            with self.subTest(ids=ids), tempfile.TemporaryDirectory() as directory:
                optimizer = GPUResidentAdam(block_size=4, device="cpu")
                optimizer.set_resident_blocks(ids)
                metadata = optimizer.export_persistent_state(directory)
                self.assertTrue(metadata["optimizer_state_saved"])
                self.assertEqual(metadata["state_block_count"], 0)
                restored = GPUResidentAdam(block_size=4, device="cpu")
                restored.restore_resident_checkpoint(metadata["manifest"])
                self.assertEqual(restored._resident_blocks, set(ids))
                self.assertEqual(restored._logical_state_blocks, 0)

    def test_snapshot_portable_and_export_leaves_live_state_untouched(self):
        optimizer, _ = self._populated()
        pointers = {name: tensor.data_ptr() for name, tensor in optimizer._exp_avg.items()}
        slots = dict(optimizer._block_to_slot)
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "original"
            metadata = optimizer.export_persistent_state(source)
            self.assertEqual(optimizer._block_to_slot, slots)
            self.assertEqual({name: tensor.data_ptr() for name, tensor in optimizer._exp_avg.items()}, pointers)
            moved = Path(directory) / "moved"
            shutil.move(source, moved)
            manifest = validate_resident_checkpoint(moved / "optimizer_state_resident/manifest.json")
            self.assertEqual(manifest["resident_block_ids"], [2, 3])
            restored = GPUResidentAdam(block_size=4, device="cpu")
            restored.restore_resident_checkpoint(manifest["manifest"])

    def test_reexport_refuses_to_overwrite_committed_snapshot(self):
        optimizer, _ = self._populated()
        with tempfile.TemporaryDirectory() as directory:
            metadata = optimizer.export_persistent_state(directory)
            root = Path(metadata["manifest"]).parent
            hashes = {path.relative_to(root): hashlib.sha256(path.read_bytes()).hexdigest()
                      for path in root.rglob("*") if path.is_file()}
            optimizer._exp_avg["xyz"].fill_(9.0)
            with self.assertRaisesRegex(FileExistsError, "already exists"):
                optimizer.export_persistent_state(directory)
            self.assertEqual(hashes, {
                path.relative_to(root): hashlib.sha256(path.read_bytes()).hexdigest()
                for path in root.rglob("*") if path.is_file()
            })
            validate_resident_checkpoint(metadata["manifest"])

    def test_corrupted_payload_rejected_before_allocating_slots(self):
        optimizer, _ = self._populated()
        with tempfile.TemporaryDirectory() as directory:
            metadata = optimizer.export_persistent_state(directory)
            path = Path(metadata["manifest"]).parent / metadata["blocks"]["2"]["path"]
            data = bytearray(path.read_bytes())
            data[len(data) // 2] ^= 1
            path.write_bytes(data)
            # Cross-rank startup defers the large payload read; the owner's
            # strict restore below must still detect the corruption.
            snapshot = validate_resident_checkpoint(metadata["manifest"], verify_payloads=False)
            self.assertEqual(snapshot["state_block_count"], 1)
            restored = GPUResidentAdam(block_size=4, device="cpu")
            with self.assertRaisesRegex(ValueError, "checksum"):
                restored.restore_resident_checkpoint(metadata["manifest"])
            self.assertEqual(restored._allocated_slots, 0)

    def _three_block_snapshot(self, directory):
        optimizer = GPUResidentAdam(block_size=4, device="cpu")
        optimizer.set_resident_blocks([0, 1, 2, 3])
        optimizer._global_optimizer_step = 7
        for block in range(3):
            slot = optimizer._block_to_slot[block]
            optimizer._slot_steps[slot] = block + 1
            optimizer._slot_initialized[slot] = True
            optimizer._slot_row_counts[slot] = block + 1
            for name in optimizer._exp_avg:
                optimizer._exp_avg[name].view(-1, 4, optimizer._exp_avg[name].shape[1])[slot].fill_(block + 1)
                optimizer._exp_avg_sq[name].view(-1, 4, optimizer._exp_avg_sq[name].shape[1])[slot].fill_(block + 2)
        return optimizer.export_persistent_state(directory)

    def _assert_unpublished(self, optimizer):
        self.assertEqual(optimizer._allocated_slots, 0)
        self.assertEqual(optimizer._resident_blocks, set())
        self.assertFalse(optimizer._residency_corrupted)
        self.assertEqual(optimizer._exp_avg, {})
        self.assertEqual(optimizer._exp_avg_sq, {})
        self.assertEqual(optimizer._block_to_slot, {})
        self.assertEqual(optimizer._slot_to_block, [])
        self.assertIsNone(optimizer._bias_correction1)
        self.assertIsNone(optimizer._denom_scale)
        self.assertEqual(getattr(optimizer, "_global_optimizer_step", 0), 0)
        self.assertEqual(optimizer._storage_version, 0)
        self.assertEqual(optimizer._slot_map_version, 0)

    def test_last_of_three_corrupt_blocks_leaves_target_unpublished(self):
        for failure in ('checksum', 'deserialize', 'shape/dtype'):
            with self.subTest(failure=failure), tempfile.TemporaryDirectory() as directory:
                metadata = self._three_block_snapshot(directory)
                manifest_path = Path(metadata['manifest'])
                path = manifest_path.parent / metadata['blocks']['2']['path']
                if failure == 'shape/dtype':
                    state = torch.load(path, weights_only=True)
                    state['exp_avg']['xyz'] = torch.zeros(1, 3)
                    torch.save(state, path)
                elif failure == 'deserialize':
                    path.write_bytes(b'not a torch archive')
                else:
                    raw = bytearray(path.read_bytes())
                    raw[len(raw) // 2] ^= 1
                    path.write_bytes(raw)
                if failure != 'checksum':
                    manifest = json.loads(manifest_path.read_text())
                    manifest['blocks']['2'].update(
                        bytes=path.stat().st_size, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
                    manifest['optimizer_state_bytes'] = sum(entry['bytes'] for entry in manifest['blocks'].values())
                    manifest_path.write_text(json.dumps(manifest))
                target = GPUResidentAdam(block_size=4, device='cpu')
                with mock.patch('storage.resident_optimizer_checkpoint.torch.load',
                                wraps=torch.load) as load:
                    if failure == 'deserialize':
                        with self.assertRaises(Exception):
                            target.restore_resident_checkpoint(metadata['manifest'])
                    else:
                        with self.assertRaisesRegex(ValueError, failure):
                            target.restore_resident_checkpoint(metadata['manifest'])
                self.assertEqual(load.call_count, 2 if failure == 'checksum' else 3)
                self._assert_unpublished(target)

    def test_restore_reads_and_deserializes_each_block_once_without_toctou(self):
        for mutate_after_read in (False, True):
            with self.subTest(mutate_after_read=mutate_after_read), tempfile.TemporaryDirectory() as directory:
                metadata = self._three_block_snapshot(directory)
                root = Path(metadata['manifest']).parent
                paths = { (root / entry['path']).resolve() for entry in metadata['blocks'].values() }
                reads = {path: 0 for path in paths}
                read_bytes = Path.read_bytes

                def read_then_mutate(path):
                    raw = read_bytes(path)
                    if path in reads:
                        reads[path] += 1
                        if mutate_after_read:
                            changed = bytearray(raw)
                            changed[len(changed) // 2] ^= 1
                            path.write_bytes(changed)
                    return raw

                target = GPUResidentAdam(block_size=4, device='cpu')
                with mock.patch.object(Path, 'read_bytes', read_then_mutate), mock.patch(
                        'storage.resident_optimizer_checkpoint.torch.load', wraps=torch.load) as load:
                    target.restore_resident_checkpoint(metadata['manifest'])
                self.assertEqual(set(reads.values()), {1})
                self.assertEqual(load.call_count, 3)
                for call in load.call_args_list:
                    self.assertTrue(hasattr(call.args[0], 'getvalue'))
                self.assertEqual(target._resident_blocks, {0, 1, 2, 3})
                self.assertFalse(target._slot_initialized[target._block_to_slot[3]])
                for block in range(3):
                    slot = target._block_to_slot[block]
                    rows = block + 1
                    for moment, base in ((target._exp_avg, block + 1), (target._exp_avg_sq, block + 2)):
                        for tensor in moment.values():
                            view = tensor.view(-1, 4, tensor.shape[1])[slot]
                            self.assertTrue(torch.all(view[:rows] == base))
                            self.assertTrue(torch.all(view[rows:] == 0))

    def test_restore_sync_and_copy_failures_leave_target_unpublished(self):
        with tempfile.TemporaryDirectory() as directory:
            metadata = self._three_block_snapshot(directory)
            for failure in ('sync', 'copy'):
                with self.subTest(failure=failure):
                    target = GPUResidentAdam(block_size=4, device='cpu')
                    patch = (mock.patch.object(target, '_finish_state_stream', side_effect=RuntimeError('sync'))
                             if failure == 'sync' else mock.patch.object(
                                 torch.Tensor, 'copy_', side_effect=RuntimeError('copy')))
                    with patch, self.assertRaisesRegex(RuntimeError, failure):
                        target.restore_resident_checkpoint(metadata['manifest'])
                    self._assert_unpublished(target)

    def test_ownership_precheck_precedes_all_payload_reads(self):
        with tempfile.TemporaryDirectory() as directory:
            metadata = self._three_block_snapshot(directory)
            target = GPUResidentAdam(block_size=4, device='cpu')
            target.bind_block_owner([0, 0, 0, 1], owner_rank=0)
            read_bytes = Path.read_bytes
            reads = []

            def record_read(path):
                reads.append(path)
                return read_bytes(path)

            with mock.patch.object(Path, 'read_bytes', record_read):
                with self.assertRaisesRegex(ValueError, 'owned'):
                    target.restore_resident_checkpoint(metadata['manifest'])
            self.assertEqual(reads, [Path(metadata['manifest']).resolve()])
            self._assert_unpublished(target)

    def test_invalid_topology_rejected_even_with_matching_checksum(self):
        optimizer, _ = self._populated()
        with tempfile.TemporaryDirectory() as directory:
            metadata = optimizer.export_persistent_state(directory)
            manifest_path = Path(metadata["manifest"])
            manifest = json.loads(manifest_path.read_text())
            entry = manifest["blocks"]["2"]
            path = manifest_path.parent / entry["path"]
            payload = torch.load(path, weights_only=True)
            payload["exp_avg"]["xyz"] = torch.zeros(1, 3)
            torch.save(payload, path)
            entry.update(bytes=path.stat().st_size, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
            # Keep aggregate serialized size valid so this fixture reaches topology validation.
            manifest["optimizer_state_bytes"] = sum(block["bytes"] for block in manifest["blocks"].values())
            manifest_path.write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "shape/dtype"):
                validate_resident_checkpoint(manifest_path)

    def test_reject_owner_and_layout_mismatch_and_initialized_restore(self):
        optimizer, _ = self._populated()
        with tempfile.TemporaryDirectory() as directory:
            metadata = optimizer.export_persistent_state(directory)
            restored = GPUResidentAdam(block_size=8, device="cpu")
            with self.assertRaisesRegex(ValueError, "block_size"):
                restored.restore_resident_checkpoint(metadata["manifest"])
            restored = GPUResidentAdam(block_size=4, device="cpu")
            restored.bind_block_owner([0, 0, 1, 0], owner_rank=0)
            with self.assertRaisesRegex(ValueError, "owned"):
                restored.restore_resident_checkpoint(metadata["manifest"])
            restored = GPUResidentAdam(block_size=4, device="cpu")
            restored.set_resident_blocks([2])
            with self.assertRaisesRegex(RuntimeError, "before residency"):
                restored.restore_resident_checkpoint(metadata["manifest"])

    def test_inconsistent_manifest_rejected(self):
        optimizer, _ = self._populated()
        mutations = (
            lambda manifest: manifest.update(resident_block_ids=[3]),
            lambda manifest: manifest.update(resident_block_ids=[2, 2, 3]),
            lambda manifest: manifest.update(global_optimizer_step=1),
            lambda manifest: manifest.update(optimizer_state_bytes=0),
            lambda manifest: manifest["blocks"]["2"].update(row_count=5),
            lambda manifest: manifest["blocks"]["2"].update(path="../outside.pt"),
        )
        for mutation in mutations:
            with self.subTest(mutation=mutation), tempfile.TemporaryDirectory() as directory:
                metadata = optimizer.export_persistent_state(directory)
                path = Path(metadata["manifest"])
                manifest = json.loads(path.read_text())
                mutation(manifest)
                path.write_text(json.dumps(manifest))
                with self.assertRaises(ValueError):
                    validate_resident_checkpoint(path)



if __name__ == "__main__":
    unittest.main()
