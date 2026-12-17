"""CPU storage transactions, failure isolation and immutable snapshot regressions."""
import errno
import json
import os
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch

from storage.log_storage_manager import LogStorageManager
from storage.inplace_storage import maximum_state_bytes, pread_all
from storage.state_quantization import (
    CODEC_FP16, CODEC_FP32, StatePayload, encode_state, decode_state,
)
from storage.compaction_scheduler import run_compaction_maintenance
from tests.helpers.legacy_state_quantization_reference import encode_state as encode_legacy
from tests.helpers.legacy_calibrated_quantization_reference import encode_calibrated


class InplaceStorageTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.managers = []
        self.storage = self.make("cache")
        self.base = torch.arange(24, dtype=torch.float32).reshape(8, 3).numpy().tobytes()
        self.storage.file_paths[0].write_bytes(self.base)

    def tearDown(self):
        for storage in self.managers:
            storage.close()
        self.temp.cleanup()

    def make(self, name, mode="inplace", **kwargs):
        storage = LogStorageManager(str(self.root / name), 2, 4, point_dim=3,
                                    mode=mode, verbose=False, idle_compaction_seconds=0, **kwargs)
        self.managers.append(storage)
        return storage

    @staticmethod
    def block(value, rows=2):
        return torch.full((rows, 3), float(value))

    @staticmethod
    def state(value=1, rows=2):
        x = torch.full((rows, 118), float(value))
        x[:, 59:] = abs(value)
        return x

    @staticmethod
    def calibrated(state):
        from storage.state_calibrated_quantization import profile_from_tables
        from storage.state_fixed_codebook import get_fixed_profile
        profile = profile_from_tables(get_fixed_profile().tables)
        return encode_calibrated(state, profile=profile)

    def snapshot(self, name="snapshot"):
        return self.storage.export_index_manifest(self.root / name / "index.json",
                                                  self.root / name / "patches")

    def test_default_slots_are_stable_bounded_and_base_is_immutable(self):
        self.assertEqual(self.storage.mode, "inplace")
        self.storage.write_blocks({2: self.block(1), 0: self.block(1)})
        locations = {i: loc.offset for i, loc in self.storage.index.items() if loc.file_id != 0}
        initial_size = self.storage._live_path.stat().st_size
        for step in range(2, 22):
            self.storage.write_patch({2: self.block(step), 0: self.block(step)})
        self.assertEqual(initial_size, self.storage._live_path.stat().st_size)
        self.assertEqual(locations, {i: self.storage.index[i].offset for i in locations})
        self.assertEqual(self.storage.file_paths[0].read_bytes(), self.base)
        self.assertEqual(len(list((self.root / "cache").glob("live_*.bin"))), 1)
        stats = self.storage.get_stats()
        self.assertEqual(stats["slot_count"], 2)
        self.assertEqual(stats["num_patches"], 0)
        self.assertEqual(stats["stale_patch_size_mb"], 0)
        self.assertEqual(stats["writeback_bytes"], 21 * 2 * 2 * 3 * 4)
        self.assertEqual(self.storage.parameter_slot_bytes % 4096, 0)
        self.assertEqual(self.storage.state_slot_bytes % 4096, 0)
        self.assertLessEqual(stats["mutable_physical_bytes"], stats["mutable_logical_bytes"])

    def test_variable_payload_and_tail_all_supported_codecs(self):
        state = self.state()
        # Include historical arbitrary small tiles and calibrated self-contained LUT.
        payloads = [
            StatePayload(CODEC_FP32, 2, 2 * 118 * 4, state.numpy().tobytes()),
            StatePayload(CODEC_FP16, 2, 2 * 118 * 4, state.half().numpy().tobytes()),
            encode_state(state), encode_state(self.state(0)),
            encode_legacy(state, qtile_size=1), self.calibrated(state),
        ]
        # An explicit wide slot tests historical codecs as runtime inputs;
        # ordinary training reserves only its configured codec upper bound.
        self.storage = self.make("wide_codec", state_slot_bytes=max(len(p.payload) for p in payloads))
        offset = None
        for step, payload in enumerate(payloads):
            self.storage.write_blocks({0: self.block(step)}, block_states={0: (payload, step)})
            location = self.storage.index[0]
            if offset is None:
                offset = location.offset
            self.assertEqual(location.offset, offset)
            record = self.storage.read_block_states([0])[0]
            self.assertEqual(record["payload"].payload, payload.payload)
            self.assertEqual(record["payload"].codec, payload.codec)
            self.assertEqual(record["step"], step)
            self.assertEqual(record["version"], step + 1)
            self.assertLessEqual(len(payload.payload), self.storage.state_slot_bytes)
            torch.testing.assert_close(decode_state(record["payload"]), decode_state(payload))
        tail = encode_state(self.state(rows=1))
        self.storage.write_blocks({3: self.block(9, rows=1)}, block_states={3: (tail, 8)})
        self.assertEqual(tuple(self.storage.read_blocks([3])[3].shape), (1, 3))
        manifest = self.snapshot()
        loaded = self.make("tail_reload")
        loaded.load_index_manifest(self.root / "snapshot/index.json")
        self.assertEqual(tuple(loaded.read_blocks([3])[3].shape), (1, 3))
        self.assertEqual(loaded.read_block_states([3])[3]["payload"].payload, tail.payload)
        self.assertEqual(manifest["state_codec"], "mixed")

    def test_prevalidation_is_entire_batch_and_versions_are_paired(self):
        self.storage.write_blocks({0: self.block(5)}, block_versions={0: 5},
                                  block_states={0: (self.state(5), 5)})
        before = self.storage._live_path.read_bytes()
        with self.assertRaises(ValueError):
            self.storage.write_blocks({0: self.block(6), 1: self.block(6)},
                                      block_states={1: (self.state(rows=1), 6)})
        self.assertEqual(before, self.storage._live_path.read_bytes())
        self.assertEqual(self.storage.get_block_versions([0]), {0: 5})
        self.assertEqual(self.storage.write_blocks({0: self.block(4)}, block_versions={0: 4}), -1)
        self.assertEqual(self.storage.read_block_states([0])[0]["version"], 5)
        self.assertFalse(self.storage.get_stats()["failed"])

    def test_short_writes_retry_and_one_fsync_per_batch(self):
        original = os.pwrite
        offsets = []
        def short(fd, data, offset):
            offsets.append(offset)
            return original(fd, data[:7], offset)
        with mock.patch("os.pwrite", side_effect=short), mock.patch("os.fsync", wraps=os.fsync) as sync:
            self.storage.write_blocks({2: self.block(2), 0: self.block(1)},
                                      block_states={0: (self.state(), 1)})
            self.assertEqual(sync.call_count, 1)
        self.assertGreater(len(offsets), 3)
        self.assertEqual(offsets, sorted(offsets))
        torch.testing.assert_close(self.storage.read_blocks([0])[0], self.block(1))

    def test_pread_all_retries_short_reads_and_interrupts(self):
        with mock.patch("storage.inplace_storage.os.pread", side_effect=[
            InterruptedError(), b"ab", InterruptedError(), b"c", b"def",
        ]) as read:
            self.assertEqual(pread_all(123, 6, 17), b"abcdef")
        self.assertEqual(read.call_args_list, [
            mock.call(123, 6, 17), mock.call(123, 6, 17),
            mock.call(123, 4, 19), mock.call(123, 4, 19), mock.call(123, 3, 20),
        ])

    def test_pread_all_rejects_unexpected_eof_and_propagates_io_errors(self):
        with mock.patch("storage.inplace_storage.os.pread", side_effect=[b"ab", b""]):
            with self.assertRaises(EOFError):
                pread_all(123, 3, 17)
        error = OSError(errno.EIO, "read failed")
        with mock.patch("storage.inplace_storage.os.pread", side_effect=error):
            with self.assertRaises(OSError) as raised:
                pread_all(123, 1, 17)
        self.assertIs(raised.exception, error)
        with mock.patch("storage.inplace_storage.os.pread") as read:
            self.assertEqual(pread_all(123, 0, 17), b"")
            read.assert_not_called()

    def test_live_state_reads_reuse_fd_without_open_or_seek(self):
        payload = encode_state(self.state())
        self.storage.write_blocks({0: self.block(1), 2: self.block(2)},
                                  block_states={0: (payload, 7), 2: (self.state(2), 8)})
        fd = self.storage._live_fd
        os.lseek(fd, 13, os.SEEK_SET)
        with mock.patch("builtins.open", side_effect=AssertionError("unexpected open")), \
                mock.patch("os.open", side_effect=AssertionError("unexpected os.open")), \
                mock.patch("storage.log_storage_manager.pread_all", wraps=pread_all) as read:
            for _ in range(2):
                records = self.storage.read_block_states([2, 0])
                self.assertEqual(records[0]["payload"].payload, payload.payload)
                self.assertEqual((records[0]["step"], records[2]["step"]), (7, 8))
                torch.testing.assert_close(records[2]["tensor"], self.state(2))
        self.assertEqual(read.call_count, 4)
        for call in read.call_args_list:
            self.assertEqual(call.args[0], fd)
        self.assertEqual(os.lseek(fd, 0, os.SEEK_CUR), 13)
        self.assertEqual(self.storage._live_fd, fd)

    def test_live_state_reads_fall_back_when_fd_is_not_open(self):
        self.storage.write_blocks({0: self.block(1)}, block_states={0: (self.state(), 7)})
        os.close(self.storage._live_fd)
        self.storage._live_fd = None
        with mock.patch("builtins.open", wraps=open) as opened, \
                mock.patch("storage.log_storage_manager.pread_all") as read:
            record = self.storage.read_block_states([0])[0]
        opened.assert_called_once_with(self.storage._live_path, "rb")
        read.assert_not_called()
        self.assertEqual(record["step"], 7)
        torch.testing.assert_close(record["tensor"], self.state())

    def test_close_releases_live_fd_and_is_repeatable(self):
        self.storage.write_blocks({0: self.block(1)})
        fd = self.storage._live_fd
        self.storage.close()
        self.assertIsNone(self.storage._live_fd)
        with self.assertRaises(OSError) as raised:
            os.fstat(fd)
        self.assertEqual(raised.exception.errno, errno.EBADF)
        with mock.patch("storage.log_storage_manager.os.close") as close:
            self.storage.close()
        close.assert_not_called()

    def test_close_waits_for_live_state_reader_and_rejects_later_reads(self):
        state = self.state(3)
        payload = StatePayload(CODEC_FP32, 2, state.numel() * 4,
                               state.numpy().tobytes())
        self.storage.write_blocks({0: self.block(1)}, block_states={0: (payload, 7)})
        started, release, closed = threading.Event(), threading.Event(), threading.Event()
        records, errors = {}, []

        def slow_read(fd, size, offset):
            started.set()
            if not release.wait(5):
                raise TimeoutError("state reader was not released")
            return pread_all(fd, size, offset)

        def reader():
            try:
                records.update(self.storage.read_block_states([0]))
            except Exception as exc:
                errors.append(exc)

        def closer():
            try:
                self.storage.close()
            except Exception as exc:
                errors.append(exc)
            finally:
                closed.set()

        read_thread = threading.Thread(target=reader)
        close_thread = threading.Thread(target=closer)
        with mock.patch("storage.log_storage_manager.pread_all", side_effect=slow_read):
            read_thread.start()
            try:
                self.assertTrue(started.wait(3))
                close_thread.start()
                deadline = time.monotonic() + 3
                while not self.storage._storage_rwlock.waiting_writers:
                    if closed.wait(0.001) or time.monotonic() >= deadline:
                        break
                self.assertEqual(self.storage._storage_rwlock.waiting_writers, 1)
                self.assertFalse(closed.is_set())
            finally:
                release.set()
                read_thread.join(3)
                if close_thread.ident is not None:
                    close_thread.join(3)
        self.assertFalse(read_thread.is_alive())
        self.assertFalse(close_thread.is_alive())
        self.assertEqual(errors, [])
        self.assertTrue(closed.is_set())
        self.assertEqual(records[0]["payload"].payload, payload.payload)
        self.assertEqual(records[0]["step"], 7)
        torch.testing.assert_close(records[0]["tensor"], state, rtol=0, atol=0)
        self.assertIsNone(self.storage._live_fd)
        self.assertEqual(self.storage.get_stats()["storage_mode"], "inplace")
        for action in (lambda: self.storage.read_block_states([0]),
                       self.storage.assert_healthy):
            with self.assertRaisesRegex(RuntimeError, "^LogStorageManager is closed$"):
                action()

    def test_enospc_zero_write_and_fsync_failure_are_fail_stop(self):
        for index, kind in enumerate(("enospc", "zero", "fsync")):
            with self.subTest(kind=kind):
                storage = self.make(f"failure_{index}")
                storage.write_blocks({0: self.block(1)})
                previous_version = storage.index[0].version
                if kind == "fsync":
                    patch = mock.patch("os.fsync", side_effect=OSError(errno.EIO, "fsync failed"))
                elif kind == "zero":
                    patch = mock.patch("os.pwrite", return_value=0)
                else:
                    patch = mock.patch("os.pwrite", side_effect=OSError(errno.ENOSPC, "disk full"))
                with patch, self.assertRaises(OSError):
                    storage.write_blocks({0: self.block(2)})
                self.assertEqual(storage.index[0].version, previous_version)
                for action in (lambda: storage.read_blocks([0]),
                               lambda: storage.read_block_states([0]),
                               lambda: storage.write_blocks({0: self.block(3)}),
                               lambda: storage.export_index_manifest(self.root / "bad/index.json", self.root / "bad/patches")):
                    with self.assertRaisesRegex(RuntimeError, "fail-stop"):
                        action()

    def test_failed_second_write_does_not_publish_any_version(self):
        self.storage.write_blocks({0: self.block(1), 1: self.block(1)})
        original = os.pwrite
        calls = 0
        def interrupted_batch(fd, data, offset):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise OSError(errno.ENOSPC, "full after first block")
            return original(fd, data, offset)
        with mock.patch("os.pwrite", side_effect=interrupted_batch), self.assertRaises(OSError):
            self.storage.write_blocks({0: self.block(2), 1: self.block(2)})
        self.assertEqual([self.storage.index[i].version for i in (0, 1)], [1, 1])
        with self.assertRaises(RuntimeError):
            self.storage.read_blocks([0])

    def test_readers_wait_only_for_matching_block_and_see_published_bytes(self):
        self.storage.write_blocks({0: self.block(1), 1: self.block(1)})
        started, release, read_done = threading.Event(), threading.Event(), threading.Event()
        original = os.pwrite
        errors, result = [], {}
        def slow(fd, data, offset):
            count = original(fd, data, offset)
            started.set()
            if not release.wait(5):
                raise RuntimeError("test writer timeout")
            return count
        def writer():
            try:
                self.storage.write_blocks({0: self.block(2)})
            except Exception as exc:
                errors.append(exc)
        def reader():
            try:
                result.update(self.storage.read_blocks_with_versions([0])[1])
            except Exception as exc:
                errors.append(exc)
            finally:
                read_done.set()
        with mock.patch("os.pwrite", side_effect=slow):
            w = threading.Thread(target=writer); w.start()
            self.assertTrue(started.wait(3))
            r = threading.Thread(target=reader); r.start()
            # Unrelated block stays readable while block zero is physically half a transaction.
            torch.testing.assert_close(self.storage.read_blocks([1])[1], self.block(1))
            self.assertFalse(read_done.wait(0.03))
            release.set(); w.join(3); r.join(3)
        self.assertFalse(errors)
        self.assertTrue(read_done.is_set())
        self.assertEqual(result, {0: 2})
        torch.testing.assert_close(self.storage.read_blocks([0])[0], self.block(2))

    def test_snapshot_is_packed_independent_and_restores_exact_payload(self):
        payload = encode_state(self.state())
        self.storage.write_blocks({0: self.block(2)}, block_states={0: (payload, 17)})
        manifest = self.snapshot()
        path = Path(manifest["files"]["1"]["path"])
        original = path.read_bytes()
        self.assertTrue(path.name.startswith("patch_"))
        self.assertEqual(len(original), 24 + len(payload.payload))
        self.assertNotEqual(os.stat(path).st_ino, os.stat(self.storage._live_path).st_ino)
        self.assertEqual(manifest["patch_file_mode"], "copy")
        self.assertEqual(manifest["linked_patch_bytes"], 0)
        self.storage.write_blocks({0: self.block(9)}, block_states={0: (self.state(9), 18)})
        self.assertEqual(path.read_bytes(), original)
        loaded = self.make("restored")
        loaded.load_index_manifest(self.root / "snapshot/index.json")
        record = loaded.read_block_states([0])[0]
        self.assertEqual(record["payload"].payload, payload.payload)
        self.assertEqual((record["step"], record["version"]), (17, 1))
        loaded.write_blocks({0: self.block(12)})
        self.assertEqual(path.read_bytes(), original)

    def test_old_append_manifest_import_and_reimport_are_private(self):
        old = self.make("append", "append")
        old.file_paths[0].write_bytes(self.base)
        payload = encode_legacy(self.state(), qtile_size=1)
        old.write_patch({0: self.block(7)}, block_versions={0: 9}, block_states={0: (payload, 33)})
        old.export_index_manifest(self.root / "old/index.json", self.root / "old/patches")
        self.storage.load_index_manifest(self.root / "old/index.json")
        first_path = self.storage._live_path
        self.assertEqual(self.storage.read_block_states([0])[0]["payload"].payload, payload.payload)
        self.assertEqual(self.storage.get_block_versions([0]), {0: 9})
        self.storage.write_blocks({1: self.block(12)})
        self.storage.load_index_manifest(self.root / "old/index.json")
        self.assertNotEqual(first_path, self.storage._live_path)
        self.assertEqual(set(self.storage._slots), {0})
        self.assertEqual(self.storage.get_block_versions([1]), {1: 0})
        torch.testing.assert_close(self.storage.read_blocks([0])[0], self.block(7))

    def test_all_compaction_entry_points_are_noop(self):
        self.storage.write_blocks({0: self.block(1)})
        before = self.storage._live_path.read_bytes()
        self.assertFalse(self.storage.compact_patches(min_patches=1, force=True))
        self.assertFalse(self.storage.maybe_compact(min_patches=1, force=True))
        self.assertFalse(self.storage.compact(min_patches=1))
        self.assertEqual(self.storage.compact_for_checkpoint(min_patches=1), 0)
        self.assertEqual(self.storage.estimate_next_compaction_output_bytes(min_patches=1), 0)
        self.assertEqual(before, self.storage._live_path.read_bytes())
        self.assertFalse(list((self.root / "cache").glob("patch_*.bin")))

    def test_periodic_compaction_skips_even_collectives_but_shutdown_drains(self):
        context = SimpleNamespace(rank=0, all_gather_object=mock.Mock(side_effect=lambda x: [x]), barrier=mock.Mock())
        adapter = SimpleNamespace(storage=self.storage, drain_storage_writebacks=mock.Mock(),
                                  flush_dirty_cache_to_storage=mock.Mock(), wait_for_storage_reads=mock.Mock())
        kwargs = dict(context=context, storage_adapter=adapter, iteration=10, periodic_iteration=10,
                      target_patch_files=1, rank_concurrency=1)
        self.assertIsNone(run_compaction_maintenance(**kwargs))
        context.all_gather_object.assert_not_called()
        adapter.drain_storage_writebacks.assert_not_called()
        self.assertIsNone(run_compaction_maintenance(**kwargs, forced_trigger="shutdown", flush_dirty_cache=True))
        adapter.flush_dirty_cache_to_storage.assert_called_once()

    @mock.patch("torch.cuda.nvtx.range_push")
    @mock.patch("torch.cuda.nvtx.range_pop")
    def test_cache_ram_flushing_paths_and_async_failure_propagate(self, _pop, _push):
        from storage.tiered_cache_manager import TieredCacheManager
        cache = TieredCacheManager(self.storage, max_ram_gb=0.01, block_size=2, point_dim=3, verbose=False)
        try:
            cache.upsert_dirty_blocks({0: self.block(3)}, clone=True)
            torch.testing.assert_close(cache.prefetch([0])[0], self.block(3))
            with cache.cache_lock:
                cache.cache_data.pop(0, None)
            with cache.flushing_lock:
                cache.flushing_buffer[0] = (self.block(4), time.time(), 1)
            torch.testing.assert_close(cache.prefetch([0])[0], self.block(4))
            cache.upsert_dirty_blocks({1: self.block(5)}, clone=True)
            with mock.patch("os.pwrite", side_effect=OSError(errno.ENOSPC, "disk full")):
                cache.submit_dirty_blocks([1])
                cache.flush_queue.join()
            with self.assertRaisesRegex(RuntimeError, "fail-stop"):
                cache.prefetch([0])  # A RAM hit must still surface background failure.
            with self.assertRaisesRegex(RuntimeError, "fail-stop"):
                cache.flush_all_dirty()
        finally:
            cache.sync_running = cache.flush_running = cache.future_prefetch_running = False
            for thread in (cache.sync_thread, cache.flush_thread, cache.future_prefetch_thread):
                if thread is not None:
                    thread.join(2)

    def test_real_rank_snapshots_preserve_owner_merge_and_eval(self):
        import hashlib
        import numpy as np
        from tests.test_merge_distributed_checkpoint import _make, _read_block
        from tools import merge_distributed_checkpoint as merge, eval_protocol
        checkpoint, owner, _ = _make(self.root / "distributed")
        root_manifest_path = checkpoint / "pure_ssd_distributed_checkpoint.json"
        root_manifest = json.loads(root_manifest_path.read_text())
        hashes, expected_states = [], {}
        for rank in range(2):
            rank_dir = checkpoint / f"rank_{rank}"
            rank_manifest_path = rank_dir / "pure_ssd_checkpoint.json"
            rank_manifest = json.loads(rank_manifest_path.read_text())
            storage = LogStorageManager(str(self.root / f"rank_runtime_{rank}"), 4, 6,
                                        point_dim=59, verbose=False)
            self.managers.append(storage)
            storage.load_index_manifest(rank_manifest["storage_index"])
            ids = [i for i in range(6) if owner[i] == rank]
            blocks = storage.read_blocks(ids)
            states = {i: (encode_state(self.state(rows=blocks[i].shape[0])), 15) for i in ids}
            expected_states.update({i: state[0].payload for i, state in states.items()})
            storage.write_blocks(blocks, block_states=states)
            index_path = rank_dir / "packed/index.json"
            patches_dir = rank_dir / "packed/patches"
            exported = storage.export_index_manifest(index_path, patches_dir)
            self.assertEqual(set(storage._slots), set(ids))
            rank_manifest.update(storage_index=str(index_path), patches_dir=str(patches_dir),
                                 patch_files=exported["patch_files"], patch_bytes=exported["patch_bytes"],
                                 patch_file_mode=exported["patch_file_mode"])
            rank_manifest_path.write_text(json.dumps(rank_manifest))
            hashes.append(hashlib.sha256(rank_manifest_path.read_bytes()).hexdigest())
            status = eval_protocol.checkpoint_status(rank_dir)
            self.assertTrue(status["complete"], status["reasons"])
            storage.write_blocks({i: value + 1000 for i, value in blocks.items()})
        root_manifest["rank_manifest_sha256"] = hashes
        root_manifest_path.write_text(json.dumps(root_manifest))
        output = self.root / "merged"
        self.assertEqual(merge.main(["--input", str(checkpoint), "--output", str(output)]), 0)
        status = eval_protocol.checkpoint_status(output)
        self.assertTrue(status["complete"], status["reasons"])
        merged_manifest = json.loads((output / "pure_ssd_checkpoint.json").read_text())
        index = json.loads(Path(merged_manifest["storage_index"]).read_text())
        for block_id in range(6):
            self.assertTrue(np.all(_read_block(output / "pure_ssd_checkpoint.json", block_id)
                                   == 100 * owner[block_id] + block_id))
            extent = index["index"][str(block_id)]["state"]
            with open(index["files"][str(extent["file_id"])]["path"], "rb") as handle:
                handle.seek(extent["offset"])
                self.assertEqual(handle.read(extent["size"]), expected_states[block_id])

    def test_runtime_capacity_is_compact_and_oversize_is_rejected_before_write(self):
        from storage.inplace_storage import align4096
        fixed = self.make("fixed_capacity", state_codec="int8")
        self.assertEqual(fixed.state_slot_bytes, align4096(maximum_state_bytes(2, "int8")))
        oversized = encode_legacy(self.state(), qtile_size=1)
        with self.assertRaisesRegex(ValueError, "capacity"):
            fixed.write_blocks({0: self.block(2)}, block_states={0: (oversized, 1)})
        self.assertFalse(fixed._slots)
        self.assertFalse(fixed._live_path.exists())
        self.assertFalse(fixed.get_stats()["failed"])
        without_state = self.make("no_state", state_codec="none")
        self.assertEqual(without_state.state_slot_bytes, 0)
        self.assertEqual(without_state.slot_bytes, without_state.parameter_slot_bytes)

    def test_import_spans_multiple_batches_without_moving_prior_slots(self):
        source = LogStorageManager(str(self.root / "many_source"), 2, 65, point_dim=3,
                                   verbose=False, mode="append")
        target = LogStorageManager(str(self.root / "many_target"), 2, 65, point_dim=3,
                                   verbose=False)
        self.managers.extend((source, target))
        payload = encode_state(self.state())
        blocks = {i: self.block(i) for i in range(65)}
        source.write_blocks(blocks, block_versions={i: i + 1 for i in blocks},
                            block_states={i: (payload, i + 9) for i in blocks})
        index = self.root / "many_checkpoint/index.json"
        source.export_index_manifest(index, self.root / "many_checkpoint/patches")
        target.load_index_manifest(index)
        self.assertEqual(len(target._slots), 65)
        self.assertEqual(target._live_path.stat().st_size, 65 * target.slot_bytes)
        states = target.read_block_states(list(blocks))
        actual = target.read_blocks(list(blocks))
        for block_id in blocks:
            self.assertEqual(target._slots[block_id], block_id * target.slot_bytes)
            self.assertEqual(states[block_id]["payload"].payload, payload.payload)
            self.assertEqual(states[block_id]["step"], block_id + 9)
            self.assertEqual(states[block_id]["version"], block_id + 1)
            torch.testing.assert_close(actual[block_id], blocks[block_id])

    def test_ply_export_reads_checkpoint_without_mutating_shared_base(self):
        import numpy as np
        from tools.export_pure_ssd_checkpoint_to_ply import export_checkpoint_to_ply, ssd_rows_to_ply_rows

        base_dir = self.root / "shared_export_base"
        storage = LogStorageManager(str(base_dir), 2, 2, point_dim=59,
                                    verbose=False, mode="append")
        self.managers.append(storage)
        original = torch.arange(4 * 59, dtype=torch.float32).reshape(4, 59)
        storage.file_paths[0].write_bytes(original.numpy().tobytes())
        updated = torch.full((2, 59), 3.0)
        storage.write_blocks({0: updated})
        checkpoint = self.root / "ply_checkpoint"
        index = checkpoint / "storage_index.json"
        storage.export_index_manifest(index, checkpoint / "patches")
        envelope = {"base_file": str(storage.file_paths[0]), "storage_index": str(index),
                    "block_size": 2, "num_blocks": 2, "total_points": 4, "param_dim": 59}
        before = {path: path.read_bytes() for directory in (base_dir, checkpoint)
                  for path in directory.rglob("*") if path.is_file()}
        output = self.root / "export.ply"
        with mock.patch("tools.export_pure_ssd_checkpoint_to_ply.load_pure_ssd_checkpoint_manifest",
                        return_value=envelope):
            export_checkpoint_to_ply(checkpoint, output)
        after = {path: path.read_bytes() for directory in (base_dir, checkpoint)
                 for path in directory.rglob("*") if path.is_file()}
        self.assertEqual(before, after)
        data = output.read_bytes().split(b"end_header\n", 1)[1]
        actual = np.frombuffer(data, dtype="<f4").reshape(4, 62)
        expected = original.numpy().copy()
        expected[:2] = updated.numpy()
        np.testing.assert_array_equal(actual, ssd_rows_to_ply_rows(expected))

    def test_invalid_mode(self):
        with self.assertRaises(ValueError):
            self.make("bad_mode", "unknown")


if __name__ == "__main__":
    unittest.main()
