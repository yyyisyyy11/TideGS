import errno
import json
import os
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

import torch

from storage.log_storage_manager import LogStorageManager
from storage.pure_ssd_checkpoint import prune_checkpoint_history
from storage.state_quantization import CODEC_FIXED, decode_state, encode_state


class LogStorageLifecycleTest(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        self.root = Path(self.tempdir.name)
        self.storage_dir = self.root / "cache"
        self.storage = LogStorageManager(
            mode="append",
            storage_dir=str(self.storage_dir),
            block_size=2,
            num_blocks=4,
            point_dim=3,
            verbose=False,
            max_patch_files=32,
            max_patch_gb=0,
            idle_compaction_seconds=0,
        )
        base = torch.arange(24, dtype=torch.float32).reshape(8, 3)
        self.storage.file_paths[0].write_bytes(base.numpy().tobytes())
        self.base_bytes = self.storage.file_paths[0].read_bytes()

    def tearDown(self):
        self.storage.close()
        self.tempdir.cleanup()

    @staticmethod
    def block(value):
        return torch.full((2, 3), float(value), dtype=torch.float32)

    def test_sparse_compaction_preserves_latest_data_versions_and_base(self):
        first = self.storage.write_patch({0: self.block(10), 1: self.block(11)})
        second = self.storage.write_patch({0: self.block(20), 2: self.block(12)})
        old_paths = [self.storage.file_paths[first], self.storage.file_paths[second]]
        versions = {block_id: location.version for block_id, location in self.storage.index.items()}

        self.assertTrue(self.storage.compact_patches(force=True))

        self.assertEqual(self.storage.file_paths[0].read_bytes(), self.base_bytes)
        self.assertEqual(len(self.storage.file_paths), 2)
        self.assertTrue(torch.equal(self.storage.read_blocks([0])[0], self.block(20)))
        self.assertTrue(torch.equal(self.storage.read_blocks([1])[1], self.block(11)))
        self.assertTrue(torch.equal(self.storage.read_blocks([2])[2], self.block(12)))
        self.assertEqual(
            {block_id: location.version for block_id, location in self.storage.index.items()},
            versions,
        )
        self.assertTrue(all(not path.exists() for path in old_paths))

    def test_explicit_stale_version_cannot_replace_newer_index(self):
        self.assertGreaterEqual(
            self.storage.write_patch(
                {0: self.block(50)},
                block_versions={0: 5},
            ),
            1,
        )
        self.assertEqual(
            self.storage.write_patch(
                {0: self.block(40)},
                block_versions={0: 4},
            ),
            -1,
        )
        self.assertEqual(self.storage.get_block_versions([0]), {0: 5})
        self.assertTrue(
            torch.equal(self.storage.read_blocks([0])[0], self.block(50))
        )
        blocks, versions = self.storage.read_blocks_with_versions([0])
        self.assertEqual(versions, {0: 5})
        self.assertTrue(torch.equal(blocks[0], self.block(50)))

    def test_checkpoint_hardlink_survives_runtime_patch_gc(self):
        self.storage.write_patch({0: self.block(10), 1: self.block(11)})
        self.storage.write_patch({0: self.block(20)})
        self.storage.compact_patches(force=True)
        runtime_patch = next(path for file_id, path in self.storage.file_paths.items() if file_id != 0)

        checkpoint_dir = self.root / "checkpoint"
        manifest_path = checkpoint_dir / "storage_index.json"
        manifest = self.storage.export_index_manifest(
            manifest_path=manifest_path,
            patches_dir=checkpoint_dir / "patches",
            patch_file_mode="hardlink",
        )
        checkpoint_patch = Path(next(
            info["path"] for file_id, info in manifest["files"].items() if file_id != "0"
        ))
        self.assertEqual(os.stat(runtime_patch).st_ino, os.stat(checkpoint_patch).st_ino)
        self.assertEqual(manifest["copied_patch_bytes"], 0)

        self.storage.write_patch({0: self.block(30)})
        self.storage.compact_patches(force=True)
        self.assertFalse(runtime_patch.exists())
        self.assertTrue(checkpoint_patch.exists())

        resume_dir = self.root / "resume"
        resume = LogStorageManager(
            mode="append",
            storage_dir=str(resume_dir),
            block_size=2,
            num_blocks=4,
            point_dim=3,
            verbose=False,
            idle_compaction_seconds=0,
        )
        try:
            resume.load_index_manifest(manifest_path)
            self.assertTrue(torch.equal(resume.read_blocks([0])[0], self.block(20)))
            self.assertTrue(torch.equal(resume.read_blocks([1])[1], self.block(11)))
        finally:
            resume.close()

    def test_checkpoint_hardlink_falls_back_to_copy(self):
        self.storage.write_patch({0: self.block(10)})
        checkpoint_dir = self.root / "copy_fallback"

        with mock.patch(
            "storage.log_storage_manager.os.link",
            side_effect=OSError(errno.EXDEV, "cross-device link"),
        ):
            manifest = self.storage.export_index_manifest(
                manifest_path=checkpoint_dir / "storage_index.json",
                patches_dir=checkpoint_dir / "patches",
                patch_file_mode="hardlink",
            )

        self.assertEqual(manifest["copied_patch_files"], 1)
        self.assertEqual(manifest["linked_patch_files"], 0)
        self.assertGreater(manifest["copied_patch_bytes"], 0)

    def test_checkpoint_manifest_preserves_multiple_runtime_patches(self):
        self.storage.write_patch({0: self.block(10)})
        self.storage.write_patch({1: self.block(11)})
        checkpoint_dir = self.root / "multi_patch_checkpoint"
        manifest_path = checkpoint_dir / "storage_index.json"

        manifest = self.storage.export_index_manifest(
            manifest_path=manifest_path,
            patches_dir=checkpoint_dir / "patches",
            patch_file_mode="hardlink",
        )

        self.assertEqual(manifest["patch_files"], 2)
        self.assertEqual(self.storage.get_stats()["num_patches"], 2)
        resume = LogStorageManager(
            mode="append",
            storage_dir=str(self.root / "multi_patch_resume"),
            block_size=2,
            num_blocks=4,
            point_dim=3,
            verbose=False,
            idle_compaction_seconds=0,
        )
        try:
            resume.load_index_manifest(manifest_path)
            self.assertTrue(
                torch.equal(resume.read_blocks([0])[0], self.block(10))
            )
            self.assertTrue(
                torch.equal(resume.read_blocks([1])[1], self.block(11))
            )
        finally:
            resume.close()

    def test_failed_atomic_switch_keeps_old_index_and_patches(self):
        self.storage.write_patch({0: self.block(10)})
        self.storage.write_patch({0: self.block(20)})
        old_paths = dict(self.storage.file_paths)
        old_index = dict(self.storage.index)

        with mock.patch("storage.log_storage_manager.os.replace", side_effect=OSError("injected")):
            with self.assertRaisesRegex(OSError, "injected"):
                self.storage.compact_patches(force=True)

        self.assertEqual(self.storage.file_paths, old_paths)
        self.assertEqual(self.storage.index, old_index)
        self.assertTrue(all(path.exists() for path in old_paths.values()))
        self.assertEqual(list(self.storage_dir.glob(".tide_compact_*.tmp")), [])
        self.assertTrue(torch.equal(self.storage.read_blocks([0])[0], self.block(20)))

    def test_patch_write_never_runs_compaction_synchronously(self):
        self.storage.max_patch_files = 2
        self.storage.write_patch({0: self.block(10)})
        self.storage.write_patch({0: self.block(20), 1: self.block(11)})

        self.assertEqual(self.storage.get_stats()["num_patches"], 2)
        self.assertEqual(self.storage.get_stats()["compactions"], 0)

        self.assertTrue(self.storage.maybe_compact())
        self.assertEqual(self.storage.get_stats()["num_patches"], 1)
        self.assertEqual(self.storage.get_stats()["compactions"], 1)
        self.assertTrue(torch.equal(self.storage.read_blocks([0])[0], self.block(20)))

    def test_incremental_compaction_only_merges_oldest_patch_batch(self):
        self.storage.compaction_batch_files = 2
        patch_ids = [
            self.storage.write_patch({block_id: self.block(10 + block_id)})
            for block_id in range(4)
        ]
        old_paths = {
            patch_id: self.storage.file_paths[patch_id]
            for patch_id in patch_ids
        }

        self.assertTrue(self.storage.compact_patches(force=True))

        remaining_ids = set(self.storage.file_paths) - {0}
        self.assertEqual(len(remaining_ids), 3)
        self.assertNotIn(patch_ids[0], remaining_ids)
        self.assertNotIn(patch_ids[1], remaining_ids)
        self.assertIn(patch_ids[2], remaining_ids)
        self.assertIn(patch_ids[3], remaining_ids)
        self.assertFalse(old_paths[patch_ids[0]].exists())
        self.assertFalse(old_paths[patch_ids[1]].exists())
        self.assertTrue(old_paths[patch_ids[2]].exists())
        self.assertTrue(old_paths[patch_ids[3]].exists())
        for block_id in range(4):
            self.assertTrue(
                torch.equal(
                    self.storage.read_blocks([block_id])[block_id],
                    self.block(10 + block_id),
                )
            )

    def test_checkpoint_compaction_drains_bounded_batches(self):
        self.storage.compaction_batch_files = 3
        for version in range(7):
            self.storage.write_patch(
                {version % 4: self.block(20 + version)}
            )

        rounds = self.storage.compact_for_checkpoint()

        self.assertGreaterEqual(rounds, 3)
        self.assertEqual(self.storage.get_stats()["num_patches"], 1)

    def test_compaction_stops_at_patch_low_watermark(self):
        self.storage.compaction_batch_files = 2
        for version in range(10):
            self.storage.write_patch(
                {version % 4: self.block(20 + version)}
            )

        result = self.storage.compact_to_patch_count(
            target_patch_files=8,
        )

        self.assertEqual(result["rounds"], 1)
        self.assertEqual(result["before_patches"], 10)
        self.assertEqual(result["after_patches"], 8)
        self.assertGreater(result["input_bytes"], 0)
        self.assertGreaterEqual(result["output_bytes"], 0)

    def test_reader_priority_allows_new_reader_ahead_of_waiting_writer(self):
        lock = self.storage._storage_rwlock
        writer_acquired = threading.Event()
        second_reader_acquired = threading.Event()

        def writer():
            with lock.write_lock():
                writer_acquired.set()

        def second_reader():
            with lock.read_lock():
                second_reader_acquired.set()

        with lock.read_lock():
            writer_thread = threading.Thread(target=writer)
            writer_thread.start()
            deadline = time.monotonic() + 1.0
            while lock.waiting_writers == 0 and time.monotonic() < deadline:
                time.sleep(0.001)
            self.assertEqual(lock.waiting_writers, 1)

            reader_thread = threading.Thread(target=second_reader)
            reader_thread.start()
            self.assertTrue(second_reader_acquired.wait(timeout=1.0))
            self.assertFalse(writer_acquired.is_set())

        reader_thread.join(timeout=1.0)
        writer_thread.join(timeout=1.0)
        self.assertTrue(writer_acquired.is_set())

    def test_idle_worker_runs_incremental_compaction(self):
        idle_dir = self.root / "idle-cache"
        storage = LogStorageManager(
            mode="append",
            storage_dir=str(idle_dir),
            block_size=2,
            num_blocks=4,
            point_dim=3,
            verbose=False,
            max_patch_files=2,
            max_patch_gb=0,
            compaction_batch_files=2,
            idle_compaction_seconds=0.01,
        )
        base = torch.arange(24, dtype=torch.float32).reshape(8, 3)
        storage.file_paths[0].write_bytes(base.numpy().tobytes())
        try:
            storage.write_patch({0: self.block(10)})
            storage.write_patch({1: self.block(11)})
            deadline = time.monotonic() + 2.0
            while (
                storage.get_stats()["idle_compaction_runs"] == 0
                and time.monotonic() < deadline
            ):
                time.sleep(0.01)
            self.assertEqual(storage.get_stats()["idle_compaction_runs"], 1)
            self.assertEqual(storage.get_stats()["num_patches"], 1)
        finally:
            storage.close()

    def test_live_delta_size_does_not_retrigger_compaction(self):
        self.storage.max_stale_patch_bytes = 1
        self.storage.write_patch({0: self.block(10)})
        self.storage.write_patch({0: self.block(20)})
        self.assertTrue(self.storage.maybe_compact())
        self.assertEqual(self.storage.get_stats()["compactions"], 1)

        self.storage.write_patch({1: self.block(11)})
        self.assertFalse(self.storage.maybe_compact())

        stats = self.storage.get_stats()
        self.assertEqual(stats["compactions"], 1)
        self.assertEqual(stats["num_patches"], 2)
        self.assertEqual(stats["stale_patch_size_mb"], 0)

    def test_hot_path_never_reads_the_mount_point(self):
        """The training hot path must never call statfs.

        `get_stats()` is reached every iteration through
        `compaction_scheduler.snapshot_state()`, and `compact_to_patch_count()`
        runs inside the coordinated maintenance window.  On 2026-09-27 this
        cluster's /XYAIFS00 made `statfs` return EROFS while writes still
        succeeded, and an unguarded `shutil.disk_usage()` on that path killed
        three multi-hour runs.  The whole mount-point free-space dependency has
        been removed; this test fails loudly if a statfs call ever comes back.

        The mount-point reading was useless anyway: it reported ~398 TB free
        against thresholds of tens to hundreds of GB, so none of the checks it
        fed could ever fire, and it measured the *neighbours'* space rather
        than this job's directory quota.
        """
        calls = []

        def _refuse(path, *args, **kwargs):
            calls.append(str(path))
            raise OSError(30, "Read-only file system", str(path))

        self.storage.write_patch({0: self.block(10)})
        self.storage.write_patch({0: self.block(20)})
        # Guard the whole statfs family: shutil.disk_usage() goes through
        # os.statvfs() internally, but a future caller could reach for either.
        with mock.patch(
            "storage.log_storage_manager.shutil.disk_usage",
            side_effect=_refuse,
        ), mock.patch("os.statvfs", side_effect=_refuse):
            try:
                stats = self.storage.get_stats()
                self.storage.compact_to_patch_count(target_patch_files=1)
            except OSError as exc:
                # Reporting the injected OSError verbatim would read like a broken
                # environment; name the real problem instead.
                self.fail(
                    "statfs was called on the training hot path and raised "
                    f"{exc!r}; calls={calls}"
                )

        self.assertEqual(
            calls,
            [],
            f"statfs was called on the hot path: {calls}",
        )
        self.assertIn("num_patches", stats)
        self.assertTrue(torch.equal(self.storage.read_blocks([0])[0], self.block(20)))

    @staticmethod
    def state_block(value, step):
        return (torch.full((2, 118), float(value), dtype=torch.float32), int(step))

    def test_state_extent_round_trip_and_compaction(self):
        self.storage.write_patch(
            {0: self.block(10)}, block_states={0: self.state_block(1.0, 7)}
        )
        self.storage.write_patch(
            {1: self.block(11)}, block_states={1: self.state_block(2.0, 8)}
        )
        location = self.storage.index[0]
        self.assertIsNotNone(location.state)
        self.assertEqual(location.state.size, 2 * 118 * 4)
        self.assertEqual(location.state.step, 7)

        states = self.storage.read_block_states([0, 1, 2])
        self.assertEqual(set(states), {0, 1})
        self.assertTrue(torch.equal(states[0]["tensor"], torch.full((2, 118), 1.0)))
        self.assertEqual(states[0]["step"], 7)
        self.assertEqual(states[1]["version"], self.storage.index[1].version)

        versions = {block_id: loc.version for block_id, loc in self.storage.index.items()}
        self.assertTrue(self.storage.compact_patches(force=True))
        compacted = self.storage.read_block_states([0, 1])
        self.assertTrue(torch.equal(compacted[0]["tensor"], torch.full((2, 118), 1.0)))
        self.assertEqual(compacted[1]["step"], 8)
        self.assertEqual(
            {block_id: loc.version for block_id, loc in self.storage.index.items()},
            versions,
        )

    def test_state_extent_requires_matching_rows_and_width(self):
        with self.assertRaises(ValueError):
            self.storage.write_patch(
                {0: self.block(1)},
                block_states={0: (torch.zeros((3, 118)), 1)},
            )
        with self.assertRaises(ValueError):
            self.storage.write_patch(
                {0: self.block(1)},
                block_states={0: (torch.zeros((2, 117)), 1)},
            )
        with self.assertRaises(ValueError):
            self.storage.write_patch(
                {0: self.block(1)},
                block_states={1: (torch.zeros((2, 118)), 1)},
            )

    def test_state_extent_index_manifest_round_trip(self):
        self.storage.write_patch(
            {0: self.block(10)}, block_states={0: self.state_block(3.0, 11)}
        )
        manifest_path = self.root / "delta" / "storage_index.json"
        patches_dir = self.root / "delta" / "patches"
        manifest = self.storage.export_index_manifest(manifest_path, patches_dir)
        self.assertEqual(manifest["version"], 2)
        self.assertEqual(manifest["state_extent"], "paired_v1")
        self.assertIn("state", manifest["index"]["0"])
        self.assertEqual(manifest["state_bytes"], 2 * 118 * 4)

        reloaded = LogStorageManager(
            mode="append",
            storage_dir=str(self.storage_dir),
            block_size=2,
            num_blocks=4,
            point_dim=3,
            verbose=False,
            max_patch_files=32,
            max_patch_gb=0,
            idle_compaction_seconds=0,
        )
        try:
            reloaded.load_index_manifest(manifest_path)
            states = reloaded.read_block_states([0])
            self.assertTrue(torch.equal(states[0]["tensor"], torch.full((2, 118), 3.0)))
            self.assertEqual(states[0]["step"], 11)
        finally:
            reloaded.close()

    def test_legacy_extents_can_be_read_and_rewritten_as_fixed_int8(self):
        from tests.helpers.legacy_state_quantization_reference import encode_state as encode_legacy
        from tests.helpers.legacy_calibrated_quantization_reference import encode_calibrated, profile_from_tables
        from storage.state_fixed_codebook import get_fixed_profile

        state = torch.zeros((2, 118)); state[:, 0] = .25; state[:, 59] = .5
        historical = (
            encode_legacy(state, quantization="int8_dynamic"),
            encode_calibrated(state, profile=profile_from_tables(get_fixed_profile().tables)),
            encode_legacy(state, quantization="fp16"),
        )
        self.storage.write_patch(
            {block: self.block(block + 1) for block in range(3)},
            block_states={block: (payload, 9) for block, payload in enumerate(historical)},
        )
        for block, payload in enumerate(historical):
            restored = self.storage.read_block_states([block])[block]["payload"]
            self.assertEqual(restored.codec, payload.codec)
            torch.testing.assert_close(decode_state(restored), decode_state(payload), rtol=0, atol=0)
        fixed = encode_state(state, quantization="int8")
        self.storage.write_patch({0: self.block(20)}, block_states={0: (fixed, 10)})
        self.assertTrue(self.storage.compact_patches(force=True))
        states = self.storage.read_block_states([0, 1, 2])
        self.assertEqual(states[0]["payload"].codec, CODEC_FIXED)
        self.assertEqual(states[1]["payload"].payload, historical[1].payload)
        self.assertEqual(states[2]["payload"].payload, historical[2].payload)

    def test_quantized_state_extent_round_trip_and_compaction(self):
        state = torch.zeros((2, 118), dtype=torch.float32)
        state[:, 0] = torch.tensor([-0.2, 0.3])
        encoded = encode_state(state, quantization="int8")
        self.storage.write_patch(
            {0: self.block(10)}, block_states={0: (encoded, 12)}
        )
        location = self.storage.index[0]
        self.assertEqual(location.state.encoding, CODEC_FIXED)
        self.assertLess(location.state.size, location.state.raw_size)
        states = self.storage.read_block_states([0])
        self.assertEqual(states[0]["payload"].codec, CODEC_FIXED)
        self.assertNotIn("tensor", states[0])
        restored = decode_state(states[0]["payload"])
        self.assertEqual(tuple(restored.shape), tuple(state.shape))
        self.assertTrue(torch.equal(restored[state == 0], torch.zeros_like(restored[state == 0])))

        self.storage.write_patch({1: self.block(11)})
        self.assertTrue(self.storage.compact_patches(force=True))
        compacted = self.storage.read_block_states([0])[0]["payload"]
        self.assertEqual(compacted.payload, states[0]["payload"].payload)

        manifest_path = self.root / "quantized" / "storage_index.json"
        manifest = self.storage.export_index_manifest(
            manifest_path,
            self.root / "quantized" / "patches",
        )
        self.assertEqual(manifest["version"], 3)
        self.assertEqual(manifest["state_extent"], "paired_v2")
        self.assertEqual(manifest["state_raw_bytes"], state.numel() * 4)
        reloaded = LogStorageManager(
            mode="append",
            storage_dir=str(self.root / "quantized-reload"),
            block_size=2,
            num_blocks=4,
            point_dim=3,
            verbose=False,
            idle_compaction_seconds=0,
        )
        try:
            reloaded.load_index_manifest(manifest_path)
            restored_payload = reloaded.read_block_states([0])[0]["payload"]
            self.assertEqual(restored_payload.payload, compacted.payload)
            self.assertTrue(torch.isfinite(decode_state(restored_payload)).all())
        finally:
            reloaded.close()

    def test_checkpoint_retention_keeps_newest_numeric_directories(self):
        model_path = self.root / "model"
        for iteration in (100, 200, 300):
            path = model_path / "checkpoints" / str(iteration)
            path.mkdir(parents=True)
            (path / "manifest.json").write_text(json.dumps({"iteration": iteration}))

        removed = prune_checkpoint_history(model_path, keep_last=2)

        self.assertEqual([path.name for path in removed], ["100"])
        self.assertEqual(
            sorted(path.name for path in (model_path / "checkpoints").iterdir()),
            ["200", "300"],
        )


if __name__ == "__main__":
    unittest.main()
