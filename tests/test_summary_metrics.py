"""Test the distributed metrics contract without a GPU or a process group."""
import csv
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from strategies.tide_engine.distributed_metrics import DistributedMetricsWriter


def read(path):
    with path.open() as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def batch(step, rank):
    start = 10**17 + step * 100_000_000 + rank
    return dict(iteration=1 + 32 * (step - 1), optimizer_step=step,
                local_cameras=4, step_start_mono_ns=start,
                step_end_mono_ns=start + 90_000_000, step_total_wall_ms=90,
                sync_compute_ready_mono_ns=start + 30_000_000,
                sync_step_done_mono_ns=start + 60_000_000 - 2 * rank,
                gpu_union_train_ms=50, wall_schedule_ms=rank)


class SummaryMetrics(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def writer(self, rank=0, world=1, **flags):
        args = SimpleNamespace(log_folder=self.root if rank == 0 else self.root / f"rank_{rank}",
                               **(flags or dict(tide_summary_metrics=True)))
        def gather(payload):
            self.assertFalse(getattr(args, "tide_summary_metrics", False), "per-step gather")
            return [payload]
        context = SimpleNamespace(rank=rank, is_rank0=rank == 0, world_size=world,
                                  all_gather_object=gather)
        writer = DistributedMetricsWriter(args=args, context=context)
        self.addCleanup(writer.close)
        return writer

    def test_summary_4_and_8(self):
        for world in (4, 8):
            self.root = self.root / str(world)
            writers = [self.writer(rank, world) for rank in range(world)]
            for rank, writer in enumerate(writers):
                with patch.object(writer, "_timeline_event", side_effect=AssertionError), \
                     patch.object(writer, "flush", wraps=writer.flush) as flush:
                    for i in range(1, 22):
                        writer.write_io_events([dict(operation="ssd_read_urgent", target_iteration=i,
                                                     blocks=1, start_ns=1, end_ns=2)])
                        writer.emit_batch(batch(i, rank), [("schedule", 10, 20)])
                        if i == 1:
                            self.assertEqual(len(read(writer.rank_path)), 1)
                    self.assertEqual(flush.call_count, 2)
                self.assertFalse(writer.timeline_path.exists())
                self.assertFalse(writer.global_path.exists())
                writer.finalize_rank()
                writer.close()
                self.assertEqual(len(read(writer.io_path)), 21)
                rows = read(writer.rank_path)
                self.assertEqual(len(rows), 21)
                self.assertEqual(float(rows[0]["cycle_ms"]), 100)
                self.assertEqual(rows[-1]["cycle_ms"], "")
                self.assertEqual(rows[-1]["metrics_overhead_ratio"], "")
                self.assertGreater(float(rows[-1]["metrics_emit_ms"]), 0)
                self.assertAlmostEqual(float(rows[1]["metrics_overhead_ratio"]),
                                       float(rows[1]["metrics_emit_ms"]) / 100)
            writers[0].finalize_global()
            global_rows = read(writers[0].global_path)
            self.assertEqual(len(global_rows), 21)
            self.assertEqual(global_rows[0]["end_last_rank"], str(world - 1))
            self.assertEqual(global_rows[0]["sync_done_last_rank"], "0")
            self.assertEqual(float(global_rows[0]["local_cameras"]), 4 * world)
            self.assertEqual(global_rows[0]["gpu_stage_c2_wait_ms_mean"], "")
            self.assertEqual(global_rows[-1]["cycle_ms_max"], "")

    def test_no_duplicate_header_or_loss_on_exception(self):
        for first in (1, 4):
            writer = self.writer()
            with self.assertRaisesRegex(RuntimeError, "deliberate"):
                try:
                    for step in range(first, first + 3):
                        writer.emit_batch(batch(step, 0))
                    raise RuntimeError("deliberate")
                finally:
                    writer.close()
        self.assertEqual([r["optimizer_step"] for r in read(writer.rank_path)], list("123456"))

    def test_missing_and_duplicate_rank_steps(self):
        a, b = self.writer(0, 2), self.writer(1, 2)
        a.emit_batch(batch(1, 0))
        a.emit_batch(batch(2, 0))
        b.emit_batch(batch(1, 1))
        a.finalize_rank()
        b.finalize_rank()
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            a.finalize_global()
        self.assertFalse(a.global_path.exists())
        b = self.writer(1, 2)
        b.emit_batch(batch(1, 1))
        with self.assertRaisesRegex(ValueError, "Non-consecutive"):
            b.finalize_rank()

    def test_summary_preserves_completion_accounting(self):
        writer = self.writer()
        completion = dict(name="state_encode_d2h_completed", payload_d2h_bytes=90,
                          sidecar_d2h_bytes=16, payload_bytes_by_source_iteration={"1": 50, "33": 40})
        optimizer = SimpleNamespace(drain_state_prefetch_timeline_events=lambda: [completion])
        writer.write_state_prefetch_timeline(optimizer)
        writer.close()
        self.assertFalse(writer.timeline_path.exists())
        row, = read(self.root / "metrics_d2h_rank0.tsv")
        self.assertEqual(int(row["sidecar_d2h_bytes"]), 16)
        self.assertEqual(json.loads(row["payload_bytes_by_source_iteration"]), {"1": 50, "33": 40})

    def test_modes_and_batched_light_timeline(self):
        for extra in ("tide_light_timeline", "tide_detailed_metrics"):
            with self.assertRaisesRegex(ValueError, "mutually exclusive"):
                self.writer(tide_summary_metrics=True, **{extra: True})
        writer = self.writer(tide_light_timeline=True)
        with patch.object(writer, "_append_timeline_events", wraps=writer._append_timeline_events) as append:
            writer.emit_batch(batch(1, 0), [("schedule", i, i+1) for i in range(1024)])
            append.assert_called_once()
        events = [json.loads(line) for line in writer.timeline_path.read_text().splitlines()]
        self.assertEqual(len(events), 1025)
        self.assertEqual(events[-1]["name"], "batch_identity")
        self.assertEqual([r["start_ns"] for r in events[:-1]], list(range(1024)))
