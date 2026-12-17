import csv
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from strategies.tide_engine.distributed_metrics import DistributedMetricsWriter


class StatePrefetchMetricsTest(unittest.TestCase):
    def test_target_metrics_keep_time_domains_and_final_drain_snapshot(self):
        with tempfile.TemporaryDirectory() as directory:
            context = SimpleNamespace(rank=0, world_size=1, is_rank0=True,
                                      all_gather_object=Mock(side_effect=lambda row: [row]))
            writer = DistributedMetricsWriter(
                args=SimpleNamespace(log_folder=directory, tide_detailed_metrics=True), context=context)
            writer.write_batch(dict(iteration=65, bg_state_target_iter=65,
                                    bg_state_fetch_ms=4.5, bg_state_h2d_ms=0.2, bg_state_decode_ms=0.1,
                                    sub_state_restore_wait_ms=1.2, bg_state_hits=3))
            with (Path(directory) / "metrics_batch_global.tsv").open() as handle:
                row = next(csv.DictReader(handle, delimiter="\t"))
            self.assertEqual(float(row["bg_state_target_iter"]), 65)
            self.assertEqual(float(row["bg_state_fetch_ms_max"]), 4.5)
            self.assertEqual(float(row["bg_state_h2d_ms_max"]), 0.2)
            self.assertEqual(float(row["bg_state_hits"]), 3)
            optimizer = SimpleNamespace(
                drain_state_prefetch_timeline_events=Mock(return_value=[
                    dict(name="state_prefetch_h2d_submit", lane="cpu", start_ns=100,
                         end_ns=120, target_iteration=65, bytes=500, timing_source="host_submit")]),
                state_prefetch_runtime_status=Mock(return_value=dict(worker_alive=False,
                    active=False, cached_tickets=0)),
                take_state_prefetch_metrics=Mock(return_value={65: dict(
                    state_fetch_ms=4.5, state_prefetch_hits=3, state_prefetch_drain_count=1,
                    state_prefetch_drain_wait_ms=0.3, state_prefetch_bytes_live=0)}))
            gathers_before = context.all_gather_object.call_count
            writer.write_state_prefetch_final(optimizer)
            self.assertEqual(context.all_gather_object.call_count, gathers_before)
            optimizer.take_state_prefetch_metrics.assert_called_once_with(None)
            with (Path(directory) / "metrics_state_prefetch_rank0.tsv").open() as handle:
                final = next(csv.DictReader(handle, delimiter="\t"))
            self.assertEqual(final["target_iteration"], "65")
            self.assertEqual(final["finalized"], "1")
            self.assertEqual(final["state_prefetch_drain_count"], "1")
            proof = json.loads((Path(directory) / "state_prefetch_runtime_rank0.json").read_text())
            self.assertTrue(proof["finalized"])
            self.assertFalse(proof["worker_alive"])
            events = [json.loads(line) for line in writer.timeline_path.read_text().splitlines()]
            event = events[-1]
            self.assertEqual(event["iteration"], 65)
            self.assertEqual(event["target_iteration"], 65)
            self.assertEqual(event["timing_source"], "host_submit")
            self.assertEqual(event["bytes"], 500)


if __name__ == "__main__":
    unittest.main()
