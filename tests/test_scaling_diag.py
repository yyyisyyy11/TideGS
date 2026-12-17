"""Host-only checks for optional diagnostics, including buffered shutdown."""
import csv
import gc
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

from utils import scaling_diag as diag
from strategies.tide_engine.phase_clock import PhaseClock


class DiagnosticTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def enable(self, budget=1 << 20):
        collector = diag.enable(self.root, 2, 32, budget=budget)
        self.addCleanup(collector.stop)
        return collector

    def read(self, table):
        with (self.root / f"scaling_{table}_rank2.tsv").open() as file:
            return list(csv.DictReader(file, delimiter="\t"))

    def test_off_and_early_stop(self):
        initial = list(gc.callbacks)
        self.assertEqual(diag.start(), 0)
        diag.end("nothing", 0)
        self.assertEqual(initial, gc.callbacks)
        c = self.enable()
        c.stop()
        self.assertEqual(initial, gc.callbacks)
        self.assertFalse(list(self.root.iterdir()))

    def test_multithread_summary_detail_and_cost(self):
        c = self.enable()
        c.step = 1
        with patch("os.fsync", side_effect=AssertionError):
            with PhaseClock() as clock:
                clock.mark("wall_param_load_ms")
                with clock.phase("wall_state_admit_ms"):
                    with diag.lock(threading.RLock(), "cache.test"):
                        gc.collect()
                clock.finish()
            def run():
                for i in range(100):
                    c.add("read", 200, 400, size=20, origin=1, target=33)
            worker = threading.Thread(target=run)
            worker.start()
            worker.join()
            c.add("read", 1, 1_000_001)
            c.step = 2
            c.add("read", 1, 500)
            self.assertFalse(list(self.root.iterdir()))
        c.finish()
        c.finish()
        rows = self.read("summary")
        self.assertTrue(any(r["operation"] == "wall_state_admit_ms" for r in rows))
        read = [r for r in rows if r["operation"] == "read"]
        self.assertEqual(len(read), 3)
        self.assertEqual(len({r["tid"] for r in read}), 2)
        row = next(r for r in read if r["target_iteration"] == "33")
        self.assertEqual((row["calls"], row["total_ns"], row["bytes"]), ("100", "20000", "2000"))
        detail = self.read("spans")
        self.assertTrue(any(r["operation"] == "gc.gen2" for r in detail))
        self.assertEqual(sum(r["operation"] == "read" for r in detail), 1)
        for r in self.read("cost"):
            path = self.root / ("scaling_" + r["file"] + "_rank2.tsv")
            self.assertEqual(path.stat().st_size, int(r["bytes"]))
            self.assertEqual(int(r["lost_detail"]), 0)
            self.assertGreater(int(r["end_ns"]), int(r["start_ns"]))

    def test_detail_overflow_does_not_evict_summaries(self):
        c = self.enable(4096)
        for i in range(500):
            c.add("hot", 2, 9, span=True)
        c.finish()
        self.assertEqual(self.read("summary")[0]["calls"], "500")
        self.assertGreater(int(self.read("cost")[0]["lost_detail"]), 0)
        self.assertEqual(len(self.read("spans")) + c.detail.dropped, 500)

    def test_pages_unavailable(self):
        class Tensor:
            def data_ptr(self):
                return 4096

            def element_size(self):
                return 4

            def numel(self):
                return 10000
        c = self.enable()
        c.step = 100
        with patch("ctypes.CDLL", side_effect=OSError(1, "EPERM")):
            c.sample_pages("test", Tensor())
            c.sample_pages("test", Tensor())
        c.finish()
        self.assertEqual(len(self.read("pages")), 1)
        self.assertEqual(self.read("pages")[0]["node"], "")
        self.assertEqual(self.read("pages")[0]["errno"], "1")
