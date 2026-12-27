import unittest

from strategies.tide_engine.tile_schedule import heavy_first_order, tile_load_summary


class TileScheduleTest(unittest.TestCase):
    def test_heavy_first_is_stable_for_equal_cost_tiles(self):
        self.assertEqual(heavy_first_order([2, 9, 9, 1, 9]), [1, 2, 4, 0, 3])

    def test_summary_handles_empty_input(self):
        summary = tile_load_summary([])
        self.assertEqual(summary["tile_count"], 0)
        self.assertEqual(summary["tile_load_imbalance"], 0.0)

    def test_summary_reports_tail_load(self):
        summary = tile_load_summary([1, 2, 3, 4])
        self.assertEqual(summary["tile_count"], 4)
        self.assertEqual(summary["tile_pairs_total"], 10)
        self.assertEqual(summary["tile_pairs_max"], 4)
        self.assertEqual(summary["tile_pairs_p50"], 2.0)
        self.assertEqual(summary["tile_pairs_p95"], 4.0)
        self.assertEqual(summary["tile_pairs_p99"], 4.0)
        self.assertGreater(summary["tile_load_imbalance"], 1.0)


if __name__ == "__main__":
    unittest.main()
