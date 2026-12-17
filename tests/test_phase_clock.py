import unittest
from unittest.mock import patch
from strategies.tide_engine.phase_clock import PhaseClock, phase, timed_phase


class PhaseClockTest(unittest.TestCase):
    def assertClosed(self, clock):
        row = clock.finish()
        self.assertLess(abs(sum(clock.exclusive_ms.values()) + clock.untracked_ms - clock.total_ms), 1e-6)
        self.assertEqual(row, clock.finish())
        return row

    def test_nested_exact_exclusive_and_untracked(self):
        with patch('strategies.tide_engine.phase_clock.time.perf_counter_ns',
                   side_effect=[0, 10, 20, 50, 80, 100]):
            clock = PhaseClock(capture_spans=True)
            with clock.phase('parent'):
                with clock.phase('child'):
                    pass
            row = self.assertClosed(clock)
        self.assertEqual(row['parent'], 40 / 1e6)
        self.assertEqual(row['child'], 30 / 1e6)
        self.assertEqual(row['wall_untracked_ms'], 30 / 1e6)
        self.assertEqual(clock.spans, [('wall_untracked_ms', 0, 10), ('parent', 10, 20),
                                     ('child', 20, 50), ('parent', 50, 80),
                                     ('wall_untracked_ms', 80, 100)])

    def test_exception_unwinds_nested_stack(self):
        clock = PhaseClock()
        with self.assertRaisesRegex(ValueError, 'expected'):
            with clock.phase('parent'):
                with clock.phase('child'):
                    raise ValueError('expected')
        self.assertEqual(clock._stack, [])
        self.assertClosed(clock)
        self.assertEqual(clock.spans, [])

    def test_repeated_and_recursive_phase(self):
        with patch('strategies.tide_engine.phase_clock.time.perf_counter_ns', side_effect=range(10)):
            clock = PhaseClock(capture_spans=True)
            with clock.phase('same'):
                with clock.phase('same'):
                    pass
            with clock.phase('same'):
                pass
            self.assertClosed(clock)
        self.assertEqual(clock.exclusive_ms['same'], 4 / 1e6)

    def test_empty_and_lifecycle(self):
        clock = PhaseClock()
        with clock.phase('outer'):
            with self.assertRaises(RuntimeError):
                clock.finish()
        self.assertClosed(clock)
        with self.assertRaises(RuntimeError):
            with clock.phase('late'):
                pass
        self.assertClosed(PhaseClock())

    def test_implicit_clock_and_exception_restoration(self):
        @timed_phase('sync')
        def operation():
            pass
        with phase('inactive'):
            operation()
        clock = PhaseClock()
        with clock.phase('parent'):
            operation()
            with phase('child'):
                pass
        self.assertClosed(clock)
        self.assertEqual(set(clock.exclusive_ms), {'parent', 'sync', 'child'})


if __name__ == '__main__':
    unittest.main()
