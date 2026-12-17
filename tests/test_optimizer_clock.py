import unittest

from strategies.tide_engine.optimizer_clock import optimizer_step_from_iteration


class OptimizerClockTest(unittest.TestCase):
    def test_optimizer_steps_account_for_tide_batch_size(self):
        self.assertEqual(optimizer_step_from_iteration(1, 4), 1)
        self.assertEqual(optimizer_step_from_iteration(4, 4), 1)
        self.assertEqual(optimizer_step_from_iteration(5, 4), 2)
        self.assertEqual(optimizer_step_from_iteration(40, 4), 10)
        self.assertEqual(optimizer_step_from_iteration(41, 4), 11)
        with self.assertRaisesRegex(ValueError, ">= 1"):
            optimizer_step_from_iteration(0, 4)
        with self.assertRaisesRegex(ValueError, ">= 1"):
            optimizer_step_from_iteration(1, 0)

    def test_clock_rejects_noninteger_and_nonpositive_inputs(self):
        for value in (True, False, 1.5, "4", None):
            for inputs in ((value, 4), (1, value)):
                with self.subTest(inputs=inputs), self.assertRaises(TypeError):
                    optimizer_step_from_iteration(*inputs)
        for inputs in ((-1, 4), (1, -4)):
            with self.subTest(inputs=inputs), self.assertRaises(ValueError):
                optimizer_step_from_iteration(*inputs)
