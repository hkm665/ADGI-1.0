import unittest

from experiments.causal_transportability.run_mmd_exp010_scaling_batch import wilson_interval


class TestScalingBatchStatistics(unittest.TestCase):
    def test_wilson_interval_contains_observed_rate(self):
        low, high = wilson_interval(95, 100)
        self.assertLessEqual(low, 0.95)
        self.assertGreaterEqual(high, 0.95)

    def test_wilson_interval_is_valid_at_boundaries(self):
        low0, high0 = wilson_interval(0, 100)
        low1, high1 = wilson_interval(100, 100)
        self.assertEqual(low0, 0.0)
        self.assertEqual(high1, 1.0)
        self.assertLess(high0, 1.0)
        self.assertGreater(low1, 0.0)

    def test_invalid_binomial_counts_rejected(self):
        with self.assertRaises(ValueError):
            wilson_interval(2, 1)
        with self.assertRaises(ValueError):
            wilson_interval(0, 0)


if __name__ == "__main__":
    unittest.main()
