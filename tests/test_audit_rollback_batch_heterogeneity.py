import unittest
from scripts.audit_rollback_batch_heterogeneity import analyze

class BatchHeterogeneityTests(unittest.TestCase):
    def rows(self, start, loss, accuracy):
        return [{"seed": s, "triggered": True, "loss": loss, "accuracy": accuracy}
                for s in range(start, start + 16)]

    def test_detects_directional_batch_effect_difference(self):
        first = self.rows(20261281, 0.01, -0.01)
        second = self.rows(20261297, -0.01, 0.01)
        result = analyze(first, second, resamples=1000)
        self.assertAlmostEqual(result["loss"]["batch_2_minus_batch_1_effect"], -0.02)
        self.assertAlmostEqual(result["accuracy"]["batch_2_minus_batch_1_effect"], 0.02)
        self.assertTrue(result["seed_sets_disjoint"])

    def test_rejects_overlapping_seed_sets(self):
        first = self.rows(20261281, 0.0, 0.0)
        second = self.rows(20261281, 0.0, 0.0)
        with self.assertRaises(ValueError):
            analyze(first, second, resamples=1000)

if __name__ == "__main__":
    unittest.main()
