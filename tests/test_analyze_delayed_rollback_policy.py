import unittest
from scripts.analyze_delayed_rollback_policy import analyze


class DelayedRollbackPolicyTests(unittest.TestCase):
    def test_rolls_back_only_when_observed_validation_loss_increases(self):
        payload = {"seeds": [
            {"seed": 1, "delayed_rollback": {"observed_update_255_validation_loss_delta": 0.1},
             "final_loss_delta_rollback_minus_keep": -0.2, "final_accuracy_delta_rollback_minus_keep": 0.03},
            {"seed": 2, "delayed_rollback": {"observed_update_255_validation_loss_delta": -0.1},
             "final_loss_delta_rollback_minus_keep": 0.4, "final_accuracy_delta_rollback_minus_keep": -0.02},
        ]}
        result = analyze(payload, resamples=100, seed=7)
        self.assertEqual(result["triggered_seed_ids"], [1])
        self.assertAlmostEqual(result["mean_policy_final_loss_delta_vs_always_keep"], -0.1)
        self.assertAlmostEqual(result["mean_policy_final_accuracy_delta_vs_always_keep"], 0.015)
        self.assertEqual(result["triggered_loss_better_count"], 1)
        self.assertEqual(result["triggered_accuracy_better_count"], 1)
        self.assertAlmostEqual(result["triggered_mean_final_loss_delta_rollback_minus_keep"], -0.2)

    def test_zero_observed_delta_does_not_trigger(self):
        payload = {"seeds": [
            {"seed": 1, "delayed_rollback": {"observed_update_255_validation_loss_delta": 0.0},
             "final_loss_delta_rollback_minus_keep": -0.2, "final_accuracy_delta_rollback_minus_keep": 0.03},
            {"seed": 2, "delayed_rollback": {"observed_update_255_validation_loss_delta": 0.1},
             "final_loss_delta_rollback_minus_keep": 0.4, "final_accuracy_delta_rollback_minus_keep": -0.02},
        ]}
        result = analyze(payload, resamples=100, seed=8)
        self.assertEqual(result["triggered_seed_ids"], [2])
        self.assertEqual(result["triggered_loss_better_count"], 0)
        self.assertEqual(result["triggered_accuracy_better_count"], 0)

    def test_requires_positive_bootstrap_resamples(self):
        payload = {"seeds": [
            {"seed": 1, "delayed_rollback": {"observed_update_255_validation_loss_delta": 0.1},
             "final_loss_delta_rollback_minus_keep": -0.2, "final_accuracy_delta_rollback_minus_keep": 0.03},
            {"seed": 2, "delayed_rollback": {"observed_update_255_validation_loss_delta": -0.1},
             "final_loss_delta_rollback_minus_keep": 0.4, "final_accuracy_delta_rollback_minus_keep": -0.02},
        ]}
        with self.assertRaises(ValueError):
            analyze(payload, resamples=0)


if __name__ == "__main__":
    unittest.main()
