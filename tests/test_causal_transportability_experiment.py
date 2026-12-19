import unittest
import numpy as np

from experiments.causal_transportability.run_transportability_experiment import run_experiment


class CausalTransportabilityExperimentTests(unittest.TestCase):
    def test_transport_recovers_target_ate_under_observed_effect_modifier(self):
        result = run_experiment(replicates=80, n_source=5000, n_target=5000, seed=17)
        summary = result["scenarios"]["observed_effect_modifier"]
        self.assertLess(abs(summary["transport_bias"]), 0.015)
        self.assertLess(summary["transport_rmse"], 0.055)
        self.assertGreaterEqual(summary["transport_ci95_coverage"], 0.90)
        self.assertGreater(abs(summary["naive_source_ate_bias"]), 0.10)
        self.assertLess(abs(summary["target_oracle_bias"]), 0.02)

    def test_hidden_effect_modifier_exposes_untestable_assumption(self):
        result = run_experiment(replicates=80, n_source=5000, n_target=5000, seed=29)
        summary = result["scenarios"]["hidden_effect_modifier"]
        self.assertLess(summary["transport_bias"], -0.15)
        self.assertLess(abs(summary["target_oracle_bias"]), 0.02)
        row = result["replicate_records"]["hidden_effect_modifier"][0]
        self.assertIn("untestable assumption", row["warning"])
        self.assertTrue(np.allclose(row["sensitivity_interval_if_target_p_u_in_0_2_0_8"], [0.18, 0.42]))
        self.assertLessEqual(row["sensitivity_interval_if_target_p_u_in_0_2_0_8"][0], row["truth"])
        self.assertGreaterEqual(row["sensitivity_interval_if_target_p_u_in_0_2_0_8"][1], row["truth"])

    def test_positivity_violation_is_rejected_not_extrapolated(self):
        result = run_experiment(replicates=10, n_source=1000, n_target=1000, seed=41)
        summary = result["scenarios"]["positivity_violation"]
        self.assertEqual(summary["support_rejections"], 10)
        row = result["replicate_records"]["positivity_violation"][0]
        self.assertIsNone(row["transport"]["estimate"])
        self.assertEqual(row["transport"]["status"], "UNIDENTIFIED_SUPPORT_VIOLATION")


if __name__ == "__main__":
    unittest.main()
