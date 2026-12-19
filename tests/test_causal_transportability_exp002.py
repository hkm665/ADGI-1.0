import unittest
from experiments.causal_transportability.run_estimator_comparison_exp002 import run_experiment


class EstimatorComparisonEXP002Tests(unittest.TestCase):
    def test_moderate_overlap_produces_finite_estimates(self):
        result = run_experiment(replicates=20, seed=31)
        row = result["replicate_records"]["moderate_shift"][0]
        self.assertEqual(row["gate_status"], "ESTIMATION_ALLOWED_WITH_ASSUMPTIONS")
        self.assertTrue(all(abs(v) < 2 for v in row["estimates"].values()))
        self.assertGreater(row["weight_ess"], 100)

    def test_small_source_severe_shift_triggers_abstention(self):
        result = run_experiment(replicates=20, seed=37)
        rows = result["replicate_records"]["severe_shift_small_source"]
        self.assertTrue(all(r["weight_ess"] < 100 for r in rows))
        self.assertTrue(all(r["gate_status"] == "ABSTAIN_OVERLAP_ESS_BELOW_100" for r in rows))

    def test_measurement_error_is_preserved_as_stress_case(self):
        result = run_experiment(replicates=10, seed=43)
        cfg = result["scenario_design"]["measurement_error"]
        self.assertEqual(cfg["measurement_noise_sd"], 0.2)
        self.assertEqual(len(result["replicate_records"]["measurement_error"]), 10)


if __name__ == "__main__":
    unittest.main()
