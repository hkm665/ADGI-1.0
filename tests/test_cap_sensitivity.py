import unittest

from experiments.causal_transportability.run_cap_sensitivity import run_cap_sensitivity


class CapSensitivityTests(unittest.TestCase):
    def test_small_grid_is_complete_and_deterministic(self):
        kwargs = dict(
            seed=12345,
            source_size_grid=(64, 96),
            target_size=128,
            seed_offsets=(0,),
            order_replicates=2,
            c1_grid=(0.5, 0.8),
            c2_grid=(0.125, 0.5),
        )
        first = run_cap_sensitivity(**kwargs)
        second = run_cap_sensitivity(**kwargs)
        self.assertEqual(first, second)
        self.assertEqual(first["record_count"], 16)
        self.assertEqual(first["status"], "ENGINEERING_CAP_SENSITIVITY_NOT_COVERAGE_EVIDENCE")
        for row in first["records"]:
            self.assertGreaterEqual(row["source"]["cap_hit_fraction"], 0.0)
            self.assertLessEqual(row["source"]["cap_hit_fraction"], 1.0)
            self.assertGreaterEqual(row["target"]["cap_hit_fraction"], 0.0)
            self.assertLessEqual(row["target"]["cap_hit_fraction"], 1.0)
            self.assertLessEqual(row["source"]["max_cap_hit_run"], row["n_source"])
            self.assertLessEqual(row["target"]["max_cap_hit_run"], row["n_target"])
            self.assertTrue(row["mmd_upper"] >= row["weighted_empirical_mmd"])

    def test_rejects_non_increasing_sizes(self):
        with self.assertRaises(ValueError):
            run_cap_sensitivity(
                source_size_grid=(96, 64),
                target_size=128,
                seed_offsets=(0,),
                order_replicates=1,
            )

    def test_rejects_target_smaller_than_source(self):
        with self.assertRaises(ValueError):
            run_cap_sensitivity(
                source_size_grid=(64, 96),
                target_size=80,
                seed_offsets=(0,),
                order_replicates=1,
            )


if __name__ == "__main__":
    unittest.main()
