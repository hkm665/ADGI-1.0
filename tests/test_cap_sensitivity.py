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
        paired = {}
        for row in first["records"]:
            key = (row["seed_index"], row["n_source"], row["c1"], row["c2"])
            paired.setdefault(key, {})[row["order_index"]] = row
            self.assertGreaterEqual(row["source"]["cap_hit_fraction"], 0.0)
            self.assertLessEqual(row["source"]["cap_hit_fraction"], 1.0)
            self.assertGreaterEqual(row["target"]["cap_hit_fraction"], 0.0)
            self.assertLessEqual(row["target"]["cap_hit_fraction"], 1.0)
            self.assertLessEqual(row["source"]["max_cap_hit_run"], row["n_source"])
            self.assertLessEqual(row["target"]["max_cap_hit_run"], row["n_target"])
            self.assertTrue(row["mmd_upper"] >= row["weighted_empirical_mmd"])
        for orders in paired.values():
            self.assertEqual(set(orders), {0, 1})
            identity, shuffled = orders[0], orders[1]
            self.assertEqual(identity["source_membership_sha256"], shuffled["source_membership_sha256"])
            self.assertEqual(identity["target_membership_sha256"], shuffled["target_membership_sha256"])
            self.assertNotEqual(identity["source_order_sha256"], shuffled["source_order_sha256"])
            self.assertNotEqual(identity["target_order_sha256"], shuffled["target_order_sha256"])
            self.assertEqual(identity["order_policy"], "identity")
            self.assertEqual(shuffled["order_policy"], "within_fixed_membership_random_permutation")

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
