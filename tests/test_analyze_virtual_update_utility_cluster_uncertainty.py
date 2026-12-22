import unittest
import numpy as np

from scripts.analyze_virtual_update_utility_cluster_uncertainty import (
    analyze, bootstrap_uncertainty, collect_rows, seed_blocks,
)


def make_payload():
    seeds = []
    for seed in range(1, 9):
        steps = []
        for update, position_effect in ((254, -0.02), (255, -0.01), (256, 0.005)):
            projection = -0.03 + seed * 0.0007 + (update - 254) * 0.0002
            actual_delta = 0.35 * projection + position_effect + (seed - 4.5) * 0.0001
            steps.append({
                "update": update,
                "skipped": False,
                "virtual_optimizer_step_max_abs_error": 0.0,
                "virtual_first_order_predicted_validation_loss_delta": projection,
                "validation_before": {"loss": 1.0},
                "validation_after": {"loss": 1.0 + actual_delta},
            })
        seeds.append({
            "seed": seed,
            "within_run_no_skip_repeat_exact": True,
            "candidate_prefix_pairs_match": True,
            "baseline_reference": {"steps": steps},
        })
    return {"seeds": seeds}


class ClusterUncertaintyTests(unittest.TestCase):
    def test_seed_blocks_keep_all_three_updates_together(self):
        rows = collect_rows(make_payload(), {1, 2, 3})
        blocks = seed_blocks(rows)
        self.assertEqual(set(blocks), {1, 2, 3})
        self.assertTrue(all(len(block) == 3 for block in blocks.values()))

    def test_hierarchical_bootstrap_is_reproducible_and_reports_intervals(self):
        payload = make_payload()
        cal = collect_rows(payload, {1, 2, 3, 4})
        hold = collect_rows(payload, {5, 6, 7, 8})
        a = bootstrap_uncertainty(cal, hold, n_resamples=1000, random_seed=91)
        b = bootstrap_uncertainty(cal, hold, n_resamples=1000, random_seed=91)
        self.assertEqual(a, b)
        self.assertEqual(a["requested_resamples"], 1000)
        self.assertGreater(a["valid_resamples"], 0)
        self.assertGreaterEqual(a["invalid_rank_resamples"], 0)
        for key in ("mae_gain_baseline_minus_model", "rmse_gain_baseline_minus_model"):
            self.assertEqual(len(a[key]["ci95_percentile"]), 2)
            self.assertTrue(np.all(np.isfinite(a[key]["ci95_percentile"])))

    def test_analyze_requires_disjoint_seed_sets_and_reports_seed_wins(self):
        result = analyze(make_payload(), [1, 2, 3, 4], [5, 6, 7, 8],
                         n_resamples=1000, random_seed=17)
        self.assertEqual(result["holdout_rows"], 12)
        self.assertIn("4 calibration and 4 holdout seed clusters", result["claim_boundary"])
        self.assertEqual(result["holdout_point_estimates"]["seeds_model_better"]["total"], 4)
        self.assertEqual(result["reproducibility"]["max_virtual_optimizer_step_abs_error"], 0.0)
        with self.assertRaises(ValueError):
            analyze(make_payload(), [1, 2, 3, 4], [4, 5, 6, 7],
                    n_resamples=1000, random_seed=17)


if __name__ == "__main__":
    unittest.main()
