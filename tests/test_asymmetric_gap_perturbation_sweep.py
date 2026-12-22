import unittest

from experiments.causal_transportability.asymmetric_gap_perturbation_sweep import (
    run_asymmetric_gap_perturbation_sweep,
)


class TestAsymmetricGapPerturbationSweep(unittest.TestCase):
    def test_unequal_gaps_separate_directional_responses(self):
        result = run_asymmetric_gap_perturbation_sweep(
            perturbation_gap_fractions=(0.0, 0.1, 0.2, 0.4, 0.6, 0.8)
        )
        self.assertEqual(result["record_count"], 18)
        self.assertEqual(result["baseline_lower_external_gap"], 1.0)
        self.assertEqual(result["baseline_upper_external_gap"], 0.5)
        self.assertEqual(result["baseline_minimum_external_gap"], 0.5)

        by_direction = {}
        for row in result["records"]:
            by_direction.setdefault(row["direction"], []).append(row)
            self.assertTrue(row["accepted_as_spd"])
            self.assertAlmostEqual(
                row["actual_perturbation_operator_norm"],
                row["requested_perturbation_norm"],
                places=12,
            )
            self.assertTrue(row["observed_within_recorded_bound"])
            self.assertAlmostEqual(
                row["baseline_minimum_external_gap"],
                min(
                    row["baseline_lower_external_gap"],
                    row["baseline_upper_external_gap"],
                ),
            )

        for rows in by_direction.values():
            angles = [
                row["overlap_matched_principal_angle_max_radians"]
                for row in rows
            ]
            self.assertEqual(angles[0], 0.0)
            self.assertTrue(
                all(left <= right + 1e-12 for left, right in zip(angles, angles[1:]))
            )

        lower = by_direction["lower_external_coupling"]
        upper = by_direction["upper_external_coupling"]
        both = by_direction["two_sided_coupling"]
        self.assertGreater(
            upper[2]["overlap_matched_principal_angle_max_radians"],
            lower[2]["overlap_matched_principal_angle_max_radians"],
        )
        self.assertAlmostEqual(
            both[2]["overlap_matched_principal_angle_min_radians"],
            lower[2]["overlap_matched_principal_angle_max_radians"],
            places=10,
        )
        self.assertAlmostEqual(
            both[2]["overlap_matched_principal_angle_max_radians"],
            upper[2]["overlap_matched_principal_angle_max_radians"],
            places=10,
        )

    def test_davis_kahan_comparison_becomes_trivial_after_half_gap_fraction(self):
        result = run_asymmetric_gap_perturbation_sweep(
            perturbation_gap_fractions=(0.4, 0.6, 0.8)
        )
        for row in result["records"]:
            if row["perturbation_gap_fraction"] == 0.4:
                self.assertTrue(row["bound_nontrivial"])
                self.assertLess(row["davis_kahan_sine_bound"], 1.0)
            else:
                self.assertFalse(row["bound_nontrivial"])
                self.assertEqual(row["davis_kahan_sine_bound"], 1.0)


    def test_overlap_matched_rank_two_is_not_same_as_degenerate_cluster(self):
        result = run_asymmetric_gap_perturbation_sweep(
            perturbation_gap_fractions=(0.0, 0.1)
        )
        rows = {
            (row["direction"], row["perturbation_gap_fraction"]): row
            for row in result["records"]
        }
        baseline = rows[("upper_external_coupling", 0.0)]
        perturbed = rows[("upper_external_coupling", 0.1)]

        self.assertEqual(baseline["overlap_matched_indices"], [1, 2])
        self.assertEqual(baseline["spectral_cluster_component_count"], 1)
        self.assertEqual(baseline["selected_spectral_rank_sum"], 2)

        # The perturbation splits the repeated eigenvalue pair numerically.
        # The continued target subspace remains rank two, but consists of two
        # separately resolved singleton spectral components.
        self.assertEqual(perturbed["overlap_matched_indices"], [1, 2])
        self.assertEqual(perturbed["spectral_cluster_component_count"], 2)
        self.assertEqual(perturbed["selected_spectral_rank_sum"], 2)
        self.assertEqual(
            [component["rank"] for component in perturbed["spectral_cluster_components"]],
            [1, 1],
        )
        self.assertEqual(perturbed["overlap_match_status"], "UNIQUE_OVERLAP_MATCH")

    def test_rejects_empty_negative_and_unit_or_larger_fractions(self):
        for fractions in ((), (-0.1,), (1.0,), (float("nan"),)):
            with self.subTest(fractions=fractions):
                with self.assertRaises(ValueError):
                    run_asymmetric_gap_perturbation_sweep(
                        perturbation_gap_fractions=fractions
                    )


if __name__ == "__main__":
    unittest.main()
