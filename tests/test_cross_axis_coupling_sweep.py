import unittest

from experiments.causal_transportability.cross_axis_coupling_sweep import (
    run_cross_axis_coupling_sweep,
)


class CrossAxisCouplingSweepTests(unittest.TestCase):
    def test_zero_cross_coupling_is_separable_control(self):
        result = run_cross_axis_coupling_sweep(cross_coupling_levels=(0.0,))
        row = result["records"][0]
        self.assertTrue(row["accepted_as_spd"])
        self.assertFalse(row["left_coordinate_leakage_exceeds_naive_side_bound"])
        self.assertFalse(row["right_coordinate_leakage_exceeds_naive_side_bound"])
        self.assertAlmostEqual(row["left_coordinate_leakage"] ** 2, row["matched_projector_diagonal"][0], places=12)
        self.assertAlmostEqual(row["right_coordinate_leakage"] ** 2, row["matched_projector_diagonal"][3], places=12)
        self.assertTrue(row["maximum_observed_sine_within_global_bound"])

    def test_cross_axis_terms_break_independent_side_envelopes(self):
        result = run_cross_axis_coupling_sweep(
            direct_coupling=0.02, cross_coupling_levels=(0.0, 0.1, 0.2)
        )
        self.assertGreater(result["naive_side_bound_violation_count"], 0)
        row = result["records"][1]
        self.assertTrue(row["left_coordinate_leakage_exceeds_naive_side_bound"] or row["right_coordinate_leakage_exceeds_naive_side_bound"])
        self.assertTrue(row["maximum_observed_sine_within_global_bound"])

    def test_direction_labels_come_from_projector_coordinates_not_sorted_angles(self):
        result = run_cross_axis_coupling_sweep(left_gap=1.0, right_gap=0.5, cross_coupling_levels=(0.1,))
        row = result["records"][0]
        diagonal = row["matched_projector_diagonal"]
        self.assertAlmostEqual(row["left_coordinate_leakage"] ** 2, diagonal[0], places=12)
        self.assertAlmostEqual(row["right_coordinate_leakage"] ** 2, diagonal[3], places=12)
        self.assertEqual(len(row["observed_sines_sorted"]), 2)
        self.assertNotIn("left_naive_bound_violated", row)
        self.assertNotIn("right_naive_bound_violated", row)

    def test_cross_coupling_sweep_is_monotone_in_recorded_operator_norm(self):
        result = run_cross_axis_coupling_sweep()
        norms = [row["perturbation_operator_norm"] for row in result["records"]]
        self.assertEqual(norms, sorted(norms))

    def test_fine_grid_localizes_left_and_right_violation_onsets(self):
        levels = tuple(index * 0.0005 for index in range(51))
        result = run_cross_axis_coupling_sweep(cross_coupling_levels=levels)
        rows = result["records"]
        left_flags = [
            row["left_coordinate_leakage_exceeds_naive_side_bound"]
            for row in rows
        ]
        right_flags = [
            row["right_coordinate_leakage_exceeds_naive_side_bound"]
            for row in rows
        ]
        self.assertFalse(left_flags[0])
        self.assertFalse(right_flags[0])
        self.assertTrue(left_flags[-1])
        self.assertTrue(right_flags[-1])
        left_first = left_flags.index(True)
        right_first = right_flags.index(True)
        self.assertGreater(left_first, 0)
        self.assertGreater(right_first, 0)
        self.assertFalse(left_flags[left_first - 1])
        self.assertFalse(right_flags[right_first - 1])

    def test_global_operator_norm_bound_controls_both_coordinate_leakages(self):
        # For the baseline projector P0 onto coordinates 1 and 2, each
        # external-coordinate leakage ||Q e_i|| is bounded by
        # ||Q-P0||_2 = sin(theta_max). This checks the implication directly,
        # rather than only checking the principal-angle summary field.
        levels = tuple(index * 0.0005 for index in range(51))
        result = run_cross_axis_coupling_sweep(cross_coupling_levels=levels)
        for row in result["records"]:
            self.assertTrue(row["global_min_gap_bound_available"])
            bound = row["global_min_gap_sine_bound"]
            self.assertLessEqual(row["left_coordinate_leakage"], bound + 1e-12)
            self.assertLessEqual(row["right_coordinate_leakage"], bound + 1e-12)

    def test_invalid_inputs_rejected(self):
        with self.assertRaises(ValueError):
            run_cross_axis_coupling_sweep(direct_coupling=-0.1)
        with self.assertRaises(ValueError):
            run_cross_axis_coupling_sweep(cross_coupling_levels=())
        with self.assertRaises(ValueError):
            run_cross_axis_coupling_sweep(cross_coupling_levels=(float("nan"),))


if __name__ == "__main__":
    unittest.main()
