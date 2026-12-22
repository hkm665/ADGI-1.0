import unittest

from experiments.causal_transportability.cross_axis_graph_contraction_bound import (
    run_cross_axis_graph_contraction_sweep,
)


class CrossAxisGraphContractionTests(unittest.TestCase):
    def test_symmetric_cross_axis_sweep_satisfies_both_row_bounds(self):
        result = run_cross_axis_graph_contraction_sweep()
        self.assertEqual(result["record_count"], 41)
        self.assertEqual(result["available_record_count"], 41)
        self.assertTrue(result["all_available_bounds_hold"])
        self.assertLess(result["maximum_graph_projector_disagreement"], 1e-10)
        for row in result["records"]:
            self.assertLess(row["contraction_constant"], 1.0)
            self.assertGreater(row["left_denominator"], 0.0)
            self.assertGreater(row["right_denominator"], 0.0)

    def test_asymmetric_coupling_rows_and_gaps_are_handled_separately(self):
        result = run_cross_axis_graph_contraction_sweep(
            cross_coupling_levels=(0.0, 0.05, 0.1),
            direct_left=0.01,
            direct_right=0.04,
            cross_left=0.08,
            cross_right=0.02,
            left_gap=1.2,
            right_gap=0.7,
        )
        self.assertTrue(result["all_available_bounds_hold"])
        row = result["records"][1]
        self.assertNotAlmostEqual(row["left_full_coupling_row_norm"], row["right_full_coupling_row_norm"])
        self.assertNotAlmostEqual(row["left_row_leakage_bound"], row["right_row_leakage_bound"])
        self.assertLess(row["graph_vs_matched_projector_operator_distance"], 1e-10)

    def test_contraction_domain_fails_closed_at_and_above_half_gap_ratio(self):
        result = run_cross_axis_graph_contraction_sweep(
            cross_coupling_levels=(0.0,), direct_left=0.3, direct_right=0.3,
            left_gap=1.0, right_gap=0.5,
        )
        row = result["records"][0]
        self.assertEqual(row["status"], "CONTRACTION_DOMAIN_UNAVAILABLE")
        self.assertIsNone(row["left_row_leakage_bound"])
        self.assertIsNone(row["right_row_leakage_bound"])

    def test_zero_coupling_has_zero_radius_and_zero_leakage(self):
        result = run_cross_axis_graph_contraction_sweep(
            cross_coupling_levels=(0.0,), direct_left=0.0, direct_right=0.0,
            left_gap=1.0, right_gap=0.5,
        )
        row = result["records"][0]
        self.assertEqual(row["contraction_radius"], 0.0)
        self.assertEqual(row["left_row_leakage_bound"], 0.0)
        self.assertEqual(row["right_row_leakage_bound"], 0.0)
        self.assertAlmostEqual(row["left_observed_coordinate_leakage"], 0.0, places=12)
        self.assertAlmostEqual(row["right_observed_coordinate_leakage"], 0.0, places=12)

    def test_invalid_inputs_rejected(self):
        with self.assertRaises(ValueError):
            run_cross_axis_graph_contraction_sweep(left_gap=0.0)
        with self.assertRaises(ValueError):
            run_cross_axis_graph_contraction_sweep(cross_coupling_levels=())


if __name__ == "__main__":
    unittest.main()
