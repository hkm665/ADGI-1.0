import unittest

from experiments.causal_transportability.cross_axis_coupled_row_bound import (
    run_cross_axis_coupled_row_bound_sweep,
)


class CrossAxisCoupledRowBoundTests(unittest.TestCase):
    def test_full_coupling_row_norm_restores_side_specific_control(self):
        result = run_cross_axis_coupled_row_bound_sweep(
            cross_coupling_levels=(0.0, 0.025, 0.05, 0.1, 0.15, 0.2)
        )
        self.assertEqual(result["available_record_count"], 6)
        self.assertTrue(result["all_available_bounds_hold"])
        for row in result["records"]:
            self.assertLessEqual(
                row["left_observed_coordinate_leakage"],
                row["left_row_leakage_bound"] + 1e-12,
            )
            self.assertLessEqual(
                row["right_observed_coordinate_leakage"],
                row["right_row_leakage_bound"] + 1e-12,
            )

    def test_bound_uses_full_row_norm_not_direct_entry(self):
        result = run_cross_axis_coupled_row_bound_sweep(cross_coupling_levels=(0.1,))
        row = result["records"][0]
        self.assertAlmostEqual(row["left_full_coupling_row_norm"], (0.02**2 + 0.1**2) ** 0.5)
        self.assertAlmostEqual(row["right_full_coupling_row_norm"], (0.02**2 + 0.1**2) ** 0.5)
        self.assertGreater(row["left_row_leakage_bound"], 0.02)
        self.assertGreater(row["right_row_leakage_bound"], 0.02)

    def test_zero_cross_coupling_reduces_to_direct_row_coupling(self):
        row = run_cross_axis_coupled_row_bound_sweep(cross_coupling_levels=(0.0,))["records"][0]
        self.assertAlmostEqual(row["left_full_coupling_row_norm"], 0.02)
        self.assertAlmostEqual(row["right_full_coupling_row_norm"], 0.02)
        self.assertTrue(row["left_bound_available_and_holds"])
        self.assertTrue(row["right_bound_available_and_holds"])

    def test_bound_fails_closed_when_global_tangent_is_unavailable(self):
        result = run_cross_axis_coupled_row_bound_sweep(
            direct_coupling=0.4, cross_coupling_levels=(0.4,), left_gap=1.0, right_gap=0.5
        )
        row = result["records"][0]
        self.assertIsNone(row["global_tangent_bound"])
        self.assertIsNone(row["left_row_leakage_bound"])
        self.assertIsNone(row["right_row_leakage_bound"])

    def test_invalid_inputs_rejected(self):
        with self.assertRaises(ValueError):
            run_cross_axis_coupled_row_bound_sweep(left_gap=0.0)
        with self.assertRaises(ValueError):
            run_cross_axis_coupled_row_bound_sweep(cross_coupling_levels=())


if __name__ == "__main__":
    unittest.main()
