import unittest

from experiments.causal_transportability.cross_axis_onset_sensitivity import (
    DEFAULT_CASES, run_cross_axis_onset_sensitivity,
)


class CrossAxisOnsetSensitivityTests(unittest.TestCase):
    def test_default_parameter_matrix_is_deterministic_and_well_formed(self):
        result = run_cross_axis_onset_sensitivity()
        self.assertEqual(result, run_cross_axis_onset_sensitivity())
        self.assertEqual(result["case_count"], 5)
        for record in result["records"]:
            self.assertEqual(record["record_count"], 101)
            self.assertTrue(record["all_rows_spd"])
            self.assertTrue(record["global_bound_available_all_rows"])
            self.assertTrue(record["global_bound_covers_both_coordinate_leakages_all_rows"])

    def test_onset_intervals_are_one_grid_step_and_first_sampled_exceedances(self):
        result = run_cross_axis_onset_sensitivity(cases=(DEFAULT_CASES[0],))
        for side in ("left", "right"):
            onset = result["records"][0][f"{side}_onset"]
            self.assertEqual(onset["status"], "FIRST_SAMPLED_EXCEEDANCE")
            low, high = onset["grid_localized_interval"]
            self.assertAlmostEqual(high - low, 0.00025, places=12)
            self.assertEqual(high, onset["first_violating_cross_coupling"])

    def test_no_violation_is_reported_as_grid_limited(self):
        case = {"name": "weak_cross", "direct_coupling": 0.02, "left_gap": 1.0, "right_gap": 0.5}
        result = run_cross_axis_onset_sensitivity(cases=(case,), cross_coupling_max=1e-9, grid_step=5e-10)
        for side in ("left", "right"):
            onset = result["records"][0][f"{side}_onset"]
            self.assertEqual(onset["status"], "NO_VIOLATION_WITHIN_GRID")
            self.assertIsNone(onset["grid_localized_interval"])

    def test_invalid_grid_and_duplicate_names_rejected(self):
        with self.assertRaises(ValueError):
            run_cross_axis_onset_sensitivity(cross_coupling_max=0.001, grid_step=0.0003)
        duplicate = (DEFAULT_CASES[0], dict(DEFAULT_CASES[0]))
        with self.assertRaises(ValueError):
            run_cross_axis_onset_sensitivity(cases=duplicate)


if __name__ == "__main__":
    unittest.main()
