import unittest

from experiments.causal_transportability.cross_axis_coupling_sweep import (
    run_cross_axis_coupling_sweep,
)


class CrossAxisCouplingSweepTests(unittest.TestCase):
    def test_zero_cross_coupling_is_separable_control(self):
        result = run_cross_axis_coupling_sweep(cross_coupling_levels=(0.0,))
        row = result["records"][0]
        self.assertTrue(row["accepted_as_spd"])
        self.assertFalse(row["left_naive_bound_violated"])
        self.assertFalse(row["right_naive_bound_violated"])
        self.assertTrue(row["maximum_observed_sine_within_global_bound"])

    def test_cross_axis_terms_break_independent_side_envelopes(self):
        result = run_cross_axis_coupling_sweep(
            direct_coupling=0.02, cross_coupling_levels=(0.0, 0.1, 0.2)
        )
        self.assertGreater(result["naive_side_bound_violation_count"], 0)
        row = result["records"][1]
        self.assertTrue(row["left_naive_bound_violated"] or row["right_naive_bound_violated"])
        self.assertTrue(row["maximum_observed_sine_within_global_bound"])

    def test_cross_coupling_sweep_is_monotone_in_recorded_operator_norm(self):
        result = run_cross_axis_coupling_sweep()
        norms = [row["perturbation_operator_norm"] for row in result["records"]]
        self.assertEqual(norms, sorted(norms))

    def test_invalid_inputs_rejected(self):
        with self.assertRaises(ValueError):
            run_cross_axis_coupling_sweep(direct_coupling=-0.1)
        with self.assertRaises(ValueError):
            run_cross_axis_coupling_sweep(cross_coupling_levels=())
        with self.assertRaises(ValueError):
            run_cross_axis_coupling_sweep(cross_coupling_levels=(float("nan"),))


if __name__ == "__main__":
    unittest.main()
