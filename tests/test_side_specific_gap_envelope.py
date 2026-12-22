import unittest

from experiments.causal_transportability.side_specific_gap_envelope import (
    exact_two_level_angle,
    run_side_specific_gap_envelope_sweep,
    side_specific_sine_envelope,
)


class SideSpecificGapEnvelopeTests(unittest.TestCase):
    def test_exact_angle_matches_closed_form(self):
        self.assertAlmostEqual(exact_two_level_angle(0.1, 0.5), 0.5 * __import__("math").atan(0.4), places=14)
        self.assertEqual(exact_two_level_angle(0.0, 1.0), 0.0)

    def test_larger_gap_retains_nontrivial_side_bound(self):
        result = run_side_specific_gap_envelope_sweep()
        row = result["records"][-1]
        self.assertAlmostEqual(row["epsilon"], 0.4)
        self.assertTrue(row["left_side_bound"]["nontrivial"])
        self.assertAlmostEqual(row["left_side_bound"]["sine_bound"], 2.0 / 3.0)
        self.assertFalse(row["common_min_gap_bound"]["nontrivial"])
        self.assertTrue(row["left_within_side_bound"])
        self.assertTrue(row["right_within_side_bound"])
        self.assertTrue(row["left_side_more_informative_than_common"])

    def test_side_bound_is_at_least_exact_observed_sine_for_grid(self):
        result = run_side_specific_gap_envelope_sweep()
        for row in result["records"]:
            for side in ("left", "right"):
                bound = row[f"{side}_side_bound"]["sine_bound"]
                observed = row[f"{side}_observed_sine"]
                if bound is not None:
                    self.assertLessEqual(observed, bound + 1e-14)

    def test_bound_becomes_unavailable_at_or_above_gap(self):
        result = side_specific_sine_envelope(1.0, 1.0)
        self.assertFalse(result["available"])
        self.assertIsNone(result["sine_bound"])

    def test_rejects_invalid_inputs(self):
        for args in ((-0.1, 1.0), (float("nan"), 1.0), (0.1, 0.0)):
            with self.assertRaises(ValueError):
                exact_two_level_angle(*args)
        with self.assertRaises(ValueError):
            run_side_specific_gap_envelope_sweep(gap_fractions=())
        with self.assertRaises(ValueError):
            run_side_specific_gap_envelope_sweep(gap_fractions=(1.0,))


if __name__ == "__main__":
    unittest.main()
