import unittest

from experiments.causal_transportability.contraction_boundary_sweep import (
    run_contraction_boundary_sweep,
)


class ContractionBoundarySweepTests(unittest.TestCase):
    def test_approach_to_half_gap_boundary_remains_inside_strict_domain(self):
        result = run_contraction_boundary_sweep()
        self.assertEqual(result["record_count"], 7)
        self.assertTrue(result["all_bounds_hold"])
        self.assertTrue(result["radius_monotone_non_decreasing"])
        self.assertTrue(result["contraction_constant_monotone_non_decreasing"])
        self.assertLess(result["maximum_projector_disagreement"], 1e-10)
        last = result["records"][-1]
        self.assertAlmostEqual(last["realized_q"], 0.4999, places=12)
        self.assertLess(last["contraction_constant"], 1.0)
        self.assertLess(last["fixed_point_residual"], 1e-12)

    def test_exact_half_and_above_are_not_included_in_the_theorem_domain(self):
        with self.assertRaises(ValueError):
            run_contraction_boundary_sweep((0.5,))
        with self.assertRaises(ValueError):
            run_contraction_boundary_sweep((0.5001,))

    def test_empty_and_nonfinite_grid_rejected(self):
        with self.assertRaises(ValueError):
            run_contraction_boundary_sweep(())
        with self.assertRaises(ValueError):
            run_contraction_boundary_sweep((float("nan"),))


if __name__ == "__main__":
    unittest.main()
