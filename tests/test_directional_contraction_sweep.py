import unittest

from experiments.causal_transportability.directional_contraction_sweep import (
    run_directional_contraction_sweep,
)


class DirectionalContractionSweepTests(unittest.TestCase):
    def test_directional_rank_one_grid_preserves_both_row_bounds(self):
        result = run_directional_contraction_sweep()
        self.assertEqual(result["record_count"], 125)
        self.assertTrue(result["all_row_bounds_hold"])
        self.assertLess(result["maximum_projector_disagreement"], 1e-10)
        self.assertLess(result["maximum_fixed_point_residual"], 1e-12)
        self.assertEqual(result["records"][-1]["requested_q"], 0.4999)

    def test_invalid_q_or_angle_grids_fail_closed(self):
        with self.assertRaises(ValueError):
            run_directional_contraction_sweep((0.5,))
        with self.assertRaises(ValueError):
            run_directional_contraction_sweep((), (0.0,))
        with self.assertRaises(ValueError):
            run_directional_contraction_sweep((0.2,), (float("nan"),))
        with self.assertRaises(ValueError):
            run_directional_contraction_sweep((0.2,), (2.0,))


if __name__ == "__main__":
    unittest.main()
