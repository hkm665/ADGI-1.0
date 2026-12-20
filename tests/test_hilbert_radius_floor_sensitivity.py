import math
import unittest

from experiments.causal_transportability.analyze_hilbert_radius_floor import (
    radius_floor,
    sensitivity_grid,
)


class HilbertRadiusFloorSensitivityTests(unittest.TestCase):
    def test_frozen_configuration_matches_analytic_floor(self):
        got = radius_floor(
            alpha=0.0125, n=512, bound=1.0, smoothness=1.0, c1=0.5
        )
        self.assertAlmostEqual(got, 0.0792995908630286, places=14)

    def test_larger_admissible_caps_scale_the_log_floor_reciprocally(self):
        rows = sensitivity_grid()
        by_cap = {row["c1"]: row for row in rows}
        base = by_cap[0.5]["one_domain_radius_floor"]
        self.assertAlmostEqual(
            by_cap[0.75]["one_domain_radius_floor"] / base, 2.0 / 3.0
        )
        self.assertAlmostEqual(
            by_cap[0.8]["one_domain_radius_floor"] / base, 0.625
        )

    def test_two_domain_and_ate_scaling_are_consistent(self):
        row = sensitivity_grid(caps=(0.5,))[0]
        self.assertAlmostEqual(
            row["two_domain_mmd_radius_floor"],
            2.0 * row["one_domain_radius_floor"],
        )
        self.assertAlmostEqual(
            row["beta_scaled_ate_one_sided_expansion_floor"],
            0.20 * row["two_domain_mmd_radius_floor"],
        )
        self.assertAlmostEqual(
            row["corresponding_interval_width_contribution"],
            2.0 * row["beta_scaled_ate_one_sided_expansion_floor"],
        )

    def test_caps_outside_the_theorem_range_are_rejected(self):
        for cap in (0.0, -0.1, 0.800001, math.inf):
            with self.subTest(cap=cap), self.assertRaises(ValueError):
                radius_floor(
                    alpha=0.0125, n=512, bound=1.0, smoothness=1.0, c1=cap
                )

    def test_invalid_probability_and_sample_size_are_rejected(self):
        with self.assertRaises(ValueError):
            radius_floor(alpha=1.0, n=512, bound=1.0, smoothness=1.0, c1=0.5)
        with self.assertRaises(ValueError):
            radius_floor(alpha=0.0125, n=0, bound=1.0, smoothness=1.0, c1=0.5)


if __name__ == "__main__":
    unittest.main()
