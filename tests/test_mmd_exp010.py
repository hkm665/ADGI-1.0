import unittest

import numpy as np

from experiments.causal_transportability.run_mmd_exp010 import (
    BETA,
    certification_gate,
    covariance,
    empirical_rbf_mmd,
    gaussian_ate,
    gaussian_rbf_mmd,
    mmd_upper_bound,
    source_ate_interval,
    target_interval,
    draw_replicate,
    tau,
)


class TestMmdExp010(unittest.TestCase):
    def test_covariances_positive_definite(self):
        for name in ("source", "moderate", "severe"):
            self.assertGreater(np.linalg.eigvalsh(covariance(name)).min(), 0.0)

    def test_analytic_ate_matches_large_monte_carlo(self):
        cov = covariance("moderate")
        analytic = gaussian_ate(cov, 1.0)
        rng = np.random.default_rng(20261230)
        x = rng.multivariate_normal(np.zeros(4), cov, 300000)
        empirical = np.mean(BETA * np.exp(-np.sum(x*x, axis=1)/2.0))
        self.assertAlmostEqual(analytic, empirical, delta=0.001)

    def test_population_mmd_nonnegative_and_symmetric(self):
        s, t = covariance("source"), covariance("severe")
        a = gaussian_rbf_mmd(s, t, 1.0)
        b = gaussian_rbf_mmd(t, s, 1.0)
        self.assertGreaterEqual(a, 0.0)
        self.assertAlmostEqual(a, b, places=12)

    def test_identical_distributions_have_zero_population_mmd(self):
        s = covariance("source")
        self.assertAlmostEqual(gaussian_rbf_mmd(s, s, 1.0), 0.0, places=10)

    def test_empirical_mmd_identical_samples_zero(self):
        rng = np.random.default_rng(4)
        x = rng.normal(size=(90, 4))
        self.assertAlmostEqual(empirical_rbf_mmd(x, x, 1.0), 0.0, places=10)

    def test_empirical_mmd_nonnegative(self):
        rng = np.random.default_rng(5)
        x = rng.normal(size=(80, 4))
        y = rng.normal(loc=0.3, size=(75, 4))
        self.assertGreaterEqual(empirical_rbf_mmd(x, y, 1.2), 0.0)

    def test_mmd_upper_bound_dominates_empirical_value(self):
        self.assertGreater(mmd_upper_bound(0.12, 512, 512), 0.12)

    def test_source_interval_contains_observed_difference(self):
        y = np.array([0.0, 1.0, 0.2, 0.8, 1.1, 0.4])
        a = np.array([0, 1, 0, 1, 1, 0])
        estimate, low, high, radius = source_ate_interval(y, a)
        self.assertLessEqual(low, estimate)
        self.assertGreaterEqual(high, estimate)
        self.assertGreater(radius, 0.0)

    def test_target_interval_expands_by_norm_times_mmd(self):
        low, high = target_interval(-0.1, 0.2, 0.5, 0.2, drift_bound=0.0)
        self.assertAlmostEqual(low, -0.2)
        self.assertAlmostEqual(high, 0.3)

    def test_missing_drift_bound_returns_unbounded_interval(self):
        low, high = target_interval(-0.1, 0.2, 0.5, 0.2)
        self.assertEqual(low, float("-inf"))
        self.assertEqual(high, float("inf"))

    def test_bounded_drift_expands_target_interval(self):
        low, high = target_interval(-0.1, 0.2, 0.5, 0.2, drift_bound=0.1)
        self.assertAlmostEqual(low, -0.3)
        self.assertAlmostEqual(high, 0.4)

    def test_missing_rkhs_norm_certificate_blocks(self):
        gate = certification_gate(source_identified=True, rkhs_norm_certified=False,
                                   conditional_effect_invariant=True, drift_bound=None)
        self.assertFalse(gate["certified"])
        self.assertIn("RKHS_EFFECT_NORM_UNCERTIFIED", gate["reasons"])

    def test_unbounded_effect_drift_blocks(self):
        gate = certification_gate(source_identified=True, rkhs_norm_certified=True,
                                   conditional_effect_invariant=False, drift_bound=None)
        self.assertFalse(gate["certified"])
        self.assertIn("TARGET_EFFECT_DRIFT_UNBOUNDED", gate["reasons"])

    def test_bounded_effect_drift_is_accepted_as_sensitivity(self):
        gate = certification_gate(source_identified=True, rkhs_norm_certified=True,
                                   conditional_effect_invariant=False, drift_bound=0.1)
        self.assertTrue(gate["certified"])


if __name__ == "__main__":
    unittest.main()
