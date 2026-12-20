"""Tests for independent Gaussian ATE and population RBF-MMD truth derivations."""
from __future__ import annotations

import unittest

import numpy as np

from experiments.causal_transportability.analytic_truth_audit import (
    SCENARIOS,
    audit_against_frozen_dgp,
    frozen_covariance,
    independent_population_rbf_mmd,
    truth_for,
)


class IndependentGaussianTruthAuditTests(unittest.TestCase):
    def test_independent_truths_match_frozen_dgp_helpers(self):
        result = audit_against_frozen_dgp()
        self.assertEqual(result["status"], "INDEPENDENT_GAUSSIAN_TRUTHS_MATCH_FROZEN_HELPERS")
        self.assertEqual(result["cells_checked"], 6)

    def test_population_mmd_is_zero_for_identical_gaussian_domains(self):
        source = frozen_covariance("source")
        for ell in (1.0, 2.0):
            self.assertAlmostEqual(independent_population_rbf_mmd(source, source, ell), 0.0, places=7)

    def test_six_frozen_cells_have_finite_truths(self):
        self.assertEqual(len(SCENARIOS), 3)
        for scenario in SCENARIOS:
            for ell in (1.0, 2.0):
                truth = truth_for(scenario, ell)
                self.assertEqual(set(truth), {"source_ate_truth", "target_ate_truth", "population_mmd"})
                self.assertTrue(all(np.isfinite(value) for value in truth.values()))
                self.assertGreater(truth["source_ate_truth"], 0.0)
                self.assertGreater(truth["target_ate_truth"], 0.0)
                self.assertGreaterEqual(truth["population_mmd"], 0.0)


if __name__ == "__main__":
    unittest.main()
