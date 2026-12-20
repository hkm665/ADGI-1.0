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

    def test_independent_truths_match_frozen_numeric_oracle_anchors(self):
        # Rounded constants are transcribed from the frozen protocol's
        # independently evaluated Gaussian determinant identities. This
        # catches coordinated drift in both the audit and DGP helper paths.
        expected = {
            ("moderate", 1.0): (0.0540324, 0.0570602, 0.0452145),
            ("severe", 1.0): (0.0540324, 0.0476767, 0.0862719),
            ("severe_small_source", 1.0): (0.0540324, 0.0476767, 0.0862719),
            ("moderate", 2.0): (0.1297457, 0.1309774, 0.0368196),
            ("severe", 2.0): (0.1297457, 0.1223624, 0.0852072),
            ("severe_small_source", 2.0): (0.1297457, 0.1223624, 0.0852072),
        }
        for (scenario, ell), reference in expected.items():
            actual = truth_for(scenario, ell)
            values = (
                actual["source_ate_truth"],
                actual["target_ate_truth"],
                actual["population_mmd"],
            )
            self.assertTrue(
                np.allclose(values, reference, rtol=0.0, atol=8e-7),
                msg=f"{scenario}|ell={ell}: {values} != {reference}",
            )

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
