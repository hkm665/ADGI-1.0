import itertools
import unittest

import numpy as np

from experiments.causal_transportability.finite_population_martingale_audit import (
    finite_population_martingale_confidence_ball,
)


class FinitePopulationMartingaleAuditTests(unittest.TestCase):
    def setUp(self):
        # Four unit-norm vectors; their Gram matrix is a valid finite RKHS Gram.
        self.population = np.asarray(
            [[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0]]
        )
        self.gram = self.population @ self.population.T

    def test_centered_draws_have_zero_conditional_mean_and_norm_at_most_two_b(self):
        n = len(self.population)
        for order in itertools.permutations(range(n)):
            remaining = list(range(n))
            for t, index in enumerate(order):
                conditional_mean = self.population[remaining].mean(axis=0)
                martingale_difference = self.population[index] - conditional_mean
                self.assertLessEqual(np.linalg.norm(martingale_difference), 2.0 + 1e-12)
                # The conditional expectation of X_t - m_{t-1} over the
                # remaining units is exactly zero by construction.
                centered_remaining = self.population[remaining] - conditional_mean
                self.assertTrue(np.allclose(centered_remaining.mean(axis=0), 0.0, atol=1e-12))
                remaining.remove(index)

    def test_drift_envelope_and_weighted_decomposition_hold_for_every_order(self):
        n = len(self.population)
        parent_mean = self.population.mean(axis=0)
        for order in itertools.permutations(range(n)):
            result = finite_population_martingale_confidence_ball(
                self.gram, np.asarray(order), 0.05, bound=1.0
            )
            self.assertTrue(
                np.all(
                    result["per_draw_drift_norms"]
                    <= 2.0 * np.arange(n) / n + 1e-12
                )
            )
            self.assertLessEqual(
                result["exact_weighted_drift_diagnostic"],
                result["drift_envelope"] + 1e-12,
            )
            self.assertGreater(result["martingale_radius"], 0.0)
            self.assertGreaterEqual(
                result["total_radius_to_parent_mean"],
                result["martingale_radius"],
            )

    def test_duplicate_or_invalid_indices_are_rejected(self):
        for indices in (
            np.asarray([0, 1, 1]),
            np.asarray([0, 1, 4]),
            np.asarray([], dtype=int),
        ):
            with self.subTest(indices=indices), self.assertRaises(ValueError):
                finite_population_martingale_confidence_ball(
                    self.gram, indices, 0.05
                )

    def test_parent_feature_bound_is_enforced(self):
        with self.assertRaises(ValueError):
            finite_population_martingale_confidence_ball(
                self.gram, np.asarray([0, 1]), 0.05, bound=0.5
            )


if __name__ == "__main__":
    unittest.main()
