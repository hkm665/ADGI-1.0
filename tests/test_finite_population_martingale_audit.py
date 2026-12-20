import itertools
import unittest

import numpy as np

from experiments.causal_transportability.hilbert_empirical_bernstein import (
    hilbert_empirical_bernstein_from_gram,
)

from experiments.causal_transportability.finite_population_martingale_audit import (
    finite_population_martingale_confidence_ball,
    finite_population_martingale_mmd,
    finite_population_martingale_population_mmd,
    finite_population_martingale_population_mmd_from_features,
    full_parent_hilbert_eb_population_mmd_from_grams,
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
            self.assertAlmostEqual(
                result["total_radius_to_parent_mean"],
                result["martingale_radius"] + result["exact_weighted_drift_diagnostic"],
            )
            self.assertLessEqual(
                result["total_radius_to_parent_mean"],
                result["total_radius_using_deterministic_envelope"] + 1e-12,
            )
            self.assertEqual(
                result["drift_correction_method"], "EXACT_REALIZED_GRAM_NORM"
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


    def test_negative_parent_gram_diagonal_is_rejected(self):
        invalid = self.gram.copy()
        invalid[0, 0] = -0.1
        with self.assertRaisesRegex(ValueError, "diagonal must be nonnegative"):
            finite_population_martingale_confidence_ball(
                invalid, np.asarray([0, 1]), 0.05, bound=1.0
            )

    def test_two_domain_bound_covers_exact_finite_parent_mmd_for_all_orders(self):
        source = self.population.copy()
        target = np.asarray(
            [[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0]]
        )
        source_gram = source @ source.T
        target_gram = target @ target.T
        cross_gram = source @ target.T
        exact_parent_mmd = np.linalg.norm(source.mean(axis=0) - target.mean(axis=0))

        for source_order in itertools.permutations(range(len(source))):
            for target_order in itertools.permutations(range(len(target))):
                result = finite_population_martingale_mmd(
                    source_gram,
                    target_gram,
                    cross_gram,
                    np.asarray(source_order),
                    np.asarray(target_order),
                    0.05,
                    bound=1.0,
                )
                self.assertGreaterEqual(
                    result["mmd_upper_to_finite_parent_means"],
                    exact_parent_mmd - 1e-10,
                )
                self.assertAlmostEqual(result["alpha_source"], 0.025)
                self.assertAlmostEqual(result["alpha_target"], 0.025)
                self.assertFalse(result["outer_parent_sampling_uncertainty_included"])
                self.assertEqual(
                    result["conditional_scope"], "FIXED_FINITE_PARENT_POPULATIONS"
                )

    def test_two_domain_bound_rejects_bad_cross_gram_shape_and_alpha(self):
        with self.assertRaisesRegex(ValueError, "cross parent Gram dimensions"):
            finite_population_martingale_mmd(
                self.gram, self.gram, np.zeros((3, 4)),
                np.asarray([0, 1]), np.asarray([0, 1]), 0.05,
            )
        with self.assertRaises(ValueError):
            finite_population_martingale_mmd(
                self.gram, self.gram, self.gram,
                np.asarray([0, 1]), np.asarray([0, 1]), float("nan"),
            )


    def test_population_mmd_adds_two_outer_iid_parent_radii(self):
        source = self.population.copy()
        target = np.asarray(
            [[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0]]
        )
        source_gram = source @ source.T
        target_gram = target @ target.T
        cross_gram = source @ target.T
        alpha = 0.05
        result = finite_population_martingale_population_mmd(
            source_gram,
            target_gram,
            cross_gram,
            np.asarray([0, 1, 2, 3]),
            np.asarray([0, 1, 2, 3]),
            alpha,
            bound=1.0,
            outer_method="mcdiarmid_expectation",
        )
        expected_outer = (
            1.0 / np.sqrt(4.0)
            + np.sqrt(2.0 * np.log(1.0 / (alpha / 4.0)) / 4.0)
        )
        self.assertAlmostEqual(result["source_outer_parent_radius"], expected_outer)
        self.assertAlmostEqual(result["target_outer_parent_radius"], expected_outer)
        self.assertAlmostEqual(result["alpha_inner_source"], alpha / 4.0)
        self.assertAlmostEqual(result["alpha_inner_target"], alpha / 4.0)
        self.assertAlmostEqual(result["alpha_outer_source"], alpha / 4.0)
        self.assertAlmostEqual(result["alpha_outer_target"], alpha / 4.0)
        self.assertAlmostEqual(
            result["population_mmd_upper"],
            result["finite_parent_mmd_upper"] + 2.0 * expected_outer,
        )
        self.assertFalse(result["cross_domain_independence_required"])

    def test_population_mmd_hilbert_eb_outer_uses_exact_parent_center_shift(self):
        source = self.population.copy()
        target = np.asarray(
            [[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0]]
        )
        source_gram = source @ source.T
        target_gram = target @ target.T
        cross_gram = source @ target.T
        alpha = 0.05
        result = finite_population_martingale_population_mmd(
            source_gram,
            target_gram,
            cross_gram,
            np.asarray([0, 1, 2, 3]),
            np.asarray([0, 1, 2, 3]),
            alpha,
            bound=1.0,
        )
        source_outer_eb = hilbert_empirical_bernstein_from_gram(
            source_gram, alpha / 4.0, bound=1.0
        )
        target_outer_eb = hilbert_empirical_bernstein_from_gram(
            target_gram, alpha / 4.0, bound=1.0
        )
        source_shift = np.linalg.norm(
            source_outer_eb["weights"] @ source - source.mean(axis=0)
        )
        target_shift = np.linalg.norm(
            target_outer_eb["weights"] @ target - target.mean(axis=0)
        )
        expected_source = source_outer_eb["radius"] + source_shift
        expected_target = target_outer_eb["radius"] + target_shift
        self.assertEqual(result["outer_method"], "hilbert_eb_exact_shift")
        self.assertAlmostEqual(result["source_outer_parent_radius"], expected_source)
        self.assertAlmostEqual(result["target_outer_parent_radius"], expected_target)
        self.assertAlmostEqual(
            result["source_outer_exact_weighted_center_shift"], source_shift
        )
        self.assertAlmostEqual(
            result["target_outer_exact_weighted_center_shift"], target_shift
        )
        self.assertAlmostEqual(
            result["population_mmd_upper"],
            result["finite_parent_mmd_upper"] + expected_source + expected_target,
        )
        self.assertAlmostEqual(
            result["population_mmd_upper_hilbert_eb_exact_shift"],
            result["population_mmd_upper"],
        )
        self.assertAlmostEqual(
            result["alpha_inner_source"]
            + result["alpha_inner_target"]
            + result["alpha_outer_source"]
            + result["alpha_outer_target"],
            alpha,
        )


    def test_full_parent_hilbert_eb_path_uses_unweighted_center_and_two_event_budget(self):
        source = self.population.copy()
        target = np.asarray(
            [[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0]]
        )
        source_gram = source @ source.T
        target_gram = target @ target.T
        cross_gram = source @ target.T
        alpha = 0.05
        result = full_parent_hilbert_eb_population_mmd_from_grams(
            source_gram, target_gram, cross_gram, alpha, bound=1.0
        )
        from experiments.causal_transportability.hilbert_empirical_bernstein import (
            weighted_rkhs_distance_from_grams,
        )
        empirical = weighted_rkhs_distance_from_grams(
            source_gram,
            target_gram,
            cross_gram,
            np.full(len(source), 1.0 / len(source)),
            np.full(len(target), 1.0 / len(target)),
        )
        self.assertAlmostEqual(result["full_parent_empirical_mmd"], empirical)
        self.assertAlmostEqual(result["alpha_source"], alpha / 2.0)
        self.assertAlmostEqual(result["alpha_target"], alpha / 2.0)
        self.assertAlmostEqual(
            result["population_mmd_upper"],
            empirical + result["source_outer_radius"] + result["target_outer_radius"],
        )
        self.assertEqual(
            result["method"],
            "FULL_PARENT_UNWEIGHTED_MMD_PLUS_HILBERT_EB_EXACT_CENTER_SHIFT",
        )


    def test_population_mmd_rejects_non_iid_budget_inputs(self):
        with self.assertRaises(ValueError):
            finite_population_martingale_population_mmd(
                self.gram,
                self.gram,
                self.gram,
                np.asarray([0, 1]),
                np.asarray([0, 1]),
                1.0,
            )


    def test_partial_without_replacement_orders_match_martingale_and_drift_grams(self):
        population = np.asarray(
            [[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0], [0.6, 0.8]]
        )
        gram = population @ population.T
        parent_mean = population.mean(axis=0)
        # Exercise every ordered 3-of-5 subsample, not only full permutations.
        for order in itertools.permutations(range(len(population)), 3):
            selected = population[np.asarray(order)]
            result = finite_population_martingale_confidence_ball(
                gram, np.asarray(order), 0.05, bound=1.0
            )
            remaining = list(range(len(population)))
            y_rows = []
            drift_rows = []
            for index in order:
                remaining_mean = population[remaining].mean(axis=0)
                y_rows.append(population[index] - remaining_mean)
                drift_rows.append(remaining_mean - parent_mean)
                remaining.remove(index)
            y_rows = np.asarray(y_rows)
            drift_rows = np.asarray(drift_rows)
            self.assertTrue(np.allclose(result["y_gram"], y_rows @ y_rows.T))
            self.assertTrue(
                np.allclose(
                    result["per_draw_drift_norms"],
                    np.linalg.norm(drift_rows, axis=1),
                    atol=1e-12,
                )
            )
            weights = result["weights"]
            weighted_x_minus_parent = weights @ selected - parent_mean
            reconstructed = weights @ y_rows + weights @ drift_rows
            self.assertTrue(np.allclose(weighted_x_minus_parent, reconstructed))
            self.assertAlmostEqual(float(weights.sum()), 1.0)
            self.assertLessEqual(
                result["exact_weighted_drift_diagnostic"],
                result["drift_envelope"] + 1e-12,
            )


    def test_feature_adapter_matches_explicit_full_parent_rbf_gram_path(self):
        source = np.asarray(
            [[0.0, 0.0], [0.2, 0.1], [1.0, -0.5], [-0.4, 0.8], [0.7, 0.3]]
        )
        target = np.asarray(
            [[0.1, 0.0], [0.5, 0.2], [-0.7, 0.4], [0.8, -0.2]]
        )
        source_indices = np.asarray([3, 0, 4])
        target_indices = np.asarray([2, 1, 0])
        from experiments.causal_transportability.hilbert_empirical_bernstein import rbf_gram

        direct = finite_population_martingale_population_mmd(
            rbf_gram(source, bandwidth=0.8),
            rbf_gram(target, bandwidth=0.8),
            rbf_gram(source, target, bandwidth=0.8),
            source_indices,
            target_indices,
            0.05,
            bound=1.0,
        )
        adapted = finite_population_martingale_population_mmd_from_features(
            source,
            target,
            source_indices,
            target_indices,
            0.05,
            bandwidth=0.8,
            bound=1.0,
        )
        self.assertAlmostEqual(
            adapted["population_mmd_upper"], direct["population_mmd_upper"]
        )
        self.assertEqual(adapted["kernel"], "normalized_rbf")
        self.assertEqual(adapted["parent_sizes"], {"source": 5, "target": 4})
        self.assertEqual(
            adapted["gram_storage_bytes"],
            8 * (5 * 5 + 4 * 4 + 5 * 4),
        )
        self.assertAlmostEqual(adapted["kernel_mmd_diameter_upper"], np.sqrt(2.0))
        self.assertLessEqual(
            adapted["population_mmd_upper_capped"], np.sqrt(2.0)
        )
        self.assertLessEqual(
            adapted["finite_parent_mmd_upper_capped"], np.sqrt(2.0)
        )
        self.assertLessEqual(
            adapted["population_mmd_upper_capped"],
            adapted["population_mmd_upper"],
        )

    def test_feature_adapter_fails_closed_on_memory_and_feature_contracts(self):
        source = np.asarray([[0.0], [1.0], [2.0]])
        target = np.asarray([[0.5], [1.5], [2.5]])
        with self.assertRaises(MemoryError):
            finite_population_martingale_population_mmd_from_features(
                source, target, np.asarray([0, 1]), np.asarray([1, 2]),
                0.05, bandwidth=1.0, max_gram_storage_bytes=8,
            )
        with self.assertRaises(ValueError):
            finite_population_martingale_population_mmd_from_features(
                source, np.asarray([[1.0, 2.0]]),
                np.asarray([0, 1]), np.asarray([0]),
                0.05, bandwidth=1.0,
            )
        with self.assertRaisesRegex(ValueError, "selected indices must be distinct"):
            finite_population_martingale_population_mmd_from_features(
                source, target, np.asarray([0, 0]), np.asarray([0, 1]),
                0.05, bandwidth=1.0,
            )
        with self.assertRaisesRegex(ValueError, "alpha_mmd must be finite"):
            finite_population_martingale_population_mmd_from_features(
                source, target, np.asarray([0, 1]), np.asarray([0, 1]),
                float("nan"), bandwidth=1.0,
            )


    def test_eb_radius_telemetry_reports_quantiles_and_cap_run_lengths(self):
        from experiments.causal_transportability.run_finite_parent_mmd_smoke import (
            _eb_radius_components,
        )

        result = {
            "lambdas": [0.5, 0.5, 0.4, 0.5, 0.5, 0.5],
            "raw_lambdas": [0.6, 0.7, 0.4, 0.8, 0.9, 0.3],
            "residual_sq": [1.0, 4.0, 9.0, 16.0, 25.0, 36.0],
        }
        telemetry = _eb_radius_components(result, 1.0, 0.025, 0.5)
        self.assertAlmostEqual(telemetry["cap_hit_fraction"], 5.0 / 6.0)
        self.assertEqual(telemetry["cap_hit_run_count"], 2)
        self.assertEqual(telemetry["max_cap_hit_run"], 3)
        self.assertEqual(telemetry["raw_lambda_max"], 0.9)
        self.assertEqual(telemetry["residual_sq_max"], 36.0)
        self.assertEqual(set(telemetry["raw_lambda_quantiles"]), {"10", "50", "90", "99"})
        self.assertEqual(set(telemetry["residual_sq_quantiles"]), {"10", "50", "90", "99"})


    def test_fixed_draw_gaussian_factor_diagnostic_matches_numpy_default_svd(self):
        from experiments.causal_transportability.run_multivariate_normal_repro_diagnostic import (
            diagnose,
        )

        result = diagnose(seed=20261220, n=64, bandwidth=1.0)
        repeated = diagnose(seed=20261220, n=64, bandwidth=1.0)
        self.assertEqual(result["status"], "NON_FORMAL_FIXED_DRAW_FACTOR_DIAGNOSTIC")
        self.assertEqual(
            result["covariance_diagnostics"],
            repeated["covariance_diagnostics"],
            "fixed seed/input must reproduce RNG-state, Z, SVD-factor, and sample fingerprints",
        )
        self.assertEqual(
            result["pairwise_empirical_mmd"],
            repeated["pairwise_empirical_mmd"],
        )
        for item in result["covariance_diagnostics"].values():
            self.assertTrue(item["numpy_default_matches_manual_svd"])
            self.assertEqual(len(item["standard_normal_sha256"]), 64)
            self.assertEqual(item["rng_bit_generator"], "PCG64")
            self.assertEqual(len(item["rng_initial_state_sha256"]), 64)
            self.assertEqual(len(item["rng_post_draw_state_sha256"]), 64)
            self.assertEqual(len(item["svd_u_sha256"]), 64)
            self.assertEqual(len(item["svd_singular_values_sha256"]), 64)
            self.assertEqual(len(item["svd_vh_sha256"]), 64)
            self.assertEqual(len(item["svd_factor_sha256"]), 64)
            self.assertEqual(len(item["cholesky_factor_sha256"]), 64)
            svd_u = np.asarray(item["svd_u"], dtype=np.float64)
            svd_factor = np.asarray(item["svd_factor"], dtype=np.float64)
            cholesky_factor = np.asarray(item["cholesky_factor"], dtype=np.float64)
            self.assertEqual(svd_u.shape, (4, 4))
            self.assertEqual(svd_factor.shape, (4, 4))
            self.assertEqual(cholesky_factor.shape, (4, 4))
            np.testing.assert_allclose(svd_u.T @ svd_u, np.eye(4), atol=1e-12)
        source = result["covariance_diagnostics"]["source"]
        self.assertNotEqual(source["svd_factor_sha256"], source["cholesky_factor_sha256"])
        self.assertIn("source_vs_moderate_svd_empirical_mmd", result["pairwise_empirical_mmd"])


    def test_array_sha256_is_shape_and_value_sensitive(self):
        from experiments.causal_transportability.run_finite_parent_mmd_smoke import (
            _array_sha256,
        )

        first = np.asarray([[1.0, 2.0], [3.0, 4.0]], dtype=np.float64)
        same = np.asarray(first, dtype=np.float32)
        changed = first.copy()
        changed[0, 0] += 1e-8
        reshaped = first.reshape(4, 1)
        self.assertEqual(_array_sha256(first), _array_sha256(same))
        self.assertNotEqual(_array_sha256(first), _array_sha256(changed))
        self.assertNotEqual(_array_sha256(first), _array_sha256(reshaped))


    def test_numerical_environment_records_versions_rng_and_covariance_factors(self):
        from experiments.causal_transportability.run_finite_parent_mmd_smoke import (
            _numerical_environment,
        )

        metadata = _numerical_environment()
        self.assertTrue(metadata["python_version"])
        self.assertTrue(metadata["numpy_version"])
        self.assertTrue(metadata["scipy_version"])
        self.assertEqual(metadata["rng_bit_generator"], "PCG64")
        self.assertIn("svd", metadata["multivariate_normal_method"])
        self.assertTrue(metadata["numpy_build_config"])
        self.assertTrue(metadata["numpy_runtime_config"])
        self.assertIsInstance(metadata["threadpool_runtime"], list)
        self.assertEqual(
            set(metadata["covariance_provenance"]),
            {"source", "moderate", "severe"},
        )
        for provenance in metadata["covariance_provenance"].values():
            self.assertEqual(len(provenance["matrix_sha256"]), 64)
            self.assertEqual(len(provenance["cholesky_sha256"]), 64)
            self.assertTrue(provenance["eigenvalues"])


if __name__ == "__main__":
    unittest.main()
