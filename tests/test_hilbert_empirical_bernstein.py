import itertools
import unittest
from unittest.mock import patch

import numpy as np

from experiments.causal_transportability.hilbert_empirical_bernstein import (
    hilbert_empirical_bernstein_from_gram,
    hilbert_empirical_bernstein_mmd,
    weighted_rkhs_distance_from_grams,
    rbf_gram,
)
from experiments.causal_transportability import hilbert_eb_streaming_prototype as streaming_module
from experiments.causal_transportability.hilbert_eb_streaming_prototype import hilbert_empirical_bernstein_mmd_streaming
from experiments.causal_transportability.run_mmd_exp010 import (
    ALPHA_MMD,
    ALPHA_SOURCE,
    BETA,
    certification_gate,
    source_ate_interval,
    target_interval,
    tau,
)
from experiments.causal_transportability.run_hilbert_eb_pilot import (
    _draw_subsample_indices,
    _radius_diagnostics,
    PRESPECIFIED_SCENARIO_ORDER,
    PRESPECIFIED_BANDWIDTHS,
)


def gram_from_features(x, y=None):
    y = x if y is None else y
    return np.asarray(x) @ np.asarray(y).T


class TestHilbertEmpiricalBernstein(unittest.TestCase):
    def test_ct_exp018_cell_and_seed_schedule_is_explicitly_frozen(self):
        self.assertEqual(
            PRESPECIFIED_SCENARIO_ORDER,
            ("moderate", "severe", "severe_small_source"),
        )
        self.assertEqual(PRESPECIFIED_BANDWIDTHS, (1.0, 2.0))

    def test_gram_residuals_match_explicit_finite_dimensional_features(self):
        x = np.array([[1., 0.], [0., 1.], [0.6, 0.8], [-0.5, 0.5]])
        result = hilbert_empirical_bernstein_from_gram(gram_from_features(x), 0.025)
        weights = result["weights"]
        explicit_residuals = []
        running = np.zeros(2)
        for i, vector in enumerate(x):
            if i:
                running = np.average(x[:i], axis=0, weights=result["lambdas"][:i])
            explicit_residuals.append(float(np.sum((vector - running) ** 2)))
        self.assertTrue(np.allclose(result["residual_sq"], explicit_residuals, atol=1e-12))
        self.assertAlmostEqual(weights.sum(), 1.0, places=12)
        explicit_mean = weights @ x
        self.assertAlmostEqual(result["weighted_mean_norm_sq"], float(explicit_mean @ explicit_mean), places=12)

    def test_predictable_weights_are_bounded_and_reproducible(self):
        x = np.random.default_rng(7).normal(size=(30, 5))
        x /= np.linalg.norm(x, axis=1, keepdims=True)
        gram = gram_from_features(x)
        a = hilbert_empirical_bernstein_from_gram(gram, 0.01)
        b = hilbert_empirical_bernstein_from_gram(gram, 0.01)
        self.assertTrue(np.array_equal(a["lambdas"], b["lambdas"]))
        self.assertTrue(np.all(a["lambdas"] > 0))
        self.assertTrue(np.all(a["lambdas"] <= 0.8))
        self.assertGreater(a["radius"], 0)

    def test_c2_variance_floor_controls_initial_predictable_lambda(self):
        x = np.asarray([[1.0, 0.0], [0.0, 1.0], [0.6, 0.8], [-0.5, 0.5]])
        gram = gram_from_features(x)
        low = hilbert_empirical_bernstein_from_gram(gram, 0.025, c2=0.125)
        base = hilbert_empirical_bernstein_from_gram(gram, 0.025, c2=0.25)
        high = hilbert_empirical_bernstein_from_gram(gram, 0.025, c2=0.5)
        self.assertAlmostEqual(low["raw_lambdas"][0] / base["raw_lambdas"][0], np.sqrt(2.0))
        self.assertAlmostEqual(base["raw_lambdas"][0] / high["raw_lambdas"][0], np.sqrt(2.0))
        self.assertTrue(np.all(np.isfinite([low["radius"], base["radius"], high["radius"]])))
        self.assertTrue(low["raw_lambdas"][0] > base["raw_lambdas"][0] > high["raw_lambdas"][0])

    def test_zero_variance_and_single_observation_are_finite(self):
        gram = np.ones((1, 1))
        result = hilbert_empirical_bernstein_from_gram(gram, 0.025)
        self.assertTrue(np.isfinite(result["radius"]))
        self.assertTrue(np.all(np.isfinite(result["weights"])))
        identical = hilbert_empirical_bernstein_from_gram(np.ones((8, 8)), 0.025)
        self.assertTrue(np.isfinite(identical["radius"]))

    def test_weighted_rkhs_distance_matches_explicit_features(self):
        x = np.array([[1., 0.], [0., 1.], [0.5, 0.5]])
        y = np.array([[0.2, 0.8], [-1., 0.]])
        wx = np.array([0.2, 0.3, 0.5])
        wy = np.array([0.7, 0.3])
        d = weighted_rkhs_distance_from_grams(
            gram_from_features(x), gram_from_features(y),
            gram_from_features(x, y), wx, wy
        )
        expected = np.linalg.norm(wx @ x - wy @ y)
        self.assertAlmostEqual(d, expected, places=12)

    def test_source_and_mmd_probability_budgets_compose_for_target_interval(self):
        # The source ATE event and the two-domain MMD event are combined by
        # a union bound; no independence assumption is used.
        self.assertAlmostEqual(ALPHA_SOURCE, 0.025)
        self.assertAlmostEqual(ALPHA_MMD, 0.025)
        self.assertAlmostEqual(ALPHA_SOURCE + ALPHA_MMD, 0.05)

        rng = np.random.default_rng(20261220)
        x = rng.normal(size=(12, 3))
        y = rng.normal(loc=0.2, size=(10, 3))
        x /= np.linalg.norm(x, axis=1, keepdims=True)
        y /= np.linalg.norm(y, axis=1, keepdims=True)
        candidate = hilbert_empirical_bernstein_mmd(
            gram_from_features(x), gram_from_features(y),
            gram_from_features(x, y), ALPHA_MMD
        )
        self.assertAlmostEqual(candidate["alpha_source"], ALPHA_MMD / 2.0)
        self.assertAlmostEqual(candidate["alpha_target"], ALPHA_MMD / 2.0)
        self.assertAlmostEqual(
            ALPHA_SOURCE + candidate["alpha_source"] + candidate["alpha_target"],
            0.05,
        )

        treatment = np.array([1, 0, 1, 0, 1, 0])
        observed = np.array([1.2, 0.1, 0.9, -0.2, 1.1, 0.3])
        estimate, source_low, source_high, radius = source_ate_interval(
            observed, treatment
        )
        n1, n0 = int(treatment.sum()), int((treatment == 0).sum())
        proxy = (1.0 + BETA * BETA / 4.0) / n1 + 1.0 / n0
        expected_radius = np.sqrt(2.0 * proxy * np.log(2.0 / ALPHA_SOURCE))
        self.assertAlmostEqual(radius, expected_radius, places=14)
        self.assertAlmostEqual(source_low, estimate - radius, places=14)
        self.assertAlmostEqual(source_high, estimate + radius, places=14)

        target_low, target_high = target_interval(
            source_low, source_high, candidate["mmd_upper"], BETA, drift_bound=0.0
        )
        expansion = BETA * candidate["mmd_upper"]
        self.assertAlmostEqual(target_low, source_low - expansion, places=12)
        self.assertAlmostEqual(target_high, source_high + expansion, places=12)

    def test_two_domain_alpha_allocation_and_upper_bound(self):
        rng = np.random.default_rng(9)
        x = rng.normal(size=(12, 3))
        y = rng.normal(loc=0.2, size=(10, 3))
        x /= np.linalg.norm(x, axis=1, keepdims=True)
        y /= np.linalg.norm(y, axis=1, keepdims=True)
        result = hilbert_empirical_bernstein_mmd(
            gram_from_features(x), gram_from_features(y), gram_from_features(x, y), 0.025
        )
        self.assertAlmostEqual(result["alpha_source"] + result["alpha_target"], 0.025)
        self.assertAlmostEqual(
            result["mmd_upper"],
            result["weighted_empirical_mmd"] + result["source_radius"] + result["target_radius"]
        )
        self.assertGreaterEqual(result["mmd_upper"], result["weighted_empirical_mmd"])

    def test_rbf_gram_diagonal_is_one_and_same_sample_distance_is_zero(self):
        x = np.random.default_rng(13).normal(size=(14, 4))
        k = rbf_gram(x, bandwidth=1.3)
        self.assertTrue(np.array_equal(np.diag(k), np.ones(len(x))))
        result = hilbert_empirical_bernstein_mmd(k, k, k, 0.025)
        self.assertAlmostEqual(result["weighted_empirical_mmd"], 0.0, places=10)
        self.assertGreater(result["mmd_upper"], 0.0)

    def test_declared_norm_bound_is_enforced(self):
        with self.assertRaises(ValueError):
            hilbert_empirical_bernstein_from_gram(np.array([[4.0]]), 0.05, bound=1.0)


    def test_near_duplicate_and_high_correlation_gram_stability_diagnostics(self):
        rng = np.random.default_rng(20261220)
        base = rng.normal(size=(96, 4))
        cases = (
            (base * 1e-7, 1e6),
            (base + 1e-10 * rng.normal(size=base.shape), 1e3),
            (base, 1e-3),
        )
        diagnostics = []
        for features, bandwidth in cases:
            gram = rbf_gram(features, bandwidth=bandwidth)
            result = hilbert_empirical_bernstein_mmd(gram, gram, gram, 0.025)
            self.assertTrue(np.isfinite(result["mmd_upper"]))
            self.assertTrue(np.isfinite(result["source"]["min_raw_residual_sq"]))
            self.assertTrue(np.isfinite(result["target"]["min_raw_residual_sq"]))
            self.assertGreaterEqual(result["source"]["min_raw_residual_sq"], -1e-9)
            self.assertGreaterEqual(result["target"]["min_raw_residual_sq"], -1e-9)
            self.assertGreaterEqual(result["source"]["min_raw_mean_norm_sq"], -1e-9)
            self.assertGreaterEqual(result["target"]["min_raw_mean_norm_sq"], -1e-9)
            self.assertLessEqual(result["source"]["mean_norm_clip_count"] / result["source"]["n"], 0.25)
            self.assertEqual(result["source"]["mean_norm_clip_count"], 0)
            self.assertEqual(result["target"]["mean_norm_clip_count"], 0)
            self.assertLessEqual(result["source"]["residual_clip_count"] / result["source"]["n"], 0.25)
            self.assertLessEqual(result["target"]["residual_clip_count"] / result["target"]["n"], 0.25)
            self.assertGreaterEqual(result["weighted_center_squared_raw"], -1e-8)
            self.assertFalse(result["weighted_center_clipped"])
            self.assertAlmostEqual(result["weighted_empirical_mmd"], 0.0, places=10)
            self.assertLessEqual(result["source_residual_clip_count"], result["source"]["n"])
            self.assertLessEqual(result["target_residual_clip_count"], result["target"]["n"])
            diagnostics.append({
                "bandwidth": bandwidth,
                "source_residual_clip_count": result["source_residual_clip_count"],
                "source_min_raw_residual_sq": result["source"]["min_raw_residual_sq"],
                "source_mean_norm_clip_count": result["source"]["mean_norm_clip_count"],
                "weighted_center_squared_raw": result["weighted_center_squared_raw"],
                "weighted_center_clipped": result["weighted_center_clipped"],
            })
        print("RBF_GRAM_STRESS_DIAGNOSTICS=" + repr(diagnostics))



    def test_streaming_blockwise_path_matches_full_gram_reference(self):
        rng = np.random.default_rng(20261223)
        source = rng.normal(size=(48, 8))
        target = rng.normal(loc=0.25, size=(37, 8))
        for bandwidth in (1.5, 1e6):
            ks = rbf_gram(source, bandwidth=bandwidth)
            kt = rbf_gram(target, bandwidth=bandwidth)
            kst = rbf_gram(source, target, bandwidth=bandwidth)
            reference = hilbert_empirical_bernstein_mmd(ks, kt, kst, 0.025)
            for block_size in (1, 7, 16):
                streamed = hilbert_empirical_bernstein_mmd_streaming(
                    source, target, 0.025, bandwidth=bandwidth, block_size=block_size
                )
                for domain in ("source", "target"):
                    self.assertTrue(np.allclose(
                        streamed[domain]["lambdas"], reference[domain]["lambdas"],
                        rtol=1e-10, atol=1e-10,
                    ))
                    self.assertTrue(np.allclose(
                        streamed[domain]["residual_sq"], reference[domain]["residual_sq"],
                        rtol=1e-9, atol=1e-9,
                    ))
                    self.assertTrue(np.allclose(
                        streamed[domain]["weights"], reference[domain]["weights"],
                        rtol=1e-10, atol=1e-10,
                    ))
                    self.assertAlmostEqual(
                        streamed[domain]["radius"], reference[domain]["radius"], places=9
                    )
                    self.assertAlmostEqual(
                        streamed[domain]["weighted_mean_norm_sq"],
                        reference[domain]["weighted_mean_norm_sq"], places=9
                    )
                self.assertAlmostEqual(
                    streamed["weighted_empirical_mmd"],
                    reference["weighted_empirical_mmd"], places=8
                )
                self.assertAlmostEqual(
                    streamed["mmd_upper"], reference["mmd_upper"], places=8
                )
                self.assertFalse(streamed["weighted_center_clipped"])




    def test_rbf_kernel_is_translation_invariant_under_large_common_offsets(self):
        x = np.array([
            [0.0, 0.0],
            [0.25, 0.0],
            [0.5, 0.0],
            [1.0, 0.0],
        ])
        y = np.array([
            [0.125, 0.0],
            [0.75, 0.0],
            [1.25, 0.0],
        ])
        offset = np.array([1e8, -1e8])
        bandwidth = 0.2
        expected_xx = rbf_gram(x, bandwidth=bandwidth)
        shifted_xx = rbf_gram(x + offset, bandwidth=bandwidth)
        expected_yy = rbf_gram(y, bandwidth=bandwidth)
        shifted_yy = rbf_gram(y + offset, bandwidth=bandwidth)
        expected_xy = rbf_gram(x, y, bandwidth=bandwidth)
        shifted_xy = rbf_gram(x + offset, y + offset, bandwidth=bandwidth)
        self.assertTrue(np.allclose(shifted_xx, expected_xx, rtol=1e-12, atol=1e-12))
        self.assertTrue(np.allclose(shifted_yy, expected_yy, rtol=1e-12, atol=1e-12))
        self.assertTrue(np.allclose(shifted_xy, expected_xy, rtol=1e-12, atol=1e-12))



    def test_rbf_extreme_bandwidth_intermediates_remain_finite(self):
        x = np.array([
            [0.0, 0.0],
            [0.0, 0.0],
            [1.0, 0.0],
        ])
        tiny = rbf_gram(x, bandwidth=1e-200)
        self.assertTrue(np.all(np.isfinite(tiny)))
        self.assertEqual(tiny[0, 1], 1.0)
        self.assertEqual(tiny[0, 2], 0.0)
        self.assertTrue(np.array_equal(np.diag(tiny), np.ones(3)))

        broad = rbf_gram(x, bandwidth=1e200)
        self.assertTrue(np.all(np.isfinite(broad)))
        self.assertTrue(np.allclose(broad, np.ones((3, 3)), rtol=0.0, atol=1e-15))

    def test_rbf_handles_finite_coordinates_near_float_overflow(self):
        # Squared norms overflow although all input coordinates are finite.
        base = 1e200
        close = np.nextafter(base, np.inf)
        x = np.array([[base, 0.0], [close, 0.0], [-base, 0.0]])
        broad = rbf_gram(x, bandwidth=1e200)
        self.assertTrue(np.all(np.isfinite(broad)))
        expected_adjacent = np.exp(
            -0.5 * ((close - base) / 1e200) ** 2
        )
        self.assertAlmostEqual(broad[0, 1], expected_adjacent, places=14)
        self.assertAlmostEqual(broad[0, 2], np.exp(-2.0), places=14)

        # The subtraction itself overflows, but scaling operands first gives
        # the finite standardized distance |(+1)-(-1)| = 2.
        opposite = np.array([[1e308], [-1e308]])
        opposite_gram = rbf_gram(opposite, bandwidth=1e308)
        self.assertTrue(np.all(np.isfinite(opposite_gram)))
        self.assertAlmostEqual(opposite_gram[0, 1], np.exp(-2.0), places=14)

        # Huge standardized distances safely underflow to a zero kernel value.
        tiny_bandwidth = rbf_gram(
            np.array([[1e200], [0.0]]), bandwidth=1e-200
        )
        self.assertTrue(np.all(np.isfinite(tiny_bandwidth)))
        self.assertEqual(tiny_bandwidth[0, 1], 0.0)
        self.assertTrue(np.array_equal(np.diag(tiny_bandwidth), np.ones(2)))

    def test_high_dimensional_large_offset_and_duplicate_points(self):
        rng = np.random.default_rng(20261229)
        source = rng.integers(-8, 9, size=(40, 64)).astype(float) / 4.0
        target = rng.integers(-8, 9, size=(36, 64)).astype(float) / 4.0
        source[1] = source[0]
        target[2] = target[0]
        offset = np.full(64, 1e12)
        bandwidth = 1.25
        source_reference = rbf_gram(source, bandwidth=bandwidth)
        target_reference = rbf_gram(target, bandwidth=bandwidth)
        cross_reference = rbf_gram(source, target, bandwidth=bandwidth)
        source_shifted = rbf_gram(source + offset, bandwidth=bandwidth)
        target_shifted = rbf_gram(target + offset, bandwidth=bandwidth)
        cross_shifted = rbf_gram(source + offset, target + offset, bandwidth=bandwidth)
        self.assertTrue(np.allclose(source_shifted, source_reference, rtol=1e-11, atol=1e-11))
        self.assertTrue(np.allclose(target_shifted, target_reference, rtol=1e-11, atol=1e-11))
        self.assertTrue(np.allclose(cross_shifted, cross_reference, rtol=1e-11, atol=1e-11))
        self.assertTrue(np.array_equal(np.diag(source_shifted), np.ones(len(source))))
        self.assertTrue(np.array_equal(np.diag(target_shifted), np.ones(len(target))))

    def test_ct_exp018_subsample_indices_are_fixed_pcg64_and_value_independent(self):
        source_a, target_a = _draw_subsample_indices(100, 80, 10, 20261220)
        source_b, target_b = _draw_subsample_indices(100, 80, 10, 20261220)
        self.assertTrue(np.array_equal(source_a, source_b))
        self.assertTrue(np.array_equal(target_a, target_b))
        self.assertEqual(source_a.tolist(), [4, 81, 43, 25, 29, 54, 61, 71, 59, 50])
        self.assertEqual(target_a.tolist(), [64, 9, 10, 33, 47, 68, 41, 26, 15, 69])
        self.assertEqual(len(set(source_a.tolist())), 10)
        self.assertEqual(len(set(target_a.tolist())), 10)
        # The selection helper accepts only sample counts and a seed; feature
        # values cannot influence either membership or within-sample order.

    def test_predictable_streaming_order_is_deterministic_but_not_permutation_invariant(self):
        # The EB recursion is predictable in the supplied observation order.
        # Reordering observations changes the prefix residuals and can change
        # the resulting bound; callers must not sort by feature values.
        source = np.array([[0.0], [0.1], [3.0], [4.0], [7.0]])
        target = np.array([[0.2], [1.5], [3.5], [5.0]])
        kwargs = dict(alpha_mmd=0.025, bandwidth=0.8, block_size=2)
        first = hilbert_empirical_bernstein_mmd_streaming(
            source, target, **kwargs
        )
        repeated = hilbert_empirical_bernstein_mmd_streaming(
            source, target, **kwargs
        )
        permuted = hilbert_empirical_bernstein_mmd_streaming(
            source[[0, 2, 1, 3, 4]], target, **kwargs
        )
        self.assertTrue(np.array_equal(first["source"]["lambdas"],
                                       repeated["source"]["lambdas"]))
        self.assertTrue(np.array_equal(first["source"]["residual_sq"],
                                       repeated["source"]["residual_sq"]))
        self.assertFalse(np.allclose(first["source"]["residual_sq"],
                                     permuted["source"]["residual_sq"],
                                     rtol=1e-10, atol=1e-12))

    def test_streaming_matches_full_gram_with_large_common_offset(self):
        rng = np.random.default_rng(20261228)
        source = rng.normal(size=(40, 6))
        target = rng.normal(loc=0.2, size=(35, 6))
        offset = np.array([1e8, -1e8, 1e8, -1e8, 1e8, -1e8])
        source_shifted = source + offset
        target_shifted = target + offset
        bandwidth = 0.75
        reference = hilbert_empirical_bernstein_mmd(
            rbf_gram(source_shifted, bandwidth=bandwidth),
            rbf_gram(target_shifted, bandwidth=bandwidth),
            rbf_gram(source_shifted, target_shifted, bandwidth=bandwidth),
            0.025,
        )
        streamed = hilbert_empirical_bernstein_mmd_streaming(
            source_shifted, target_shifted, 0.025,
            bandwidth=bandwidth, block_size=7,
        )
        self.assertAlmostEqual(
            streamed["weighted_empirical_mmd"], reference["weighted_empirical_mmd"], places=10
        )
        self.assertAlmostEqual(streamed["mmd_upper"], reference["mmd_upper"], places=10)

    def test_streaming_matches_full_gram_across_seeds_and_conditioning(self):
        for seed in (20261225, 20261226, 20261227):
            rng = np.random.default_rng(seed)
            base = rng.normal(size=(64, 16))
            cases = (
                (rng.normal(size=(64, 4)), rng.normal(loc=0.5, size=(48, 4)), 0.5),
                (base[:, :4] * 1e-7, base[:48, :4] * 1e-7 + 1e-10 * rng.normal(size=(48, 4)), 1e6),
                (base, rng.normal(size=(48, 16)), 1e-4),
            )
            for source, target, bandwidth in cases:
                ks = rbf_gram(source, bandwidth=bandwidth)
                kt = rbf_gram(target, bandwidth=bandwidth)
                kst = rbf_gram(source, target, bandwidth=bandwidth)
                reference = hilbert_empirical_bernstein_mmd(ks, kt, kst, 0.025)
                for block_size in (1, 7, 16):
                    streamed = hilbert_empirical_bernstein_mmd_streaming(
                        source, target, 0.025,
                        bandwidth=bandwidth, block_size=block_size,
                    )
                    for domain in ("source", "target"):
                        self.assertTrue(np.allclose(
                            streamed[domain]["lambdas"], reference[domain]["lambdas"],
                            rtol=1e-9, atol=1e-9,
                        ))
                        self.assertTrue(np.allclose(
                            streamed[domain]["residual_sq"], reference[domain]["residual_sq"],
                            rtol=1e-8, atol=1e-8,
                        ))
                        self.assertTrue(np.allclose(
                            streamed[domain]["weights"], reference[domain]["weights"],
                            rtol=1e-9, atol=1e-9,
                        ))
                        self.assertAlmostEqual(
                            streamed[domain]["radius"], reference[domain]["radius"], places=8
                        )
                    self.assertAlmostEqual(
                        streamed["weighted_empirical_mmd"],
                        reference["weighted_empirical_mmd"], places=7
                    )
                    self.assertAlmostEqual(
                        streamed["mmd_upper"], reference["mmd_upper"], places=7
                    )

    def test_streaming_path_never_materializes_full_gram_blocks(self):
        rng = np.random.default_rng(20261224)
        source = rng.normal(size=(128, 8))
        target = rng.normal(size=(96, 8))
        original = streaming_module.rbf_gram
        observed_shapes = []

        def observe_kernel_block(*args, **kwargs):
            block = original(*args, **kwargs)
            observed_shapes.append(block.shape)
            return block

        with patch.object(streaming_module, "rbf_gram", side_effect=observe_kernel_block):
            result = hilbert_empirical_bernstein_mmd_streaming(
                source, target, 0.025, bandwidth=1.5, block_size=16
            )
        self.assertTrue(np.isfinite(result["mmd_upper"]))
        self.assertNotIn((128, 128), observed_shapes)
        self.assertNotIn((96, 96), observed_shapes)
        self.assertNotIn((128, 96), observed_shapes)
        self.assertIn((128, 16), observed_shapes)
        self.assertLessEqual(max(rows * cols for rows, cols in observed_shapes), 128 * 16)
        full_three_block_bytes = (128 * 128 + 96 * 96 + 128 * 96) * 8
        max_stream_kernel_block_bytes = 128 * 16 * 8
        self.assertLess(max_stream_kernel_block_bytes, full_three_block_bytes / 10.0)

    def test_large_n_gram_recurrence_matches_direct_prefix_references(self):
        rng = np.random.default_rng(20261222)
        diagnostics = []
        for n in (512, 1024, 2048):
            features = rng.normal(size=(n, 4))
            for bandwidth in (1e6, 1e-3):
                gram = rbf_gram(features, bandwidth=bandwidth)
                result = hilbert_empirical_bernstein_from_gram(gram, 0.0125)
                direct_final_norm = float(result["weights"] @ gram @ result["weights"])
                mean_norm_error = abs(result["weighted_mean_norm_sq"] - direct_final_norm)
                self.assertLessEqual(mean_norm_error, 1e-10)
                self.assertGreaterEqual(result["min_raw_residual_sq"], -1e-9)
                self.assertGreaterEqual(result["min_raw_mean_norm_sq"], -1e-9)
                self.assertEqual(result["mean_norm_clip_count"], 0)
                self.assertTrue(np.isfinite(result["radius"]))

                max_residual_error = 0.0
                checkpoints = sorted(set((1, 2, 8, 32, 128, n // 2, n)))
                for t in checkpoints:
                    if t == 1:
                        direct_residual = float(gram[0, 0])
                    else:
                        prior = result["lambdas"][:t - 1]
                        prior_weights = prior / prior.sum()
                        prior_norm = float(prior_weights @ gram[:t - 1, :t - 1] @ prior_weights)
                        current_inner = float(prior_weights @ gram[:t - 1, t - 1])
                        direct_residual = float(
                            gram[t - 1, t - 1] - 2.0 * current_inner + prior_norm
                        )
                    error = abs(direct_residual - result["residual_sq"][t - 1])
                    max_residual_error = max(max_residual_error, error)
                    self.assertLessEqual(error, 1e-9)

                diagnostics.append({
                    "n": n,
                    "bandwidth": bandwidth,
                    "gram_mib": gram.nbytes / (1024.0 ** 2),
                    "three_block_gram_mib": 3.0 * gram.nbytes / (1024.0 ** 2),
                    "max_checkpoint_residual_error": max_residual_error,
                    "final_mean_norm_error": mean_norm_error,
                    "residual_clip_count": result["residual_clip_count"],
                    "mean_norm_clip_count": result["mean_norm_clip_count"],
                })
        print("LARGE_N_GRAM_DIAGNOSTICS=" + repr(diagnostics))

    def test_zero_covariate_mmd_does_not_certify_effect_invariance(self):
        x = np.random.default_rng(23).normal(size=(20, 3))
        k = rbf_gram(x, bandwidth=1.0)
        result = hilbert_empirical_bernstein_mmd(k, k, k, 0.025)
        self.assertAlmostEqual(result["weighted_empirical_mmd"], 0.0, places=10)
        # Construct a target conditional effect shifted by a nonzero constant.
        source_ate = 0.20
        target_ate = source_ate + 0.15
        self.assertAlmostEqual(target_ate - source_ate, 0.15)
        gate = certification_gate(
            source_identified=True, rkhs_norm_certified=True,
            conditional_effect_invariant=False, drift_bound=None,
        )
        self.assertFalse(gate["certified"])
        self.assertIn("TARGET_EFFECT_DRIFT_UNBOUNDED", gate["reasons"])
        low, high = target_interval(source_ate - 0.02, source_ate + 0.02,
                                    result["mmd_upper"], 0.20)
        self.assertEqual((low, high), (float("-inf"), float("inf")))
        # An explicit drift bound yields a sensitivity interval, not a proof of invariance.
        low_b, high_b = target_interval(source_ate - 0.02, source_ate + 0.02,
                                        result["mmd_upper"], 0.20, drift_bound=0.15)
        self.assertLessEqual(low_b, target_ate)
        self.assertGreaterEqual(high_b, target_ate)

    def test_dgp_effect_is_same_rbf_rkhs_section_with_exact_norm_bound(self):
        # tau(x) = BETA * k(x, 0) for the exact kernel/bandwidth used by MMD.
        # In the normalized Gaussian-RBF RKHS, ||k(.,0)||^2 = k(0,0) = 1.
        x = np.array([
            [0.0, 0.0, 0.0, 0.0],
            [0.2, -0.5, 0.7, 1.1],
            [-1.3, 0.4, 0.0, 0.8],
        ])
        zero = np.zeros((1, x.shape[1]))
        for ell in (1.0, 2.0):
            expected = BETA * rbf_gram(x, zero, bandwidth=ell).reshape(-1)
            actual = tau(x, ell)
            self.assertTrue(np.allclose(actual, expected, rtol=1e-13, atol=1e-14))
            self.assertAlmostEqual(
                float(BETA * BETA * rbf_gram(zero, bandwidth=ell)[0, 0]),
                BETA * BETA,
                places=14,
            )
        # The same tau implementation is called for both source and target;
        # only the covariate distribution changes across the environments.

    def test_source_ate_interval_rejects_malformed_inputs_without_coercion(self):
        y = np.array([0.2, 0.8, -0.1, 0.4])
        valid = np.array([0, 1, 0, 1])
        for bad_treatment in (
            np.array([0.2, 1.8, 0.0, 1.0]),
            np.array([0, 1, 2, 0]),
            np.array([0, 1, 0]),
            np.array([[0, 1, 0, 1]]),
        ):
            with self.subTest(treatment=bad_treatment):
                with self.assertRaises(ValueError):
                    source_ate_interval(y, bad_treatment)
        with self.assertRaises(ValueError):
            source_ate_interval(np.array([0.1, np.nan, 0.2, 0.3]), valid)
        with self.assertRaises(ValueError):
            source_ate_interval(y, valid, alpha=float("nan"))
        with self.assertRaises(ValueError):
            source_ate_interval(y, valid, alpha=1.0)

    def test_target_interval_and_certification_gate_reject_nonfinite_bounds(self):
        for bad_upper in (-0.1, float("nan"), float("inf")):
            with self.subTest(d_upper=bad_upper):
                with self.assertRaises(ValueError):
                    target_interval(-0.2, 0.2, bad_upper, drift_bound=0.0)
        for bad_norm in (-0.1, float("nan"), float("inf")):
            with self.subTest(norm=bad_norm):
                with self.assertRaises(ValueError):
                    target_interval(-0.2, 0.2, 0.1, bad_norm, drift_bound=0.0)
        for bad_drift in (-0.1, float("nan"), float("inf")):
            with self.subTest(drift=bad_drift):
                with self.assertRaises(ValueError):
                    target_interval(-0.2, 0.2, 0.1, drift_bound=bad_drift)
                gate = certification_gate(
                    source_identified=True, rkhs_norm_certified=True,
                    conditional_effect_invariant=False, drift_bound=bad_drift,
                )
                self.assertFalse(gate["certified"])
                self.assertIn("INVALID_DRIFT_BOUND", gate["reasons"])
        with self.assertRaises(ValueError):
            target_interval(0.2, -0.2, 0.1, drift_bound=0.0)
        with self.assertRaises(ValueError):
            certification_gate(
                source_identified="yes", rkhs_norm_certified=True,
                conditional_effect_invariant=True, drift_bound=None,
            )

    def test_fixed_parent_without_replacement_has_nonconstant_conditional_mean(self):
        # A finite-population permutation is not an iid/constant-conditional-
        # mean sequence after conditioning on the realized parent population.
        population = np.array([
            [1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]
        ])
        n, bound = len(population), 1.0
        parent_mean = population.mean(axis=0)
        conditional_means = []
        for order in itertools.permutations(range(n)):
            prefix = []
            for draws_before_next in range(n - 1):
                prefix.append(population[order[draws_before_next]])
                remaining = np.delete(population, order[:draws_before_next + 1], axis=0)
                conditional_mean = remaining.mean(axis=0)
                conditional_means.append(conditional_mean)
                drift = np.linalg.norm(conditional_mean - parent_mean)
                self.assertLessEqual(
                    drift, 2.0 * bound * (draws_before_next + 1) / n + 1e-12
                )
        self.assertTrue(any(
            np.linalg.norm(value - parent_mean) > 1e-12
            for value in conditional_means
        ))

    def test_hilbert_eb_rejects_nonfinite_theorem_parameters(self):
        gram = rbf_gram(np.array([[0.0], [1.0], [2.0]]), bandwidth=1.0)
        bad_values = (float("nan"), float("inf"), float("-inf"))
        for parameter in ("bound", "smoothness", "c1", "c2"):
            for bad in bad_values:
                kwargs = {parameter: bad}
                with self.subTest(parameter=parameter, value=bad):
                    with self.assertRaises(ValueError):
                        hilbert_empirical_bernstein_from_gram(
                            gram, 0.05, **kwargs
                        )

    def test_hilbert_radius_respects_the_unavoidable_log_over_n_floor(self):
        points = np.array([[0.0], [0.5], [1.0], [1.5], [2.0], [2.5]])
        alpha, bound, smoothness, c1 = 0.025, 1.0, 1.0, 0.5
        result = hilbert_empirical_bernstein_from_gram(
            rbf_gram(points, bandwidth=1.0), alpha,
            bound=bound, smoothness=smoothness, c1=c1,
        )
        floor = (
            smoothness * 4.0 * bound * np.log(2.0 / alpha)
            / (len(points) * c1)
        )
        self.assertGreaterEqual(result["radius"] + 1e-12, floor)

    def test_radius_diagnostics_decompose_radius_and_report_cap_hits(self):
        points = np.array([[0.0], [0.2], [0.7], [1.1], [1.8], [2.4]])
        result = hilbert_empirical_bernstein_from_gram(
            rbf_gram(points, bandwidth=1.0), 0.0125, c1=0.5
        )
        diagnostics = _radius_diagnostics(result, c1=0.5)
        self.assertAlmostEqual(
            diagnostics["radius_component_sum"], result["radius"], places=12
        )
        self.assertGreaterEqual(diagnostics["lambda_cap_hit_fraction"], 0.0)
        self.assertLessEqual(diagnostics["lambda_cap_hit_fraction"], 1.0)
        self.assertGreater(diagnostics["radius_log_component"], 0.0)
        self.assertGreaterEqual(diagnostics["radius_residual_component"], 0.0)
        self.assertLessEqual(diagnostics["lambda_min"], diagnostics["lambda_mean"])
        self.assertLessEqual(diagnostics["lambda_mean"], diagnostics["lambda_max"])

        self.assertIn("raw_lambdas", result)
        self.assertEqual(result["raw_lambdas"].shape, result["lambdas"].shape)
        self.assertTrue(np.all(result["raw_lambdas"] >= result["lambdas"]))
        self.assertAlmostEqual(
            diagnostics["raw_lambda_to_cap_mean"],
            float(np.mean(result["raw_lambdas"] / 0.5)),
            places=12,
        )
        self.assertAlmostEqual(
            diagnostics["raw_lambda_overshoot_fraction"],
            float(np.mean(result["raw_lambdas"] > 0.5)),
            places=12,
        )

    def test_hilbert_eb_output_is_a_finite_probability_weighted_mean(self):
        gram = rbf_gram(np.array([[0.0], [0.5], [1.0], [1.5]]), bandwidth=1.0)
        result = hilbert_empirical_bernstein_from_gram(gram, 0.025)
        self.assertTrue(np.isfinite(result["radius"]))
        self.assertTrue(np.all(np.isfinite(result["weights"])))
        self.assertTrue(np.all(result["weights"] >= 0.0))
        self.assertAlmostEqual(float(np.sum(result["weights"])), 1.0, places=12)
        self.assertGreater(result["radius"], 0.0)

    def test_invalid_inputs_fail_closed(self):
        with self.assertRaises(ValueError):
            hilbert_empirical_bernstein_from_gram(np.ones((2, 2)), 1.0)
        with self.assertRaises(ValueError):
            hilbert_empirical_bernstein_from_gram(np.ones((2, 3)), 0.05)
        with self.assertRaises(ValueError):
            hilbert_empirical_bernstein_from_gram(np.eye(2), 0.05, c1=0.9)

    def test_full_radius_matches_independent_explicit_feature_reference(self):
        # Independent finite-dimensional implementation of the theorem's
        # predictable tuning and Corollary-1 radius (no Gram recursion).
        x = np.array([[0.7, 0.1, 0.2], [-0.2, 0.8, 0.1],
                      [0.3, -0.4, 0.5], [0.1, 0.2, -0.6],
                      [-0.3, 0.2, 0.4]], dtype=float)
        alpha = 0.037
        bound = 1.0
        c1 = 0.5
        c2 = 0.25
        result = hilbert_empirical_bernstein_from_gram(
            gram_from_features(x), alpha, bound=bound, c1=c1, c2=c2
        )

        n = len(x)
        log_term = np.log(2.0 / alpha)
        ref_lambdas = []
        ref_residuals = []
        ref_weighted_centers = []
        residual_sum = 0.0
        for t in range(n):
            variance_hat_prev = (c2 * bound ** 2 + residual_sum) / (t + 1.0)
            raw = np.sqrt(2.0 * (4.0 * bound) ** 2 * log_term /
                          (variance_hat_prev * n))
            lam = min(float(raw), c1)
            if t == 0:
                center_prev = np.zeros(x.shape[1])
            else:
                prior_lams = np.asarray(ref_lambdas)
                center_prev = (prior_lams[:, None] * x[:t]).sum(axis=0) / prior_lams.sum()
            residual = float(np.sum((x[t] - center_prev) ** 2))
            ref_lambdas.append(lam)
            ref_residuals.append(residual)
            residual_sum += residual
            all_lams = np.asarray(ref_lambdas)
            ref_weighted_centers.append(
                (all_lams[:, None] * x[:t + 1]).sum(axis=0) / all_lams.sum()
            )

        ref_lambdas = np.asarray(ref_lambdas)
        ref_residuals = np.asarray(ref_residuals)
        ref_weights = ref_lambdas / ref_lambdas.sum()
        ref_center = ref_weights @ x
        ref_radius = (
            np.sum((-np.log1p(-ref_lambdas) - ref_lambdas) * ref_residuals)
            / (4.0 * bound)
            + 4.0 * bound * log_term
        ) / ref_lambdas.sum()

        self.assertTrue(np.allclose(result["lambdas"], ref_lambdas, rtol=1e-12, atol=1e-12))
        self.assertTrue(np.allclose(result["residual_sq"], ref_residuals, rtol=1e-12, atol=1e-12))
        self.assertTrue(np.allclose(result["weights"], ref_weights, rtol=1e-12, atol=1e-12))
        self.assertAlmostEqual(result["weighted_mean_norm_sq"], float(ref_center @ ref_center), places=12)
        self.assertAlmostEqual(result["radius"], float(ref_radius), places=12)

if __name__ == "__main__":
    unittest.main()
