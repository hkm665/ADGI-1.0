import unittest

import numpy as np

from experiments.causal_transportability.canonical_svd_factor import (
    canonical_basis_from_projector,
    canonical_factor_from_svd,
)
from experiments.causal_transportability.run_mmd_exp010 import covariance


class TestCanonicalSvdFactor(unittest.TestCase):
    def test_projector_basis_invariant_to_random_rotations_and_permutations(self):
        matrix = covariance("source")
        u, singular_values, _ = np.linalg.svd(matrix)
        repeated = u[:, 1:4]
        projector = repeated @ repeated.T
        reference = canonical_basis_from_projector(projector, rank=3)
        rng = np.random.default_rng(20261221)

        for _ in range(100):
            raw = rng.normal(size=(3, 3))
            rotation, _ = np.linalg.qr(raw)
            candidate = repeated @ rotation
            candidate_projector = candidate @ candidate.T
            actual = canonical_basis_from_projector(candidate_projector, rank=3)
            np.testing.assert_allclose(actual, reference, rtol=0.0, atol=2e-14)
            np.testing.assert_allclose(actual.T @ actual, np.eye(3), atol=1e-12)
            np.testing.assert_allclose(
                actual @ actual.T, projector, rtol=0.0, atol=2e-14
            )

    def test_canonical_factor_reconstructs_source_covariance(self):
        matrix = covariance("source")
        factor, vectors, clusters = canonical_factor_from_svd(matrix)
        np.testing.assert_allclose(
            factor @ factor.T, matrix, rtol=0.0, atol=2e-12
        )
        np.testing.assert_allclose(vectors.T @ vectors, np.eye(4), atol=1e-12)
        self.assertEqual([item["rank"] for item in clusters], [1, 3])
        self.assertLess(max(item["singular_value_spread"] for item in clusters), 1e-12)

    def test_non_degenerate_covariances_reconstruct(self):
        for kind in ("moderate", "severe"):
            matrix = covariance(kind)
            factor, vectors, _ = canonical_factor_from_svd(matrix)
            np.testing.assert_allclose(
                factor @ factor.T, matrix, rtol=0.0, atol=2e-12
            )
            np.testing.assert_allclose(vectors.T @ vectors, np.eye(4), atol=1e-12)

    def test_near_degenerate_singular_values_are_not_merged(self):
        matrix = np.diag([3.0, 2.0 + 5e-10, 2.0, 1.0])
        _, vectors, clusters = canonical_factor_from_svd(
            matrix, cluster_relative_tolerance=1e-12
        )
        self.assertEqual([item["rank"] for item in clusters], [1, 1, 1, 1])
        np.testing.assert_allclose(vectors.T @ vectors, np.eye(4), atol=1e-12)

    def test_exact_cluster_mean_preserves_covariance_within_declared_tolerance(self):
        matrix = np.diag([3.0, 2.0, 2.0, 1.0])
        factor, _, clusters = canonical_factor_from_svd(matrix)
        np.testing.assert_allclose(factor @ factor.T, matrix, rtol=0.0, atol=1e-12)
        self.assertEqual([item["rank"] for item in clusters], [1, 2, 1])

    def test_rejects_nonfinite_or_nonsymmetric_projector(self):
        with self.assertRaises(ValueError):
            canonical_basis_from_projector(np.array([[np.nan]]), 1)
        with self.assertRaises(ValueError):
            canonical_basis_from_projector(np.array([[1.0, 0.2], [0.0, 1.0]]), 1)
        with self.assertRaises(ValueError):
            canonical_basis_from_projector(np.diag([0.8, 0.2]), 1)
        with self.assertRaises(ValueError):
            canonical_basis_from_projector(np.eye(2), 1)

    def test_rejects_indefinite_symmetric_matrix(self):
        with self.assertRaises(ValueError):
            canonical_factor_from_svd(np.diag([2.0, -1.0]))


if __name__ == "__main__":
    unittest.main()
