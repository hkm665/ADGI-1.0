import unittest

import numpy as np

from experiments.causal_transportability.canonical_svd_factor import (
    canonical_factor_from_svd,
)
from experiments.causal_transportability.near_degenerate_cluster_sweep import run_sweep


class TestNearDegenerateClusterSweep(unittest.TestCase):
    def test_cluster_boundary_below_and_above_declared_threshold(self):
        tolerance = 1e-12
        threshold_gap = 2.0 * tolerance
        below = np.diag([4.0, 2.0 + 0.9 * threshold_gap / 2.0,
                         2.0 - 0.9 * threshold_gap / 2.0, 1.0])
        above = np.diag([4.0, 2.0 + 1.1 * threshold_gap / 2.0,
                         2.0 - 1.1 * threshold_gap / 2.0, 1.0])
        _, _, below_clusters = canonical_factor_from_svd(
            below, cluster_relative_tolerance=tolerance
        )
        _, _, above_clusters = canonical_factor_from_svd(
            above, cluster_relative_tolerance=tolerance
        )
        self.assertEqual([x["rank"] for x in below_clusters], [1, 2, 1])
        self.assertEqual([x["rank"] for x in above_clusters], [1, 1, 1, 1])

    def test_cluster_mean_reconstruction_error_matches_spectral_spread(self):
        tolerance = 1e-12
        gap = 0.9 * 2.0 * tolerance
        matrix = np.diag([4.0, 2.0 + gap / 2.0, 2.0 - gap / 2.0, 1.0])
        factor, _, clusters = canonical_factor_from_svd(
            matrix, cluster_relative_tolerance=tolerance
        )
        self.assertEqual([x["rank"] for x in clusters], [1, 2, 1])
        observed = float(np.linalg.norm(factor @ factor.T - matrix, ord="fro"))
        expected = gap / np.sqrt(2.0)
        self.assertAlmostEqual(observed / expected, 1.0, delta=1e-4)

    def test_internal_eigenvector_can_move_while_pair_subspace_is_fixed(self):
        gap = 1e-8
        matrix = np.diag([4.0, 2.0 + gap / 2.0, 2.0 - gap / 2.0, 1.0])
        perturbation = np.zeros((4, 4))
        perturbation[1, 2] = perturbation[2, 1] = gap
        base_values, base_vectors = np.linalg.eigh(matrix)
        changed_values, changed_vectors = np.linalg.eigh(matrix + perturbation)
        base_pair = base_vectors[:, -3:-1]
        changed_pair = changed_vectors[:, -3:-1]
        pair_projector_delta = np.linalg.norm(
            base_pair @ base_pair.T - changed_pair @ changed_pair.T, ord=2
        )
        base_single = base_vectors[:, -3:-2]
        changed_single = changed_vectors[:, -3:-2]
        single_projector_delta = np.linalg.norm(
            base_single @ base_single.T - changed_single @ changed_single.T, ord=2
        )
        self.assertLess(pair_projector_delta, 1e-12)
        self.assertGreater(single_projector_delta, 0.5)

    def test_near_zero_pair_partition_is_scale_invariant_at_high_condition(self):
        tolerance = 1e-12
        condition_number = 1e16
        low = 1.0 / condition_number
        pair_gap = 0.9 * tolerance * low
        spectrum = np.array([
            1.0, 0.1, 0.01, low + pair_gap / 2.0, low - pair_gap / 2.0
        ])
        for scale in (1e-8, 1.0, 1e8):
            matrix = np.diag(scale * spectrum)
            _, _, clusters = canonical_factor_from_svd(
                matrix, cluster_relative_tolerance=tolerance
            )
            self.assertEqual([x["rank"] for x in clusters], [1, 1, 1, 2])

    def test_sweep_is_deterministic_and_reports_boundary_crossings(self):
        first = run_sweep(seed=20261222)
        second = run_sweep(seed=20261222)
        self.assertEqual(first, second)
        self.assertEqual(first["record_count"], 20)
        self.assertEqual(first["scale_invariance_records"], second["scale_invariance_records"])
        self.assertEqual(first["condition_number_records"], second["condition_number_records"])
        self.assertEqual(len(first["condition_number_records"]), 30)
        self.assertEqual(first["spectral_resolution_records"], second["spectral_resolution_records"])
        self.assertEqual(len(first["spectral_resolution_records"]), 180)
        self.assertEqual(first["resolution_control_records"], second["resolution_control_records"])
        self.assertEqual(len(first["resolution_control_records"]), 216)
        for multiplier in (0.5, 1.0, 2.0, 4.0, 8.0, 16.0):
            for geometry in ("diagonal", "rotated"):
                rows = [
                    row for row in first["resolution_control_records"]
                    if row["gap_floor_multiplier"] == multiplier
                    and row["geometry"] == geometry
                ]
                self.assertEqual(len(rows), 9)
                self.assertTrue(all(row["accepted_as_spd"] for row in rows))
        for row in first["resolution_control_records"]:
            if row["gap_floor_multiplier"] >= 4.0:
                self.assertFalse(row["candidate_merges"])
            if row["gap_floor_multiplier"] == 0.5:
                self.assertTrue(row["candidate_merges"])
        for multiplier in (0.0, 0.5, 1.0, 2.0, 4.0, 8.0):
            for geometry in ("diagonal", "rotated"):
                rows = [
                    row for row in first["spectral_resolution_records"]
                    if row["guard_multiplier"] == multiplier
                    and row["geometry"] == geometry
                ]
                self.assertEqual(len(rows), 15)
                self.assertTrue(all(
                    row["residual_aware_rule_merges"] for row in rows
                    if multiplier >= 1.0
                ))
        diagonal_rows = [
            row for row in first["condition_number_records"]
            if row["geometry"] == "diagonal"
        ]
        self.assertTrue(all(row["accepted_as_spd"] for row in diagonal_rows))
        self.assertTrue(all(row["near_zero_pair_merged"] for row in diagonal_rows))
        corrected = [
            row["corrected_cluster_ranks"]
            for row in first["scale_invariance_records"]
        ]
        legacy = [
            row["legacy_unit_floor_cluster_ranks"]
            for row in first["scale_invariance_records"]
        ]
        self.assertEqual(corrected, [[1, 1, 1, 1]] * 3)
        self.assertNotEqual(legacy[0], legacy[1])
        by_gap = {
            ratio: [
                row for row in first["records"]
                if row["gap_ratio_to_cluster_threshold"] == ratio
            ]
            for ratio in first["gap_ratios"]
        }
        self.assertTrue(all(row["near_pair_merged"] for row in by_gap[0.5]
                            if row["perturbation_fraction_of_gap"] == 0.0))
        self.assertTrue(all(not row["near_pair_merged"] for row in by_gap[10.0]
                            if row["perturbation_fraction_of_gap"] == 0.0))
        for row in first["records"]:
            self.assertTrue(np.isfinite(row["canonical_reconstruction_frobenius"]))
            self.assertTrue(np.isfinite(row["near_pair_two_dimensional_projector_distance"]))


if __name__ == "__main__":
    unittest.main()
