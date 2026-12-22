import unittest

import numpy as np

from experiments.causal_transportability.spectral_resolution_diagnostic import (
    classify_symmetric_spectrum,
    run_dimension_sweep,
    run_perturbation_stability_sweep,
    run_gap_boundary_sweep,
    run_subspace_coupling_sweep,
    _subspace_perturbation_record,
)


class TestSpectralResolutionDiagnostic(unittest.TestCase):
    def test_exact_pair_is_reported_as_isolated_subspace_not_exact_multiplicity(self):
        matrix = np.diag([4.0, 2.0, 2.0, 1.0])
        result = classify_symmetric_spectrum(matrix)
        pair = result["pair_records"][1]
        self.assertEqual(pair["status"], "UNRESOLVED_GAP")
        cluster = next(block for block in result["blocks"] if block["rank"] == 2)
        self.assertEqual(cluster["status"], "ISOLATED_SUBSPACE_CLUSTER")
        self.assertTrue(cluster["external_left_gap_resolved"])
        self.assertTrue(cluster["external_right_gap_resolved"])
        self.assertIn("does not assert", result["interpretation"])

    def test_well_separated_pair_is_not_grouped(self):
        matrix = np.diag([4.0, 2.0, 2.0 - 1e-7, 1.0])
        result = classify_symmetric_spectrum(matrix)
        self.assertEqual(result["pair_records"][1]["status"], "RESOLVED_SEPARATED")
        self.assertFalse(any(block["rank"] == 2 for block in result["blocks"]))

    def test_global_scaling_preserves_pair_and_subspace_decisions(self):
        base = np.diag([4.0, 2.0, 2.0, 1.0])
        signatures = []
        for scale in (1e-8, 1.0, 1e8):
            result = classify_symmetric_spectrum(scale * base)
            signatures.append((
                [pair["status"] for pair in result["pair_records"]],
                [(block["rank"], block["status"]) for block in result["blocks"]],
            ))
        self.assertEqual(signatures[0], signatures[1])
        self.assertEqual(signatures[1], signatures[2])

    def test_dimension_sweep_keeps_equal_and_separated_controls_distinct(self):
        result = run_dimension_sweep()
        self.assertEqual(result["record_count"], 60)
        for dimension in result["dimensions"]:
            for scale in result["scales"]:
                for geometry in ("diagonal", "rotated"):
                    equal = [
                        row for row in result["records"]
                        if row["dimension"] == dimension
                        and row["scale"] == scale
                        and row["geometry"] == geometry
                        and row["control"] == "equal_pair"
                    ]
                    separated = [
                        row for row in result["records"]
                        if row["dimension"] == dimension
                        and row["scale"] == scale
                        and row["geometry"] == geometry
                        and row["control"] == "separated_pair"
                    ]
                    self.assertEqual(len(equal), 1)
                    self.assertEqual(equal[0]["status"], "ISOLATED_SUBSPACE_CLUSTER")
                    self.assertEqual(equal[0]["block_rank"], 2)
                    self.assertEqual(equal[0]["pair_gap_status"], "UNRESOLVED_GAP")
                    self.assertEqual(len(separated), 1)
                    self.assertEqual(separated[0]["pair_gap_status"], "RESOLVED_SEPARATED")

    def test_gap_boundary_sweep_records_margins_and_projector_stability(self):
        result = run_gap_boundary_sweep(
            dimensions=(4, 8),
            scales=(1e-8, 1.0),
            geometries=("diagonal", "rotated"),
            target_gap_threshold_ratios=(0.8, 1.0, 1.2),
            perturbation_threshold_multipliers=(0.0, 0.5, 1.0),
        )
        self.assertEqual(result["record_count"], 72)
        for row in result["records"]:
            self.assertTrue(row["accepted_as_spd"])
            self.assertGreaterEqual(row["projector_distance_from_unperturbed"], 0.0)
            self.assertLessEqual(row["projector_distance_from_unperturbed"], 1.0 + 1e-10)
            self.assertAlmostEqual(
                row["decision_margin"],
                row["observed_gap"] - row["candidate_threshold"],
                places=14,
            )
            self.assertIn(row["pair_status"], ("RESOLVED_SEPARATED", "UNRESOLVED_GAP"))

    def test_gap_boundary_sweep_rejects_invalid_perturbation(self):
        with self.assertRaises(ValueError):
            run_gap_boundary_sweep(
                dimensions=(4,),
                scales=(1.0,),
                geometries=("diagonal",),
                target_gap_threshold_ratios=(1.0,),
                perturbation_threshold_multipliers=(-0.1,),
            )

    def test_subspace_coupling_sweep_measures_random_and_adversarial_directions(self):
        result = run_subspace_coupling_sweep(
            dimensions=(4, 8),
            scales=(1e-8, 1.0),
            geometries=("diagonal", "rotated"),
            external_gap_over_perturbation=(10.0, 1.0),
            random_directions=2,
        )
        # 2 dimensions × 2 scales × 2 geometries ×
        # [2 ratios × (2 random + 4 adversarial) + 3 default fractions × 2 internal] = 144.
        self.assertEqual(result["record_count"], 144)
        self.assertTrue(all(row["accepted_as_spd"] for row in result["records"]))
        for row in result["records"]:
            self.assertGreaterEqual(row["principal_angle_max_radians"], 0.0)
            self.assertLessEqual(row["principal_angle_max_radians"], np.pi / 2 + 1e-12)
            self.assertGreaterEqual(row["projector_operator_distance"], 0.0)
            self.assertLessEqual(row["projector_operator_distance"], 1.0 + 1e-10)
            self.assertGreaterEqual(row["projector_frobenius_distance"], 0.0)
        adversarial = [row for row in result["records"] if row["direction"].startswith("adversarial")]
        internal = [row for row in result["records"] if row["direction"].startswith("internal")]
        self.assertEqual(len(adversarial), 64)
        self.assertEqual(len(internal), 48)
        self.assertLess(max(row["projector_operator_distance"] for row in internal), 1e-10)
        self.assertLess(max(row["principal_angle_max_radians"] for row in internal), 1e-6)
        for row in result["records"]:
            # For equal-rank orthogonal projectors, ||P-Q||_2 = sin(theta_max)
            # and ||P-Q||_F = sqrt(2 * sum_i sin(theta_i)^2).
            for prefix in ("", "overlap_matched_"):
                max_angle = row[
                    prefix + "principal_angle_max_radians"
                ]
                op_distance = row[
                    prefix + "projector_operator_distance"
                ]
                min_angle = row[
                    prefix + "principal_angle_min_radians"
                ]
                fro_distance = row[
                    prefix + "projector_frobenius_distance"
                ]
                self.assertAlmostEqual(
                    op_distance, np.sin(max_angle), delta=2e-7
                )
                expected_fro = np.sqrt(
                    2.0 * (
                        np.sin(max_angle) ** 2 + np.sin(min_angle) ** 2
                    )
                )
                self.assertAlmostEqual(fro_distance, expected_fro, delta=2e-7)
            self.assertIn(
                row["overlap_match_status"],
                ("UNIQUE_OVERLAP_MATCH", "AMBIGUOUS_OVERLAP_MATCH"),
            )
        for row in adversarial:
            self.assertAlmostEqual(
                row["actual_perturbation_norm"],
                row["requested_perturbation_norm"],
                delta=max(1e-14, row["requested_perturbation_norm"] * 1e-10),
            )

    def test_rank_slice_exchange_is_separated_from_overlap_matched_tracking(self):
        result = run_subspace_coupling_sweep(
            dimensions=(4,),
            scales=(1e-8,),
            geometries=("diagonal",),
            external_gap_over_perturbation=(2.0,),
            random_directions=1,
        )
        row = next(
            row for row in result["records"]
            if row["direction"] == "adversarial_left_target0"
        )
        # The fixed sorted-rank slice exchanges one vector across the opposite
        # (smaller) boundary; the best-overlap eigenspace tracks the original
        # two-dimensional block more faithfully.
        self.assertAlmostEqual(row["principal_angle_max_radians"], np.pi / 2, places=10)
        self.assertAlmostEqual(
            row["overlap_matched_principal_angle_max_radians"],
            np.pi / 8,
            places=10,
        )
        self.assertLess(
            row["overlap_matched_projector_operator_distance"],
            row["projector_operator_distance"],
        )
        self.assertGreater(row["overlap_matched_external_spectral_separation"], 0.0)

    def test_overlap_tracking_is_ambiguous_when_external_spectral_gap_closes(self):
        baseline = np.diag([0.5, 1.0, 1.0, 1.1])
        perturbed = np.diag([0.5, 1.0, 1.0, 1.0])
        baseline_subspace = np.eye(4)[:, 1:3]
        baseline_projector = baseline_subspace @ baseline_subspace.T
        row = _subspace_perturbation_record(
            perturbed, baseline, baseline_subspace, baseline_projector,
            pair_index=1, dimension=4, scale=1.0, geometry="diagonal",
            gap_ratio=None, direction_name="external_gap_closure",
            reference_gap=0.1, requested_perturbation_norm=0.1,
            left_gap=0.5, right_gap=0.1,
        )
        self.assertEqual(row["overlap_match_status"], "AMBIGUOUS_OVERLAP_MATCH")
        self.assertIn(
            "EXTERNAL_SEPARATION_BELOW_NUMERICAL_FLOOR",
            row["overlap_match_ambiguity_reasons"],
        )
        self.assertFalse(row["matched_separation_resolved"])
        self.assertEqual(row["overlap_matched_external_spectral_separation"], 0.0)

    def test_adaptive_cluster_expands_rank_when_external_eigenvalue_is_degenerate(self):
        baseline = np.diag([0.5, 1.0, 1.0, 1.1])
        perturbed = np.diag([0.5, 1.0, 1.0, 1.0])
        baseline_subspace = np.eye(4)[:, 1:3]
        baseline_projector = baseline_subspace @ baseline_subspace.T
        row = _subspace_perturbation_record(
            perturbed, baseline, baseline_subspace, baseline_projector,
            pair_index=1, dimension=4, scale=1.0, geometry="diagonal",
            gap_ratio=None, direction_name="external_degeneracy",
            reference_gap=0.1, requested_perturbation_norm=0.1,
            left_gap=0.5, right_gap=0.1,
        )
        self.assertEqual(row["overlap_match_status"], "AMBIGUOUS_OVERLAP_MATCH")
        self.assertEqual(row["spectral_cluster_indices"], [1, 2, 3])
        self.assertEqual(row["spectral_cluster_rank"], 3)
        self.assertEqual(row["spectral_cluster_status"], "ISOLATED_SPECTRAL_CLUSTER")
        self.assertEqual(row["spectral_cluster_boundary_gap_left"], 0.5)
        self.assertIsNone(row["spectral_cluster_boundary_gap_right"])
        self.assertIn(
            "ADAPTIVE_CLUSTER_EXPANSION_REQUIRED",
            row["overlap_match_ambiguity_reasons"],
        )

    def test_adaptive_cluster_records_side_specific_resolution_floors(self):
        baseline = np.diag([0.5, 1.0, 1.0, 1.1])
        perturbed = np.diag([0.5, 1.0, 1.0, 1.0])
        baseline_subspace = np.eye(4)[:, 1:3]
        baseline_projector = baseline_subspace @ baseline_subspace.T
        row = _subspace_perturbation_record(
            perturbed, baseline, baseline_subspace, baseline_projector,
            pair_index=1, dimension=4, scale=1.0, geometry="diagonal",
            gap_ratio=None, direction_name="side_specific_floor",
            reference_gap=0.1, requested_perturbation_norm=0.1,
            left_gap=0.5, right_gap=0.1,
        )
        self.assertIsNotNone(row["spectral_cluster_left_boundary_resolution_floor"])
        self.assertIsNone(row["spectral_cluster_right_boundary_resolution_floor"])
        self.assertGreater(
            row["spectral_cluster_boundary_gap_left"],
            row["spectral_cluster_left_boundary_resolution_floor"],
        )
        self.assertEqual(row["spectral_cluster_rank"], 3)

    def test_noncontiguous_matched_indices_remain_separate_components(self):
        baseline = np.diag([0.5, 0.8, 1.0, 1.2])
        baseline_subspace = np.eye(4)[:, [0, 2]]
        baseline_projector = baseline_subspace @ baseline_subspace.T
        row = _subspace_perturbation_record(
            baseline, baseline, baseline_subspace, baseline_projector,
            pair_index=1, dimension=4, scale=1.0, geometry="diagonal",
            gap_ratio=None, direction_name="noncontiguous_match",
            reference_gap=0.2, requested_perturbation_norm=0.0,
            left_gap=0.2, right_gap=0.2,
        )
        self.assertEqual(row["overlap_matched_indices"], [0, 2])
        self.assertEqual(row["spectral_cluster_indices"], [0, 2])
        self.assertEqual(row["spectral_cluster_rank"], 2)
        self.assertEqual(row["selected_spectral_rank_sum"], 2)
        self.assertEqual(row["spectral_cluster_component_count"], 2)
        self.assertEqual(row["selected_spectral_component_count"], 2)
        self.assertEqual(
            [component["indices"] for component in row["spectral_cluster_components"]],
            [[0], [2]],
        )
        self.assertEqual(
            row["spectral_cluster_status"],
            "MULTIPLE_ISOLATED_SPECTRAL_CLUSTERS",
        )
        self.assertEqual(row["spectral_cluster_envelope_indices"], [0, 1, 2])

    def test_full_spectrum_degeneracy_is_not_reported_as_isolated(self):
        baseline = np.eye(4)
        baseline_subspace = np.eye(4)[:, :2]
        baseline_projector = baseline_subspace @ baseline_subspace.T
        row = _subspace_perturbation_record(
            baseline, baseline, baseline_subspace, baseline_projector,
            pair_index=1, dimension=4, scale=1.0, geometry="diagonal",
            gap_ratio=None, direction_name="full_spectrum_degeneracy",
            reference_gap=0.0, requested_perturbation_norm=0.0,
            left_gap=0.0, right_gap=0.0,
        )
        self.assertEqual(row["spectral_cluster_indices"], [0, 1, 2, 3])
        self.assertEqual(row["spectral_cluster_component_count"], 1)
        self.assertEqual(row["spectral_cluster_status"], "UNRESOLVED_FULL_SPECTRUM")
        self.assertIn("NO_RESOLVED_SPECTRAL_BOUNDARY", row["overlap_match_ambiguity_reasons"])

    def test_controlled_perturbation_stability_sweep_tracks_gap_ratio(self):
        result = run_perturbation_stability_sweep(
            perturbation_gap_fractions=(0.0, 0.1, 0.2, 0.4, 0.6)
        )
        self.assertEqual(result["record_count"], 15)
        by_direction = {}
        for row in result["records"]:
            by_direction.setdefault(row["direction"], []).append(row)
            self.assertTrue(row["accepted_as_spd"])
            self.assertLessEqual(row["actual_perturbation_norm"], 0.6 + 1e-12)
            if row["davis_kahan_bound_available"]:
                self.assertTrue(row["observed_within_recorded_bound"])
        for rows in by_direction.values():
            angles = [row["overlap_matched_principal_angle_max_radians"] for row in rows]
            self.assertEqual(angles[0], 0.0)
            self.assertTrue(all(a <= b + 1e-12 for a, b in zip(angles, angles[1:])))
        lower = by_direction["lower_external_coupling"]
        self.assertTrue(lower[1]["bound_nontrivial"])
        self.assertLess(
            lower[1]["observed_sine_max_principal_angle"],
            lower[1]["davis_kahan_sine_bound"],
        )

    def test_controlled_perturbation_stability_sweep_rejects_invalid_fractions(self):
        with self.assertRaises(ValueError):
            run_perturbation_stability_sweep(perturbation_gap_fractions=())
        with self.assertRaises(ValueError):
            run_perturbation_stability_sweep(perturbation_gap_fractions=(-0.1,))
        with self.assertRaises(ValueError):
            run_perturbation_stability_sweep(perturbation_gap_fractions=(1.0,))

    def test_subspace_coupling_sweep_rejects_invalid_gap_ratio(self):
        with self.assertRaises(ValueError):
            run_subspace_coupling_sweep(
                dimensions=(4,), scales=(1.0,), geometries=("diagonal",),
                external_gap_over_perturbation=(0.5,), random_directions=1,
            )

    def test_rejects_invalid_inputs(self):
        with self.assertRaises(ValueError):
            classify_symmetric_spectrum(np.ones((2, 3)))
        with self.assertRaises(ValueError):
            classify_symmetric_spectrum(np.array([[1.0, 2.0], [0.0, 1.0]]))
        with self.assertRaises(ValueError):
            classify_symmetric_spectrum(np.eye(2), guard_multiplier=-1.0)


if __name__ == "__main__":
    unittest.main()
