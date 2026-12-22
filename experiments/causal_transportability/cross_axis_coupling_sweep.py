"""Cross-axis coupling stress test for side-specific spectral-gap envelopes.

The fixture is a 4x4 symmetric matrix with a rank-2 target eigenspace and
asymmetric external gaps. Direct lower/upper couplings are kept small while
cross-axis terms couple each external direction to the opposite target axis.
This intentionally violates the independent two-level block assumption.
"""
from __future__ import annotations

import math
import numpy as np


def _best_overlap_rank_two(matrix: np.ndarray, baseline: np.ndarray) -> tuple:
    values, vectors = np.linalg.eigh(matrix)
    candidates = []
    for i in range(vectors.shape[1] - 1):
        for j in range(i + 1, vectors.shape[1]):
            candidate = vectors[:, (i, j)]
            singular = np.linalg.svd(baseline.T @ candidate, compute_uv=False)
            singular = np.clip(singular, 0.0, 1.0)
            score = float(np.sum(singular ** 2))
            candidates.append((score, (i, j), np.sort(np.arccos(singular))))
    candidates.sort(key=lambda item: (-item[0], item[1]))
    return values, candidates[0], candidates[1][0]


def run_cross_axis_coupling_sweep(
    direct_coupling: float = 0.02,
    cross_coupling_levels: tuple[float, ...] = (0.0, 0.025, 0.05, 0.1, 0.15, 0.2),
    left_gap: float = 1.0,
    right_gap: float = 0.5,
) -> dict:
    """Compare naive side envelopes against a non-separable cross-axis fixture."""
    if not math.isfinite(direct_coupling) or direct_coupling < 0.0:
        raise ValueError("direct_coupling must be finite and non-negative")
    if not math.isfinite(left_gap) or left_gap <= 0.0:
        raise ValueError("left_gap must be finite and positive")
    if not math.isfinite(right_gap) or right_gap <= 0.0:
        raise ValueError("right_gap must be finite and positive")
    if not cross_coupling_levels:
        raise ValueError("at least one cross-coupling level is required")
    if any(not math.isfinite(x) or x < 0.0 for x in cross_coupling_levels):
        raise ValueError("cross-coupling levels must be finite and non-negative")

    center = 2.0
    baseline_matrix = np.diag([
        center - left_gap, center, center, center + right_gap
    ])
    baseline_subspace = np.eye(4)[:, 1:3]
    left_bound = min(1.0, direct_coupling / (left_gap - direct_coupling)) if direct_coupling < left_gap else None
    right_bound = min(1.0, direct_coupling / (right_gap - direct_coupling)) if direct_coupling < right_gap else None
    rows = []
    for cross in cross_coupling_levels:
        perturbation = np.zeros((4, 4), dtype=np.float64)
        # Separable direct terms: lower external -> first target axis;
        # second target axis -> upper external.
        perturbation[0, 1] = perturbation[1, 0] = direct_coupling
        perturbation[2, 3] = perturbation[3, 2] = direct_coupling
        # Cross-axis terms: each external direction also couples to the
        # opposite target coordinate, destroying the two independent 2x2 blocks.
        perturbation[0, 2] = perturbation[2, 0] = cross
        perturbation[1, 3] = perturbation[3, 1] = cross

        matrix = baseline_matrix + perturbation
        values, best, second_score = _best_overlap_rank_two(matrix, baseline_subspace)
        _, matched_indices, angles = best
        observed_sines = [float(math.sin(float(angle))) for angle in angles]
        matched_basis = np.linalg.eigh(matrix)[1][:, matched_indices]
        matched_projector = matched_basis @ matched_basis.T
        projector_diagonal = np.clip(np.diag(matched_projector), 0.0, 1.0)
        # Coordinate leakage is direction-labelled: ||Q e_i|| = sqrt(Q_ii)
        # for an orthogonal projector Q. Unlike principal angles, these values
        # retain the identity of the lower (i=0) and upper (i=3) axes.
        left_coordinate_leakage = float(math.sqrt(float(projector_diagonal[0])))
        right_coordinate_leakage = float(math.sqrt(float(projector_diagonal[3])))
        perturbation_norm = float(np.linalg.norm(perturbation, ord=2))
        minimum_gap = min(left_gap, right_gap)
        global_available = perturbation_norm < minimum_gap
        global_raw = perturbation_norm / (minimum_gap - perturbation_norm) if global_available else None
        global_bound = min(1.0, global_raw) if global_raw is not None else None
        rows.append({
            "cross_coupling": float(cross),
            "direct_lower_coupling": float(direct_coupling),
            "direct_upper_coupling": float(direct_coupling),
            "baseline_left_gap": float(left_gap),
            "baseline_right_gap": float(right_gap),
            "matched_eigenvalue_indices": list(matched_indices),
            "matched_overlap_score": float(best[0]),
            "overlap_score_margin": float(best[0] - second_score),
            "matched_principal_angles_radians": [float(x) for x in angles],
            "observed_sines_sorted": observed_sines,
            "matched_projector_diagonal": [float(x) for x in projector_diagonal],
            "left_coordinate_leakage": left_coordinate_leakage,
            "right_coordinate_leakage": right_coordinate_leakage,
            "left_naive_side_bound": left_bound,
            "right_naive_side_bound": right_bound,
            "left_coordinate_leakage_exceeds_naive_side_bound": (
                None if left_bound is None
                else left_coordinate_leakage > left_bound + 1e-12
            ),
            "right_coordinate_leakage_exceeds_naive_side_bound": (
                None if right_bound is None
                else right_coordinate_leakage > right_bound + 1e-12
            ),
            "perturbation_operator_norm": perturbation_norm,
            "global_min_gap_bound_available": global_available,
            "global_min_gap_sine_bound": global_bound,
            "maximum_observed_sine_within_global_bound": (
                None if global_bound is None
                else max(observed_sines) <= global_bound + 1e-12
            ),
            "minimum_eigenvalue": float(values[0]),
            "accepted_as_spd": bool(values[0] > 0.0),
        })

    violations = sum(
        bool(
            row["left_coordinate_leakage_exceeds_naive_side_bound"]
            or row["right_coordinate_leakage_exceeds_naive_side_bound"]
        )
        for row in rows
    )
    return {
        "status": "NON_FORMAL_CROSS_AXIS_COUNTEREXAMPLE_SEARCH",
        "assumption_broken": "independent lower/upper two-level block coupling",
        "matrix_construction": (
            "diag(2-gL,2,2,2+gR) plus direct (0,1)/(2,3) and cross-axis "
            "(0,2)/(1,3) symmetric couplings"
        ),
        "direct_coupling": direct_coupling,
        "cross_coupling_levels": list(cross_coupling_levels),
        "left_gap": left_gap,
        "right_gap": right_gap,
        "record_count": len(rows),
        "naive_side_bound_violation_count": violations,
        "records": rows,
        "interpretation": (
            "Principal angles are reported only as unordered subspace geometry. "
            "Direction-labelled comparisons use coordinate leakage "
            "sqrt(Q_ii) from the matched rank-two projector Q, separately for "
            "the lower and upper external axes. A violation falsifies transfer "
            "of the independent-block side envelope to this cross-axis "
            "construction; this is a finite-matrix diagnostic, not a general "
            "side-specific theorem. The global norm/min-gap comparison is "
            "retained when its denominator is positive."
        ),
    }
