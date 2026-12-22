"""Asymmetric external-gap perturbation sensitivity for spectral subspaces.

Research-only deterministic matrix diagnostics. This module does not alter
production SVD canonicalization, CT sampling, or any Transformer architecture.
"""
from __future__ import annotations

import numpy as np

from .spectral_resolution_diagnostic import _subspace_perturbation_record


def run_asymmetric_gap_perturbation_sweep(
    perturbation_gap_fractions: tuple[float, ...] = (
        0.0, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8
    ),
) -> dict:
    """Compare lower/upper/two-sided coupling under unequal external gaps.

    Baseline spectrum is [1, 2, 2, 2.5]. The target rank-2 eigenspace is
    coordinates 1 and 2. Its lower and upper external gaps are 1.0 and 0.5.
    All directions use the same perturbation operator norm epsilon equal to
    fraction * min(external gaps), so directional differences are attributable
    to the unequal spectral separation rather than different perturbation size.
    """
    if not perturbation_gap_fractions:
        raise ValueError("at least one perturbation fraction is required")
    if any(
        not np.isfinite(value) or value < 0.0 or value >= 1.0
        for value in perturbation_gap_fractions
    ):
        raise ValueError("perturbation fractions must be finite in [0, 1)")

    baseline = np.diag([1.0, 2.0, 2.0, 2.5]).astype(np.float64)
    baseline_subspace = np.eye(4, dtype=np.float64)[:, 1:3]
    baseline_projector = baseline_subspace @ baseline_subspace.T
    lower_gap = 1.0
    upper_gap = 0.5
    minimum_gap = min(lower_gap, upper_gap)
    directions = (
        "lower_external_coupling",
        "upper_external_coupling",
        "two_sided_coupling",
    )
    records = []

    for fraction in perturbation_gap_fractions:
        epsilon = float(fraction * minimum_gap)
        for direction in directions:
            perturbation = np.zeros((4, 4), dtype=np.float64)
            if direction in ("lower_external_coupling", "two_sided_coupling"):
                perturbation[0, 1] = epsilon
                perturbation[1, 0] = epsilon
            if direction in ("upper_external_coupling", "two_sided_coupling"):
                perturbation[2, 3] = epsilon
                perturbation[3, 2] = epsilon
            matrix = baseline + perturbation
            row = _subspace_perturbation_record(
                matrix,
                baseline,
                baseline_subspace,
                baseline_projector,
                pair_index=1,
                dimension=4,
                scale=1.0,
                geometry="diagonal_asymmetric_external_gaps",
                gap_ratio=(minimum_gap / epsilon if epsilon > 0.0 else None),
                direction_name=direction,
                reference_gap=minimum_gap,
                requested_perturbation_norm=epsilon,
                left_gap=lower_gap,
                right_gap=upper_gap,
            )

            # The comparison uses the minimum baseline separation from the
            # target cluster to its complement. Clipping at one makes the
            # reported sine bound valid but uninformative once it reaches one.
            bound_available = bool(epsilon < minimum_gap)
            unclipped_bound = (
                epsilon / (minimum_gap - epsilon)
                if bound_available else None
            )
            clipped_bound = (
                min(1.0, unclipped_bound)
                if unclipped_bound is not None else None
            )
            angle_min = float(row["overlap_matched_principal_angle_min_radians"])
            angle_max = float(row["overlap_matched_principal_angle_max_radians"])
            row.update({
                "perturbation_gap_fraction": float(fraction),
                "baseline_lower_external_gap": lower_gap,
                "baseline_upper_external_gap": upper_gap,
                "baseline_minimum_external_gap": minimum_gap,
                "actual_perturbation_operator_norm": float(
                    np.linalg.norm(matrix - baseline, ord=2)
                ),
                "davis_kahan_bound_available": bound_available,
                "davis_kahan_sine_bound_unclipped": unclipped_bound,
                "davis_kahan_sine_bound": clipped_bound,
                "bound_nontrivial": bool(
                    clipped_bound is not None and clipped_bound < 1.0
                ),
                "observed_sine_min_principal_angle": float(np.sin(angle_min)),
                "observed_sine_max_principal_angle": float(np.sin(angle_max)),
                "observed_within_recorded_bound": (
                    None if clipped_bound is None
                    else bool(np.sin(angle_max) <= clipped_bound + 1e-12)
                ),
            })
            records.append(row)

    return {
        "status": "NON_FORMAL_ASYMMETRIC_GAP_SENSITIVITY_DIAGNOSTIC",
        "baseline_eigenvalues": [1.0, 2.0, 2.0, 2.5],
        "target_rank": 2,
        "baseline_lower_external_gap": lower_gap,
        "baseline_upper_external_gap": upper_gap,
        "baseline_minimum_external_gap": minimum_gap,
        "perturbation_gap_fractions": list(perturbation_gap_fractions),
        "directions": list(directions),
        "record_count": len(records),
        "records": records,
        "interpretation": (
            "Finite-dimensional deterministic sensitivity only. All directions "
            "use the same perturbation operator norm. The Davis-Kahan-style "
            "comparison uses the minimum baseline external gap and is clipped "
            "at one; a clipped value of one is trivial. This is not a coverage "
            "result, a universal numerical error certificate, or a model-layer "
            "growth rule."
        ),
    }
