"""Row-wise leakage bound with explicit cross-axis coupling.

For A = [[A_T, C.T], [C, A_E]], with A_T=2I and diagonal A_E whose
external coordinates are separated from the target spectrum by gaps g_i,
the invariant graph X obeys

    C + A_E X = X A_T + X C.T X.

For external row i this yields
    (g_i - ||C|| ||X||) ||x_i|| <= ||c_i||.

A global Davis-Kahan sine bound supplies an upper bound on ||X||=tan(theta_max).
The resulting row-wise bound includes the FULL coupling row norm ||c_i||,
not only a nominal same-axis/direct entry. This is a finite-dimensional
symmetric block result under the stated diagonal-external-block assumptions.
It is not a universal bound for arbitrary perturbation blocks.
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np


def _matched_projector(matrix: np.ndarray, baseline: np.ndarray) -> np.ndarray:
    values, vectors = np.linalg.eigh(matrix)
    best_score = -math.inf
    best_basis = None
    for indices in itertools.combinations(range(vectors.shape[1]), 2):
        candidate = vectors[:, indices]
        singular = np.linalg.svd(baseline.T @ candidate, compute_uv=False)
        score = float(np.sum(np.clip(singular, 0.0, 1.0) ** 2))
        if score > best_score:
            best_score, best_basis = score, candidate
    if best_basis is None:
        raise RuntimeError("no rank-two candidate eigenspace")
    return best_basis @ best_basis.T


def run_cross_axis_coupled_row_bound_sweep(
    direct_coupling: float = 0.02,
    cross_coupling_levels: tuple[float, ...] = tuple(i * 0.005 for i in range(41)),
    left_gap: float = 1.0,
    right_gap: float = 0.5,
) -> dict:
    """Evaluate the row-wise graph bound on a symmetric 4x4 block fixture."""
    for name, value in (("direct_coupling", direct_coupling), ("left_gap", left_gap), ("right_gap", right_gap)):
        if not math.isfinite(value) or (value < 0.0 if name == "direct_coupling" else value <= 0.0):
            raise ValueError(f"{name} has an invalid value")
    if not cross_coupling_levels or any(not math.isfinite(v) or v < 0.0 for v in cross_coupling_levels):
        raise ValueError("cross_coupling_levels must be non-empty, finite, and non-negative")

    baseline_matrix = np.diag([2.0-left_gap, 2.0, 2.0, 2.0+right_gap])
    baseline_projector_basis = np.eye(4)[:, 1:3]
    minimum_gap = min(left_gap, right_gap)
    records = []
    for cross in cross_coupling_levels:
        coupling = np.array([[direct_coupling, cross], [cross, direct_coupling]], dtype=float)
        perturbation = np.zeros((4, 4), dtype=float)
        perturbation[np.ix_([0, 3], [1, 2])] = coupling
        perturbation[np.ix_([1, 2], [0, 3])] = coupling.T
        matrix = baseline_matrix + perturbation
        projector = _matched_projector(matrix, baseline_projector_basis)
        observed = [float(math.sqrt(max(0.0, projector[0, 0]))),
                    float(math.sqrt(max(0.0, projector[3, 3])))]

        coupling_norm = float(np.linalg.norm(coupling, ord=2))
        global_sine = None
        global_tangent = None
        if coupling_norm < minimum_gap:
            raw_sine = coupling_norm / (minimum_gap - coupling_norm)
            if raw_sine < 1.0:
                global_sine = raw_sine
                global_tangent = raw_sine / math.sqrt(1.0 - raw_sine * raw_sine)

        side_bounds = []
        side_denominators = []
        row_norms = [float(np.linalg.norm(coupling[0, :])), float(np.linalg.norm(coupling[1, :]))]
        for gap, row_norm in zip((left_gap, right_gap), row_norms):
            denominator = None if global_tangent is None else gap - coupling_norm * global_tangent
            side_denominators.append(denominator)
            side_bounds.append(
                None if denominator is None or denominator <= 0.0
                else min(1.0, row_norm / denominator)
            )
        records.append({
            "cross_coupling": float(cross),
            "coupling_block": coupling.tolist(),
            "coupling_operator_norm": coupling_norm,
            "left_full_coupling_row_norm": row_norms[0],
            "right_full_coupling_row_norm": row_norms[1],
            "left_external_gap": float(left_gap),
            "right_external_gap": float(right_gap),
            "global_davis_kahan_sine_bound": global_sine,
            "global_tangent_bound": global_tangent,
            "left_denominator_after_nonlinear_correction": side_denominators[0],
            "right_denominator_after_nonlinear_correction": side_denominators[1],
            "left_row_leakage_bound": side_bounds[0],
            "right_row_leakage_bound": side_bounds[1],
            "left_observed_coordinate_leakage": observed[0],
            "right_observed_coordinate_leakage": observed[1],
            "left_bound_available_and_holds": (
                None if side_bounds[0] is None else observed[0] <= side_bounds[0] + 1e-12
            ),
            "right_bound_available_and_holds": (
                None if side_bounds[1] is None else observed[1] <= side_bounds[1] + 1e-12
            ),
            "accepted_as_spd": bool(np.linalg.eigvalsh(matrix)[0] > 0.0),
        })
    available = [r for r in records if r["left_row_leakage_bound"] is not None and r["right_row_leakage_bound"] is not None]
    return {
        "status": "NON_FORMAL_CROSS_AXIS_GRAPH_ROW_BOUND_SWEEP",
        "assumptions": [
            "real symmetric block matrix",
            "target block A_T equals 2I",
            "external block A_E is diagonal with entries 2-left_gap and 2+right_gap",
            "all target-external coupling is represented by C; no external-external off-diagonal block",
            "global sine bound is strictly below one and row denominators are positive",
        ],
        "bound": "leakage_i <= min(1, ||c_i||_2 / (g_i - ||C||_2 * tan_bound))",
        "derivation_note": "The invariant-graph equation gives (g_i-||C||*||X||)||x_i||<=||c_i||; projector coordinate leakage is <=||x_i||. The global sine bound gives ||X||=tan(theta_max)<=tan_bound.",
        "direct_coupling": float(direct_coupling),
        "left_gap": float(left_gap),
        "right_gap": float(right_gap),
        "record_count": len(records),
        "available_record_count": len(available),
        "all_available_bounds_hold": all(
            r["left_bound_available_and_holds"] and r["right_bound_available_and_holds"] for r in available
        ),
        "records": records,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    result = run_cross_axis_coupled_row_bound_sweep()
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({k: result[k] for k in ("status", "record_count", "available_record_count", "all_available_bounds_hold")}, sort_keys=True))


if __name__ == "__main__":
    main()
