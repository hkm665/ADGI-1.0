"""Banach fixed-point bound for cross-axis invariant-graph leakage.

For A=[[2I,C.T],[C,diag(2-gL,2+gR)]], define
G=diag(-gL,gR). The invariant graph X satisfies
    G X = X C.T X - C.
The map T(X)=G^{-1}(X C.T X-C) is a contraction on the closed
operator-norm ball of radius r when q=||C||/g_min < 1/2, where
r=(1-sqrt(1-4q^2))/(2q). This gives ||X||<=r and row-wise leakage
sqrt(Q_ii)<=||c_i||/(g_i-||C|| r), when the denominator is positive.
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np


def _matched_projector(matrix: np.ndarray, baseline_basis: np.ndarray) -> np.ndarray:
    values, vectors = np.linalg.eigh(matrix)
    best_score = -math.inf
    best_basis = None
    for indices in itertools.combinations(range(vectors.shape[1]), 2):
        candidate = vectors[:, indices]
        singular = np.linalg.svd(baseline_basis.T @ candidate, compute_uv=False)
        score = float(np.sum(np.clip(singular, 0.0, 1.0) ** 2))
        if score > best_score:
            best_score, best_basis = score, candidate
    if best_basis is None:
        raise RuntimeError("no rank-two candidate eigenspace")
    return best_basis @ best_basis.T


def _contraction_radius(q: float) -> float | None:
    if q == 0.0:
        return 0.0
    if not math.isfinite(q) or q < 0.0 or q >= 0.5:
        return None
    return (1.0 - math.sqrt(1.0 - 4.0*q*q)) / (2.0*q)


def _solve_graph(C: np.ndarray, left_gap: float, right_gap: float, tolerance: float = 1e-14) -> tuple[np.ndarray, int, float]:
    G = np.diag([-left_gap, right_gap])
    X = np.zeros((2, 2), dtype=float)
    for iteration in range(1, 10001):
        next_X = np.linalg.solve(G, X @ C.T @ X - C)
        if np.linalg.norm(next_X - X, ord=2) <= tolerance * (1.0 + np.linalg.norm(next_X, ord=2)):
            X = next_X
            residual = float(np.linalg.norm(G @ X - (X @ C.T @ X - C), ord=2))
            return X, iteration, residual
        X = next_X
    raise RuntimeError("invariant graph fixed-point iteration did not converge")


def run_cross_axis_graph_contraction_sweep(
    cross_coupling_levels: tuple[float, ...] = tuple(i * 0.005 for i in range(41)),
    direct_left: float = 0.02,
    direct_right: float = 0.02,
    cross_left: float | None = None,
    cross_right: float | None = None,
    left_gap: float = 1.0,
    right_gap: float = 0.5,
) -> dict:
    """Compare contraction-derived row bounds against matched eigenspaces."""
    scalars = (direct_left, direct_right, left_gap, right_gap)
    if any(not math.isfinite(v) for v in scalars) or direct_left < 0 or direct_right < 0 or left_gap <= 0 or right_gap <= 0:
        raise ValueError("couplings must be finite/nonnegative and gaps finite/positive")
    if not cross_coupling_levels or any(not math.isfinite(v) or v < 0 for v in cross_coupling_levels):
        raise ValueError("cross_coupling_levels must be non-empty, finite, and non-negative")
    cross_left = cross_left if cross_left is not None else 0.0
    cross_right = cross_right if cross_right is not None else 0.0
    if not math.isfinite(cross_left) or not math.isfinite(cross_right) or cross_left < 0 or cross_right < 0:
        raise ValueError("cross-axis baseline couplings must be finite and non-negative")

    baseline = np.diag([2.0-left_gap, 2.0, 2.0, 2.0+right_gap])
    baseline_basis = np.eye(4)[:, 1:3]
    records = []
    for level in cross_coupling_levels:
        C = np.array([
            [direct_left, cross_left + level],
            [cross_right + level, direct_right],
        ], dtype=float)
        epsilon = float(np.linalg.norm(C, ord=2))
        gmin = min(left_gap, right_gap)
        q = epsilon / gmin
        radius = _contraction_radius(q)
        row_norms = [float(np.linalg.norm(C[i, :])) for i in range(2)]
        if radius is None:
            records.append({
                "cross_coupling_level": float(level),
                "coupling_block": C.tolist(),
                "coupling_operator_norm": epsilon,
                "q": q,
                "contraction_radius": None,
                "contraction_constant": None,
                "left_row_leakage_bound": None,
                "right_row_leakage_bound": None,
                "left_observed_coordinate_leakage": None,
                "right_observed_coordinate_leakage": None,
                "status": "CONTRACTION_DOMAIN_UNAVAILABLE",
            })
            continue

        contraction_constant = 2.0*q*radius
        row_bounds = []
        denominators = []
        for gap, row_norm in zip((left_gap, right_gap), row_norms):
            denominator = gap - epsilon*radius
            denominators.append(denominator)
            row_bounds.append(None if denominator <= 0 else min(1.0, row_norm/denominator))

        X, iterations, residual = _solve_graph(C, left_gap, right_gap)
        # Matrix storage order is [left-external, target-1, target-2, right-external].
        # Reorder the graph basis from [target; external] into that original order.
        graph_basis = np.vstack((X[0:1, :], np.eye(2), X[1:2, :]))
        graph_projector = graph_basis @ np.linalg.solve(np.eye(2) + X.T @ X, graph_basis.T)
        matrix = baseline.copy()
        matrix[np.ix_([0, 3], [1, 2])] = C
        matrix[np.ix_([1, 2], [0, 3])] = C.T
        matched_projector = _matched_projector(matrix, baseline_basis)
        projector_disagreement = float(np.linalg.norm(graph_projector - matched_projector, ord=2))
        observed = [float(math.sqrt(max(0.0, matched_projector[0, 0]))),
                    float(math.sqrt(max(0.0, matched_projector[3, 3])))]
        row_holds = [
            None if row_bounds[i] is None else observed[i] <= row_bounds[i] + 1e-12
            for i in range(2)
        ]
        records.append({
            "cross_coupling_level": float(level),
            "coupling_block": C.tolist(),
            "coupling_operator_norm": epsilon,
            "left_full_coupling_row_norm": row_norms[0],
            "right_full_coupling_row_norm": row_norms[1],
            "left_external_gap": left_gap,
            "right_external_gap": right_gap,
            "q": q,
            "contraction_radius": radius,
            "contraction_constant": contraction_constant,
            "left_denominator": denominators[0],
            "right_denominator": denominators[1],
            "left_row_leakage_bound": row_bounds[0],
            "right_row_leakage_bound": row_bounds[1],
            "left_observed_coordinate_leakage": observed[0],
            "right_observed_coordinate_leakage": observed[1],
            "left_bound_holds": row_holds[0],
            "right_bound_holds": row_holds[1],
            "fixed_point_iterations": iterations,
            "fixed_point_residual": residual,
            "graph_vs_matched_projector_operator_distance": projector_disagreement,
            "accepted_as_spd": bool(np.linalg.eigvalsh(matrix)[0] > 0.0),
            "status": "CONTRACTION_BOUND_AVAILABLE",
        })

    available = [r for r in records if r["status"] == "CONTRACTION_BOUND_AVAILABLE"]
    return {
        "status": "NON_FORMAL_BANACH_CONTRACTION_GRAPH_BOUND_SWEEP",
        "assumptions": [
            "real symmetric block matrix",
            "target block A_T equals 2I",
            "external block A_E is diagonal with entries 2-left_gap and 2+right_gap",
            "all target-external coupling is represented by arbitrary real 2x2 C",
            "q=||C||_2/min(left_gap,right_gap) is strictly below 1/2",
            "the target invariant subspace is the continuous rank-two branch from C=0",
        ],
        "contraction_map": "T(X)=G^{-1}(X C^T X-C), G=diag(-left_gap,right_gap)",
        "contraction_radius": "r=(1-sqrt(1-4q^2))/(2q), q=||C||_2/g_min",
        "bound": "leakage_i <= min(1, ||c_i||_2/(g_i-||C||_2*r))",
        "record_count": len(records),
        "available_record_count": len(available),
        "all_available_bounds_hold": all(r["left_bound_holds"] and r["right_bound_holds"] for r in available),
        "maximum_graph_projector_disagreement": max((r["graph_vs_matched_projector_operator_distance"] for r in available), default=None),
        "records": records,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    result = run_cross_axis_graph_contraction_sweep()
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({k: result[k] for k in ("status", "record_count", "available_record_count", "all_available_bounds_hold", "maximum_graph_projector_disagreement")}, sort_keys=True))


if __name__ == "__main__":
    main()
