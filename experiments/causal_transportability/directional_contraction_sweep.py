"""Directional stress sweep for the §71.22 graph-contraction row bounds.

For each q<1/2, construct rank-one coupling blocks C=(g_min*q) u v^T
with nonnegative unit vectors u,v. Varying their angles reallocates the same
operator-norm coupling across the two external rows and target coordinates.
This probes row-wise bound behavior, not a theorem extension.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from experiments.causal_transportability.cross_axis_graph_contraction_bound import (
    run_cross_axis_graph_contraction_sweep,
)

DEFAULT_Q_VALUES = (0.10, 0.25, 0.40, 0.49, 0.4999)
DEFAULT_ANGLES = (0.0, math.pi / 8, math.pi / 4, 3 * math.pi / 8, math.pi / 2)


def run_directional_contraction_sweep(
    q_values: tuple[float, ...] = DEFAULT_Q_VALUES,
    angles: tuple[float, ...] = DEFAULT_ANGLES,
) -> dict:
    if not q_values or any(not math.isfinite(q) or q < 0 or q >= 0.5 for q in q_values):
        raise ValueError("q_values must be non-empty, finite, and in [0, 1/2)")
    if not angles or any(not math.isfinite(a) or a < 0 or a > math.pi / 2 for a in angles):
        raise ValueError("angles must be non-empty, finite, and in [0, pi/2]")

    rows = []
    g_min = 0.5
    for q in q_values:
        scale = g_min * q
        for theta in angles:
            u = (math.cos(theta), math.sin(theta))
            for phi in angles:
                v = (math.cos(phi), math.sin(phi))
                C = (
                    scale * u[0] * v[0],
                    scale * u[0] * v[1],
                    scale * u[1] * v[0],
                    scale * u[1] * v[1],
                )
                result = run_cross_axis_graph_contraction_sweep(
                    cross_coupling_levels=(0.0,),
                    direct_left=C[0],
                    cross_left=C[1],
                    cross_right=C[2],
                    direct_right=C[3],
                    left_gap=1.0,
                    right_gap=g_min,
                )
                record = result["records"][0]
                rows.append({
                    "requested_q": q,
                    "theta": theta,
                    "phi": phi,
                    "realized_q": record["q"],
                    "left_row_norm": record["left_full_coupling_row_norm"],
                    "right_row_norm": record["right_full_coupling_row_norm"],
                    "left_row_bound": record["left_row_leakage_bound"],
                    "right_row_bound": record["right_row_leakage_bound"],
                    "left_observed_leakage": record["left_observed_coordinate_leakage"],
                    "right_observed_leakage": record["right_observed_coordinate_leakage"],
                    "left_bound_holds": record["left_bound_holds"],
                    "right_bound_holds": record["right_bound_holds"],
                    "contraction_radius": record["contraction_radius"],
                    "contraction_constant": record["contraction_constant"],
                    "fixed_point_iterations": record["fixed_point_iterations"],
                    "fixed_point_residual": record["fixed_point_residual"],
                    "projector_disagreement": record["graph_vs_matched_projector_operator_distance"],
                    "status": record["status"],
                })

    available = [r for r in rows if r["status"] == "CONTRACTION_BOUND_AVAILABLE"]
    return {
        "status": "NON_FORMAL_DIRECTIONAL_CONTRACTION_DIAGNOSTIC",
        "scope": "deterministic 4x4 symmetric block family; rank-one nonnegative C; gL=1, gR=gmin=0.5",
        "theorem_domain": "strict q < 1/2 only",
        "q_values": list(q_values),
        "angles": list(angles),
        "record_count": len(rows),
        "all_row_bounds_hold": all(
            r["left_bound_holds"] is True and r["right_bound_holds"] is True
            for r in available
        ),
        "maximum_projector_disagreement": max(
            (r["projector_disagreement"] for r in available), default=None
        ),
        "maximum_fixed_point_residual": max(
            (r["fixed_point_residual"] for r in available), default=None
        ),
        "records": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    result = run_directional_contraction_sweep()
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({k: result[k] for k in (
        "status", "record_count", "all_row_bounds_hold",
        "maximum_projector_disagreement", "maximum_fixed_point_residual",
    )}, sort_keys=True))


if __name__ == "__main__":
    main()
