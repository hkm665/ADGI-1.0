"""Near-boundary diagnostic for the Banach graph-contraction condition.

This deterministic sweep probes q -> 1/2 from below for the specific
symmetric block family documented in §71.22. It does not relax the theorem's
strict q < 1/2 condition or claim necessity.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from experiments.causal_transportability.cross_axis_graph_contraction_bound import (
    run_cross_axis_graph_contraction_sweep,
)


DEFAULT_Q_VALUES = (0.10, 0.25, 0.40, 0.45, 0.49, 0.499, 0.4999)


def run_contraction_boundary_sweep(q_values: tuple[float, ...] = DEFAULT_Q_VALUES) -> dict:
    if not q_values or any(q < 0.0 or q >= 0.5 or not math.isfinite(q) for q in q_values):
        raise ValueError("q_values must be non-empty, finite, and in [0, 1/2)")
    rows = []
    for q in q_values:
        result = run_cross_axis_graph_contraction_sweep(
            cross_coupling_levels=(0.0,),
            direct_left=0.0,
            direct_right=0.5 * q,
            left_gap=1.0,
            right_gap=0.5,
        )
        row = result["records"][0]
        rows.append({
            "requested_q": q,
            "realized_q": row["q"],
            "contraction_radius": row["contraction_radius"],
            "contraction_constant": row["contraction_constant"],
            "right_row_bound": row["right_row_leakage_bound"],
            "right_observed_leakage": row["right_observed_coordinate_leakage"],
            "right_bound_holds": row["right_bound_holds"],
            "fixed_point_iterations": row["fixed_point_iterations"],
            "fixed_point_residual": row["fixed_point_residual"],
            "projector_disagreement": row["graph_vs_matched_projector_operator_distance"],
            "status": row["status"],
        })
    available = [row for row in rows if row["status"] == "CONTRACTION_BOUND_AVAILABLE"]
    return {
        "status": "NON_FORMAL_CONTRACTION_BOUNDARY_DIAGNOSTIC",
        "scope": "deterministic 4x4 symmetric block family; right external gap is the minimum gap",
        "theorem_domain": "strict q < 1/2 only",
        "q_values": list(q_values),
        "record_count": len(rows),
        "all_bounds_hold": all(row["right_bound_holds"] for row in available),
        "radius_monotone_non_decreasing": all(
            a["contraction_radius"] <= b["contraction_radius"] + 1e-14
            for a, b in zip(available, available[1:])
        ),
        "contraction_constant_monotone_non_decreasing": all(
            a["contraction_constant"] <= b["contraction_constant"] + 1e-14
            for a, b in zip(available, available[1:])
        ),
        "maximum_projector_disagreement": max(
            (row["projector_disagreement"] for row in available), default=None
        ),
        "records": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    result = run_contraction_boundary_sweep()
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({key: result[key] for key in (
        "status", "record_count", "all_bounds_hold",
        "radius_monotone_non_decreasing",
        "contraction_constant_monotone_non_decreasing",
        "maximum_projector_disagreement",
    )}, sort_keys=True))


if __name__ == "__main__":
    main()
