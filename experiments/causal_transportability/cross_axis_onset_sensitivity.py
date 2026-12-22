"""Parameter sensitivity of cross-axis side-envelope violation onsets."""
from __future__ import annotations

import math

from experiments.causal_transportability.cross_axis_coupling_sweep import run_cross_axis_coupling_sweep

DEFAULT_CASES = (
    {"name": "gap_ratio_2_direct_ratio_004", "direct_coupling": 0.02, "left_gap": 1.0, "right_gap": 0.5},
    {"name": "gap_ratio_15_direct_ratio_004", "direct_coupling": 0.02, "left_gap": 0.75, "right_gap": 0.5},
    {"name": "gap_ratio_3_direct_ratio_004", "direct_coupling": 0.02, "left_gap": 1.5, "right_gap": 0.5},
    {"name": "direct_ratio_002", "direct_coupling": 0.01, "left_gap": 1.0, "right_gap": 0.5},
    {"name": "direct_ratio_008", "direct_coupling": 0.04, "left_gap": 1.0, "right_gap": 0.5},
)


def _first_sampled_exceedance(rows, side):
    flag = f"{side}_coordinate_leakage_exceeds_naive_side_bound"
    index = next((i for i, row in enumerate(rows) if row[flag] is True), None)
    if index is None:
        return {
            "status": "NO_VIOLATION_WITHIN_GRID",
            "last_nonviolating_cross_coupling": rows[-1]["cross_coupling"],
            "first_violating_cross_coupling": None,
            "grid_localized_interval": None,
        }
    row = rows[index]
    previous = rows[index - 1] if index else None
    return {
        "status": "FIRST_SAMPLED_EXCEEDANCE",
        "last_nonviolating_cross_coupling": None if previous is None else previous["cross_coupling"],
        "first_violating_cross_coupling": row["cross_coupling"],
        "grid_localized_interval": None if previous is None else [previous["cross_coupling"], row["cross_coupling"]],
        "previous_coordinate_leakage": None if previous is None else previous[f"{side}_coordinate_leakage"],
        "first_violating_coordinate_leakage": row[f"{side}_coordinate_leakage"],
        "side_envelope": row[f"{side}_naive_side_bound"],
        "first_sample_index": index,
    }


def run_cross_axis_onset_sensitivity(cases=DEFAULT_CASES, cross_coupling_max=0.025, grid_step=0.00025):
    """Report first sampled side-envelope exceedances over a fixed finite grid."""
    if not cases:
        raise ValueError("at least one sensitivity case is required")
    if not math.isfinite(cross_coupling_max) or cross_coupling_max <= 0:
        raise ValueError("cross_coupling_max must be finite and positive")
    if not math.isfinite(grid_step) or grid_step <= 0:
        raise ValueError("grid_step must be finite and positive")
    steps = cross_coupling_max / grid_step
    if not math.isclose(steps, round(steps), rel_tol=0.0, abs_tol=1e-9):
        raise ValueError("cross_coupling_max must be an integer multiple of grid_step")
    names = [case.get("name") for case in cases]
    if any(not isinstance(name, str) or not name.strip() for name in names) or len(set(names)) != len(names):
        raise ValueError("case names must be non-empty and unique")
    levels = tuple(i * grid_step for i in range(round(steps) + 1))
    records = []
    for case in cases:
        if any(key not in case for key in ("direct_coupling", "left_gap", "right_gap")):
            raise ValueError("each case requires direct_coupling, left_gap, and right_gap")
        direct, left, right = (float(case[k]) for k in ("direct_coupling", "left_gap", "right_gap"))
        result = run_cross_axis_coupling_sweep(
            direct_coupling=direct, cross_coupling_levels=levels,
            left_gap=left, right_gap=right,
        )
        rows = result["records"]
        records.append({
            "case_name": case["name"],
            "direct_coupling": direct,
            "left_gap": left,
            "right_gap": right,
            "direct_to_min_gap_ratio": direct / min(left, right),
            "left_gap_to_right_gap_ratio": left / right,
            "grid_step": grid_step,
            "grid_max": cross_coupling_max,
            "record_count": len(rows),
            "left_onset": _first_sampled_exceedance(rows, "left"),
            "right_onset": _first_sampled_exceedance(rows, "right"),
            "all_rows_spd": all(row["accepted_as_spd"] for row in rows),
            "global_bound_available_all_rows": all(row["global_min_gap_bound_available"] for row in rows),
            "global_bound_covers_both_coordinate_leakages_all_rows": all(
                row["global_min_gap_bound_available"]
                and row["left_coordinate_leakage"] <= row["global_min_gap_sine_bound"] + 1e-12
                and row["right_coordinate_leakage"] <= row["global_min_gap_sine_bound"] + 1e-12
                for row in rows
            ),
        })
    return {
        "status": "NON_FORMAL_CROSS_AXIS_ONSET_PARAMETER_SENSITIVITY",
        "grid_step": grid_step, "grid_max": cross_coupling_max,
        "case_count": len(records), "records": records,
        "interpretation": (
            "Onsets are first sampled exceedances on this finite grid, not continuous critical values. "
            "No violation means none was sampled up to grid_max. This study does not establish a general theorem."
        ),
    }
