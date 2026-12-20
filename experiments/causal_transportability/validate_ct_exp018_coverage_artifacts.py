"""Independent integrity checks for CT-EXP-018 coverage artifacts."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

EXPECTED_CELLS = (
    "moderate|ell=1", "moderate|ell=2",
    "severe|ell=1", "severe|ell=2",
    "severe_small_source|ell=1", "severe_small_source|ell=2",
)
BETA = 0.20


def validate(summary_path: Path, rows_path: Path) -> dict:
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    rows = [json.loads(line) for line in rows_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    reps = int(summary["replicates_per_cell"])
    expected = reps * len(EXPECTED_CELLS)
    if tuple(summary["expected_cells"]) != EXPECTED_CELLS:
        raise ValueError("unexpected cell list or ordering")
    if len(rows) != expected or summary["raw_row_count"] != expected:
        raise ValueError(f"row count mismatch: expected {expected}, found {len(rows)}")
    keys = [(row["cell"], row["replicate"]) for row in rows]
    if len(set(keys)) != expected:
        raise ValueError("duplicate (cell, replicate) key")
    by_cell = {cell: [] for cell in EXPECTED_CELLS}
    for row in rows:
        if row["cell"] not in by_cell:
            raise ValueError(f"unexpected cell: {row['cell']}")
        by_cell[row["cell"]].append(row)
        numeric_keys = (
            "population_mmd", "mcdiarmid_mmd_upper", "candidate_mmd_upper",
            "mcdiarmid_target_width", "candidate_target_width",
            "paired_width_difference", "weighted_empirical_mmd",
            "candidate_source_radius", "candidate_target_radius",
        )
        if not all(np.isfinite(float(row[k])) for k in numeric_keys):
            raise ValueError(f"non-finite numeric field at {row['cell']} replicate {row['replicate']}")
        if row["candidate_source_radius"] < 0 or row["candidate_target_radius"] < 0:
            raise ValueError("negative confidence radius")
        if abs(row["paired_width_difference"] -
               (row["candidate_target_width"] - row["mcdiarmid_target_width"])) > 1e-10:
            raise ValueError("paired width arithmetic mismatch")
        expected_width_delta = 2.0 * BETA * (
            row["candidate_mmd_upper"] - row["mcdiarmid_mmd_upper"]
        )
        if abs(row["paired_width_difference"] - expected_width_delta) > 1e-9:
            raise ValueError("target-width delta does not match shared source interval and MMD expansion")
        if row["mcdiarmid_target_width"] <= 0 or row["candidate_target_width"] <= 0:
            raise ValueError("non-positive target interval width")
    for cell, cell_rows in by_cell.items():
        ids = sorted(row["replicate"] for row in cell_rows)
        if ids != list(range(reps)):
            raise ValueError(f"replicate ID coverage mismatch for {cell}")
    return {
        "status": "VALIDATED_COMPLETE",
        "raw_row_count": len(rows),
        "cell_count": len(by_cell),
        "replicates_per_cell": reps,
        "unique_keys": len(set(keys)),
        "formal": bool(summary["formal"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--rows", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = validate(args.summary, args.rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\\n", encoding="utf-8")
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
