"""Strictly validate failed CT-EXP-018 runs without treating partial rows as evidence."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

EXPECTED_CELLS = (
    "moderate|ell=1", "moderate|ell=2",
    "severe|ell=1", "severe|ell=2",
    "severe_small_source|ell=1", "severe_small_source|ell=2",
)


def expected_seed(root_seed: int, cell: str, replicate: int) -> int:
    try:
        cell_index = EXPECTED_CELLS.index(cell)
    except ValueError as exc:
        raise ValueError(f"unknown preregistered cell: {cell}") from exc
    scenario_index, bandwidth_index = divmod(cell_index, 2)
    ell = (1, 2)[bandwidth_index]
    return int(root_seed) + scenario_index * 1_000_000 + ell * 1000 * 10_000 + replicate


def validate(summary_path: Path, partial_rows_path: Path, failures_path: Path) -> dict:
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    failures = json.loads(failures_path.read_text(encoding="utf-8"))
    if summary.get("status") != "FAILED_INCOMPLETE_NO_COVERAGE_DECISION":
        raise ValueError("failed summary status is missing or unsafe")
    if summary.get("candidate_all_cell_coverage_gate_passes") is not None or summary.get("results") != {}:
        raise ValueError("failed run must not publish coverage decisions or per-cell results")
    if failures.get("status") != "FAILED_STOPPED_NO_COVERAGE_DECISION":
        raise ValueError("failure manifest status is invalid")
    if failures.get("failure_count") != 1 or not isinstance(failures.get("failure"), dict):
        raise ValueError("exactly one terminal failure record is required")
    if failures.get("root_seed") != summary.get("root_seed"):
        raise ValueError("failure and summary root seeds disagree")
    if failures.get("replicates_per_cell_requested") != summary.get("replicates_per_cell"):
        raise ValueError("failure and summary replicate counts disagree")
    if failures.get("subsample_per_domain") != summary.get("subsample_per_domain"):
        raise ValueError("failure and summary subsample caps disagree")

    failure = failures["failure"]
    phase = failure.get("phase")
    if not isinstance(phase, str) or phase not in {"preflight", "replicate", "runner_summary"}:
        raise ValueError(f"unknown failure phase: {phase!r}")
    if not str(failure.get("exception_type", "")).strip() or not str(failure.get("message", "")).strip():
        raise ValueError("failure exception details must be non-empty")
    if phase == "replicate":
        for field in ("replicate", "data_seed"):
            if not isinstance(failure.get(field), int) or isinstance(failure.get(field), bool):
                raise ValueError(f"replicate failure {field} must be an integer")
    if failure.get("traceback") is not None and not isinstance(failure["traceback"], str):
        raise ValueError("failure traceback must be a string when present")

    lines = partial_rows_path.read_text(encoding="utf-8").splitlines() if partial_rows_path.exists() else []
    if any(not line.strip() for line in lines):
        raise ValueError("partial JSONL contains a blank record")
    partial = [json.loads(line) for line in lines]
    root_seed = int(summary["root_seed"])
    reps = int(summary["replicates_per_cell"])
    expected_prefix = [(cell, rep) for cell in EXPECTED_CELLS for rep in range(reps)]
    observed_keys = []
    for index, row in enumerate(partial):
        if not isinstance(row, dict) or not {"cell", "replicate", "data_seed"} <= row.keys():
            raise ValueError(f"partial row {index} lacks its identity fields")
        cell, replicate = row["cell"], row["replicate"]
        if cell not in EXPECTED_CELLS or not isinstance(replicate, int) or isinstance(replicate, bool):
            raise ValueError(f"partial row {index} has an invalid cell or replicate ID")
        if not 0 <= replicate < reps:
            raise ValueError(f"partial row {index} replicate ID is outside the requested range")
        if row["data_seed"] != expected_seed(root_seed, cell, replicate):
            raise ValueError(f"partial row {index} has a seed/cell mapping mismatch")
        observed_keys.append((cell, replicate))
    if observed_keys != expected_prefix[:len(observed_keys)]:
        raise ValueError("partial rows contain duplicate, out-of-order, skipped, or cross-cell records")
    if len(partial) != failures.get("partial_row_count") or len(partial) != summary.get("raw_row_count"):
        raise ValueError("partial row counts disagree across artifacts")

    if phase == "preflight":
        if partial or any(failure.get(k) is not None for k in ("cell", "replicate", "data_seed")):
            raise ValueError("preflight failure must precede all replicate records")
    elif phase == "replicate":
        next_index = len(partial)
        if next_index >= len(expected_prefix):
            raise ValueError("replicate failure cannot follow a complete set of rows")
        expected_cell, expected_replicate = expected_prefix[next_index]
        if (failure.get("cell"), failure.get("replicate")) != (expected_cell, expected_replicate):
            raise ValueError("failure position is not the next expected replicate after the partial prefix")
        if failure.get("data_seed") != expected_seed(root_seed, expected_cell, expected_replicate):
            raise ValueError("failure seed does not match the next expected replicate")
    elif len(partial) != len(expected_prefix):
        raise ValueError("runner-summary failure must preserve all completed replicate rows")

    return {
        "status": "VALIDATED_FAILURE_ARTIFACT_NO_COVERAGE_DECISION",
        "formal": bool(failures.get("formal")),
        "phase": phase,
        "partial_row_count": len(partial),
        "failure_cell": failure.get("cell"),
        "failure_replicate": failure.get("replicate"),
        "exception_type": failure["exception_type"],
        "coverage_decision": None,
        "resume_or_retry_performed": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--partial-rows", type=Path, required=True)
    parser.add_argument("--failures", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = validate(args.summary, args.partial_rows, args.failures)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\\n", encoding="utf-8")
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
