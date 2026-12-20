"""Validate failed CT-EXP-018 runs without treating partial rows as evidence."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def validate(summary_path: Path, partial_rows_path: Path, failures_path: Path) -> dict:
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    failures = json.loads(failures_path.read_text(encoding="utf-8"))
    if summary.get("status") != "FAILED_INCOMPLETE_NO_COVERAGE_DECISION":
        raise ValueError("failed summary status is missing or unsafe")
    if summary.get("candidate_all_cell_coverage_gate_passes") is not None:
        raise ValueError("failed run must not publish a coverage gate")
    if summary.get("results") != {}:
        raise ValueError("failed run must not publish per-cell coverage results")
    if failures.get("status") != "FAILED_STOPPED_NO_COVERAGE_DECISION":
        raise ValueError("failure manifest status is invalid")
    if failures.get("failure_count") != 1 or not isinstance(failures.get("failure"), dict):
        raise ValueError("exactly one terminal failure record is required")
    failure = failures["failure"]
    for field in ("cell", "replicate", "data_seed", "exception_type", "message"):
        if field not in failure:
            raise ValueError(f"failure record missing {field}")
    if not isinstance(failure["replicate"], int) or failure["replicate"] < 0:
        raise ValueError("failure replicate index is invalid")
    if not str(failure["exception_type"]).strip() or not str(failure["message"]).strip():
        raise ValueError("failure exception details must be non-empty")

    lines = partial_rows_path.read_text(encoding="utf-8").splitlines() if partial_rows_path.exists() else []
    if any(not line.strip() for line in lines):
        raise ValueError("partial JSONL contains a blank record")
    partial = [json.loads(line) for line in lines]
    for index, row in enumerate(partial):
        if not isinstance(row, dict) or "cell" not in row or "replicate" not in row or "data_seed" not in row:
            raise ValueError(f"partial row {index} lacks its identity fields")
    if len(partial) != failures.get("partial_row_count"):
        raise ValueError("partial row count disagrees with failure manifest")
    if len(partial) != summary.get("raw_row_count"):
        raise ValueError("partial row count disagrees with failed summary")
    if failure.get("phase", "replicate") == "replicate" and any(
        row["cell"] == failure["cell"] and row["replicate"] >= failure["replicate"] for row in partial
    ):
        raise ValueError("partial rows include the failing or a later replicate")
    return {
        "status": "VALIDATED_FAILURE_ARTIFACT_NO_COVERAGE_DECISION",
        "formal": bool(failures.get("formal")),
        "partial_row_count": len(partial),
        "failure_cell": failure["cell"],
        "failure_replicate": failure["replicate"],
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
