"""Build a non-authoritative expert review and verification queue.

The queue preserves authored source records and adds empty reviewer/evidence fields.
It never approves, verifies, edits, or marks a record eligible for training.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


def _draft_case_specific_criteria(row: dict[str, Any]) -> dict[str, Any]:
    """Derive a reviewable checklist from this case's own authored evidence.

    This is a drafting aid, not a correctness judgement. Missing source elements
    stay explicit; no reviewer decision or verification result is inferred.
    """
    task = row.get("task") if isinstance(row.get("task"), dict) else {}
    verification = row.get("verification") if isinstance(row.get("verification"), dict) else {}
    method = verification.get("method")
    expected = row.get("expected_solution")
    failures = row.get("failure_modes", row.get("pitfalls", row.get("pitfall")))
    checks = []
    if isinstance(method, str) and method.strip():
        checks.append({
            "check": "execute_proposed_method",
            "observable": f"Run this case's proposed verification method: {method.strip()}",
        })
    else:
        checks.append({
            "check": "verification_method_missing",
            "observable": "A domain expert must specify an executable verification method before this case can be verified.",
        })
    if isinstance(expected, str) and expected.strip():
        checks.append({
            "check": "solution_behavior",
            "observable": f"Observed behavior must support the case's expected solution: {expected.strip()}",
        })
    else:
        checks.append({
            "check": "expected_solution_missing",
            "observable": "A domain expert must supply and review an expected solution.",
        })
    if isinstance(failures, str) and failures.strip():
        failure_items = [failures.strip()]
    elif isinstance(failures, list):
        failure_items = [item.strip() for item in failures if isinstance(item, str) and item.strip()]
    else:
        failure_items = []
    if failure_items:
        checks.append({
            "check": "failure_mode_coverage",
            "observable": "The verification must detect or explicitly rule out these case-specific failure modes: "
            + " | ".join(failure_items),
        })
    else:
        checks.append({
            "check": "failure_modes_missing",
            "observable": "A domain expert must define relevant negative cases and failure modes.",
        })
    checks.append({
        "check": "reproducible_evidence",
        "observable": "Record environment, tool versions, exact input/fixture, command, observed output, and evidence SHA-256; model self-evaluation alone is insufficient.",
    })
    return {
        "status": "machine_drafted_pending_expert_review",
        "task_prompt_basis": task.get("prompt"),
        "criteria": checks,
        "review_warning": "Drafted from authored fields only. An expert must correct and approve these criteria; they are not verification evidence or training approval.",
    }


def build_review_queue(dataset: dict[str, Any]) -> dict[str, Any]:
    records = dataset.get("records") if isinstance(dataset, dict) else None
    if not isinstance(records, list):
        raise ValueError("dataset must contain a records array")
    queue = []
    seen: set[str] = set()
    for row in records:
        if not isinstance(row, dict):
            raise ValueError("every record must be an object")
        rid = row.get("id")
        if not isinstance(rid, str) or not rid.strip() or rid in seen:
            raise ValueError("every record must have a unique non-empty id")
        seen.add(rid)
        verification = row.get("verification") if isinstance(row.get("verification"), dict) else {}
        provenance = row.get("provenance") if isinstance(row.get("provenance"), dict) else {}
        task = row.get("task") if isinstance(row.get("task"), dict) else {}
        queue.append({
            "id": rid,
            "domain": row.get("domain"),
            "scenario": row.get("scenario"),
            "context": row.get("context"),
            "task_type": task.get("type"),
            "task_prompt": task.get("prompt"),
            "expected_solution": row.get("expected_solution"),
            "failure_modes": row.get("failure_modes", row.get("pitfalls", row.get("pitfall"))),
            "verification_method_proposed": verification.get("method"),
            "acceptance_criteria_current": verification.get("acceptance"),
            "acceptance_criteria_draft": _draft_case_specific_criteria(row),
            "current_difficulty": row.get("difficulty"),
            "current_expert_review_status": provenance.get("review_status", "unknown"),
            "current_verification_status": verification.get("status", "not_run"),
            "review": {
                "decision": "pending",
                "reviewer": None,
                "reviewed_at": None,
                "technical_corrections": [],
                "case_specific_acceptance_criteria": None,
                "review_reference": None,
            },
            "independent_verification": {
                "status": "not_run",
                "validator": None,
                "environment": None,
                "tool_versions": {},
                "input_fixture_ref": None,
                "execution_command": None,
                "observed_output_ref": None,
                "evidence_sha256": None,
                "notes": None,
            },
            "training_eligibility": "not_approved",
        })
    return {
        "schema_version": "adgi.foundation.scenario_review_queue.v1",
        "source_dataset": dataset.get("dataset"),
        "source_version": dataset.get("version"),
        "source_record_count": len(records),
        "queue_record_count": len(queue),
        "records": queue,
        "policy": {
            "source_records_modified": False,
            "review_decisions_inferred": False,
            "verification_results_inferred": False,
            "training_eligibility_granted": False,
            "machine_drafted_criteria_are_approved": False,
            "required_before_training": [
                "documented_domain_expert_approval",
                "case_specific_observable_acceptance_criteria",
                "independent_reproducible_verification",
                "approved_corpus_rights_manifest",
                "split_and_leakage_review",
            ],
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build an ADGI scenario review queue")
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source_bytes = args.dataset.read_bytes()
    queue = build_review_queue(json.loads(source_bytes))
    queue["source_sha256"] = hashlib.sha256(source_bytes).hexdigest()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(queue, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "queue_record_count": queue["queue_record_count"],
        "source_sha256": queue["source_sha256"],
        "all_reviews_pending": all(x["review"]["decision"] == "pending" for x in queue["records"]),
        "all_verifications_not_run": all(x["independent_verification"]["status"] == "not_run" for x in queue["records"]),
        "all_training_ineligible": all(x["training_eligibility"] == "not_approved" for x in queue["records"]),
        "all_criteria_drafts_unapproved": all(x["acceptance_criteria_draft"]["status"] == "machine_drafted_pending_expert_review" for x in queue["records"]),
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
