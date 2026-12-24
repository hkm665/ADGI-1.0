"""Create an evidence-linked, human-only remediation queue for corpus quality warnings.

This tool identifies affected records; it does not rewrite, relabel, or approve them.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


def build_remediation_queue(dataset: dict[str, Any]) -> dict[str, Any]:
    records = dataset.get("records") if isinstance(dataset, dict) else None
    if not isinstance(records, list):
        raise ValueError("dataset must contain a records array")
    ids: set[str] = set()
    acceptance_groups: dict[str, list[str]] = defaultdict(list)
    task_counts: Counter[str] = Counter()
    difficulty_counts: Counter[str] = Counter()
    for row in records:
        if not isinstance(row, dict):
            raise ValueError("every record must be an object")
        rid = row.get("id")
        if not isinstance(rid, str) or not rid.strip() or rid in ids:
            raise ValueError("record IDs must be unique non-empty strings")
        ids.add(rid)
        verification = row.get("verification") if isinstance(row.get("verification"), dict) else {}
        acceptance = " ".join(str(verification.get("acceptance") or "").casefold().split())
        if acceptance:
            acceptance_groups[acceptance].append(rid)
        task = row.get("task") if isinstance(row.get("task"), dict) else {}
        task_counts[str(task.get("type") or "UNKNOWN")] += 1
        difficulty_counts[str(row.get("difficulty") or "UNKNOWN")] += 1

    dominant_acceptance = max((len(v) for v in acceptance_groups.values()), default=0)
    acceptance_ids = sorted({
        rid for group in acceptance_groups.values()
        if len(group) > 1 and len(group) == dominant_acceptance
        for rid in group
    })
    single_task_type = len(task_counts) < 3
    narrow_difficulty = len(difficulty_counts) < 3
    items = []
    for row in records:
        rid = row["id"]
        actions = []
        verification = row.get("verification") if isinstance(row.get("verification"), dict) else {}
        acceptance = " ".join(str(verification.get("acceptance") or "").casefold().split())
        if rid in acceptance_ids:
            actions.append({
                "field": "verification.acceptance",
                "issue": "dominant_repeated_acceptance_text",
                "required_human_action": "Replace the generic acceptance text with case-specific observable assertions, boundary conditions, and pass/fail thresholds. Do not copy the same criterion across unrelated cases.",
            })
        if single_task_type:
            actions.append({
                "field": "task.type",
                "issue": "task_type_diversity_too_low",
                "required_human_action": "An expert should decide whether this case supports genuinely different task operations (for example diagnosis, implementation, counterexample, or transfer). Add only meaningful variants with distinct answer and verification requirements; do not relabel for quota.",
            })
        if narrow_difficulty:
            actions.append({
                "field": "difficulty",
                "issue": "difficulty_ladder_too_narrow",
                "required_human_action": "An expert should assess prerequisites, reasoning depth, ambiguity, transfer distance, and execution burden against a documented rubric. Do not infer or automatically change the level.",
            })
        items.append({
            "id": rid,
            "source_record_sha256": hashlib.sha256(
                json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
            ).hexdigest(),
            "remediation_status": "pending_expert_action" if actions else "no_structural_remediation_flag",
            "actions": actions,
            "reviewer": None,
            "review_reference": None,
            "training_eligibility": "not_approved",
        })
    return {
        "schema_version": "adgi.foundation.remediation_queue.v1",
        "source_dataset": dataset.get("dataset"),
        "source_version": dataset.get("version"),
        "record_count": len(records),
        "task_type_counts": dict(sorted(task_counts.items())),
        "difficulty_counts": dict(sorted(difficulty_counts.items())),
        "dominant_acceptance_group_count": dominant_acceptance,
        "acceptance_group_count": len(acceptance_groups),
        "remediation_item_count": sum(x["remediation_status"] == "pending_expert_action" for x in items),
        "records": items,
        "policy": {
            "source_records_modified": False,
            "expert_decisions_inferred": False,
            "difficulty_labels_changed": False,
            "task_variants_generated": False,
            "training_eligibility_granted": False,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a human-only corpus remediation queue")
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    raw = args.dataset.read_bytes()
    result = build_remediation_queue(json.loads(raw))
    result["source_sha256"] = hashlib.sha256(raw).hexdigest()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "record_count": result["record_count"],
        "remediation_item_count": result["remediation_item_count"],
        "source_sha256": result["source_sha256"],
        "all_training_ineligible": all(x["training_eligibility"] == "not_approved" for x in result["records"]),
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
