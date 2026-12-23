"""Quality audit for ADGI authored engineering scenario batches.

The audit measures corpus structure and diversity. It does not certify truth,
grant reuse rights, or replace expert review and executable verification.
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any


def _norm(value: Any) -> str:
    return " ".join(str(value or "").casefold().split())


def _jaccard(left: str, right: str) -> float:
    def grams(text: str) -> set[str]:
        text = _norm(text)
        if len(text) < 3:
            return {text} if text else set()
        return {text[i:i + 3] for i in range(len(text) - 2)}
    a, b = grams(left), grams(right)
    return len(a & b) / len(a | b) if a and b else 0.0


def audit_scenario_corpus(dataset: dict[str, Any], *, near_duplicate_threshold: float = 0.92) -> dict[str, Any]:
    if not isinstance(dataset, dict) or not isinstance(dataset.get("records"), list):
        raise ValueError("dataset must contain a records array")
    if not 0.5 <= near_duplicate_threshold <= 1.0:
        raise ValueError("near_duplicate_threshold must be in [0.5, 1.0]")

    records = dataset["records"]
    issues: list[dict[str, Any]] = []
    ids: set[str] = set()
    exact_fields = ("scenario", "context", "task.prompt", "expected_solution")
    values: dict[str, list[tuple[str, str]]] = {field: [] for field in exact_fields}
    domain_counts: Counter[str] = Counter()
    task_counts: Counter[str] = Counter()
    difficulty_counts: Counter[str] = Counter()
    review_counts: Counter[str] = Counter()
    verification_counts: Counter[str] = Counter()
    acceptance_counts: Counter[str] = Counter()
    pitfall_counts: Counter[str] = Counter()
    malformed = 0

    def get(row: dict[str, Any], path: str) -> Any:
        current: Any = row
        for key in path.split("."):
            current = current.get(key) if isinstance(current, dict) else None
        return current

    for index, row in enumerate(records):
        if not isinstance(row, dict):
            malformed += 1
            issues.append({"severity": "error", "code": "record_not_object", "index": index})
            continue
        rid = row.get("id")
        if not isinstance(rid, str) or not rid.strip() or rid in ids:
            malformed += 1
            issues.append({"severity": "error", "code": "missing_or_duplicate_id", "index": index})
        else:
            ids.add(rid)
        for field in ("domain", "scenario", "context", "expected_solution", "difficulty"):
            if not isinstance(row.get(field), str) or not row[field].strip():
                malformed += 1
                issues.append({"severity": "error", "code": "missing_" + field, "id": rid})
        task = row.get("task")
        verification = row.get("verification")
        provenance = row.get("provenance")
        if not isinstance(task, dict) or not isinstance(task.get("prompt"), str) or not task.get("prompt", "").strip():
            malformed += 1
            issues.append({"severity": "error", "code": "invalid_task_prompt", "id": rid})
        if not isinstance(verification, dict) or not isinstance(verification.get("method"), str) or not verification.get("method", "").strip():
            malformed += 1
            issues.append({"severity": "error", "code": "missing_verification_method", "id": rid})
        if not isinstance(provenance, dict):
            malformed += 1
            issues.append({"severity": "error", "code": "missing_provenance", "id": rid})
        domain_counts[str(row.get("domain", "UNKNOWN"))] += 1
        task_counts[str(get(row, "task.type") or "UNKNOWN")] += 1
        difficulty_counts[str(row.get("difficulty", "UNKNOWN"))] += 1
        review_counts[str(get(row, "provenance.review_status") or "UNKNOWN")] += 1
        verification_counts[str(get(row, "verification.status") or "not_run")] += 1
        acceptance = _norm(get(row, "verification.acceptance"))
        if acceptance:
            acceptance_counts[acceptance] += 1
        # Accept the legacy singular string or canonical plural list.
        # Missing or malformed values are errors, never silently counted as zero.
        if "pitfalls" in row:
            pitfalls = row["pitfalls"]
            if not isinstance(pitfalls, list) or not pitfalls or any(
                not isinstance(item, str) or not item.strip() for item in pitfalls
            ):
                malformed += 1
                issues.append({"severity": "error", "code": "invalid_pitfalls_field", "id": rid})
                pitfall_values = []
            else:
                pitfall_values = pitfalls
        elif "pitfall" in row:
            legacy = row["pitfall"]
            if isinstance(legacy, str) and legacy.strip():
                pitfall_values = [legacy]
            else:
                malformed += 1
                issues.append({"severity": "error", "code": "invalid_pitfall_field", "id": rid})
                pitfall_values = []
        else:
            malformed += 1
            issues.append({"severity": "error", "code": "missing_pitfall_or_pitfalls", "id": rid})
            pitfall_values = []
        for pitfall in pitfall_values:
            pitfall_counts[_norm(pitfall)] += 1
        for field in exact_fields:
            value = _norm(get(row, field))
            if value:
                values[field].append((str(rid), value))

    duplicate_counts: dict[str, int] = {}
    near_duplicate_pairs: list[dict[str, str]] = []
    for field, pairs in values.items():
        seen: dict[str, str] = {}
        duplicate_count = 0
        for rid, value in pairs:
            if value in seen:
                duplicate_count += 1
                issues.append({"severity": "error", "code": "duplicate_" + field.replace(".", "_"),
                               "id": rid, "duplicate_of": seen[value]})
            else:
                seen[value] = rid
        duplicate_counts[field] = duplicate_count

    # Compare prompt/solution pairs only; scenario/context similarity is expected
    # to be higher when records share a domain, so those fields are exact-only.
    prompt_pairs = values["task.prompt"]
    for i, (left_id, left) in enumerate(prompt_pairs):
        for right_id, right in prompt_pairs[i + 1:]:
            score = _jaccard(left, right)
            if score >= near_duplicate_threshold and left != right:
                near_duplicate_pairs.append({"left": left_id, "right": right_id})
    if near_duplicate_pairs:
        issues.append({"severity": "warning", "code": "near_duplicate_prompts",
                       "count": len(near_duplicate_pairs), "pairs": near_duplicate_pairs[:50]})

    total = len(records)
    repeated_acceptance = max(acceptance_counts.values(), default=0)
    repeated_pitfall = max(pitfall_counts.values(), default=0)
    if repeated_pitfall > 1:
        issues.append({"severity": "warning", "code": "repeated_pitfall_text",
                       "dominant_count": repeated_pitfall,
                       "unique_pitfall_count": len(pitfall_counts)})
    if total and repeated_acceptance / total >= 0.5:
        issues.append({"severity": "warning", "code": "boilerplate_acceptance_text",
                       "dominant_count": repeated_acceptance, "total": total})
    if total and len(difficulty_counts) < 3:
        issues.append({"severity": "warning", "code": "difficulty_ladder_too_narrow",
                       "distinct_levels": len(difficulty_counts)})
    if total and len(task_counts) < 3:
        issues.append({"severity": "warning", "code": "task_type_diversity_too_low",
                       "distinct_task_types": len(task_counts)})
    if any(key != "approved" for key in review_counts):
        issues.append({"severity": "info", "code": "expert_review_pending",
                       "counts": dict(sorted(review_counts.items()))})
    if any(key != "passed" for key in verification_counts):
        issues.append({"severity": "info", "code": "independent_verification_pending",
                       "counts": dict(sorted(verification_counts.items()))})

    errors = sum(1 for issue in issues if issue["severity"] == "error")
    warnings = sum(1 for issue in issues if issue["severity"] == "warning")
    pending_review = any(issue["code"] == "expert_review_pending" for issue in issues)
    pending_verification = any(issue["code"] == "independent_verification_pending" for issue in issues)
    status = "failed" if errors else "needs_revision" if warnings else "pending_review_or_verification" if pending_review or pending_verification else "passed"
    return {
        "status": status,
        "record_count": total,
        "unique_id_count": len(ids),
        "domain_counts": dict(sorted(domain_counts.items())),
        "task_type_counts": dict(sorted(task_counts.items())),
        "difficulty_counts": dict(sorted(difficulty_counts.items())),
        "review_status_counts": dict(sorted(review_counts.items())),
        "verification_status_counts": dict(sorted(verification_counts.items())),
        "exact_duplicate_counts": duplicate_counts,
        "dominant_acceptance_count": repeated_acceptance,
        "unique_pitfall_count": len(pitfall_counts),
        "pitfall_occurrence_count": sum(pitfall_counts.values()),
        "dominant_pitfall_count": repeated_pitfall,
        "near_duplicate_prompt_pair_count": len(near_duplicate_pairs),
        "error_count": errors,
        "warning_count": warnings,
        "issues": issues,
        "assurance": "Corpus structure and diversity audit only. No answer-truth, license, model-training, or mastery certification.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit an ADGI engineering scenario corpus")
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = audit_scenario_corpus(json.loads(args.dataset.read_text(encoding="utf-8")))
    rendered = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
