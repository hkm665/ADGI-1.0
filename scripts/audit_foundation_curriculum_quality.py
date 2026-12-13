#!/usr/bin/env python3
"""Audit authored foundation curricula for shallow or template-repeated content."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any


def audit_curriculum(data: dict[str, Any]) -> dict[str, Any]:
    lessons = data.get("lessons") if isinstance(data, dict) else None
    if not isinstance(lessons, list):
        return {"status": "failed", "lesson_count": 0, "issues": ["lessons must be an array"]}

    issues: list[dict[str, Any]] = []
    ids = [row.get("id") for row in lessons if isinstance(row, dict)]
    duplicate_ids = sorted(x for x, count in Counter(ids).items() if x and count > 1)
    if duplicate_ids:
        issues.append({"severity": "error", "code": "duplicate_lesson_ids", "items": duplicate_ids})

    explanations_equal = []
    missing_answers = []
    task_types = Counter()
    pitfalls = []
    domains = set()
    for row in lessons:
        if not isinstance(row, dict):
            issues.append({"severity": "error", "code": "lesson_not_object"})
            continue
        if row.get("domain"):
            domains.add(row["domain"])
        if row.get("concept") and row.get("explanation") == row.get("concept"):
            explanations_equal.append(row.get("id"))
        pitfall = row.get("pitfall")
        if isinstance(pitfall, str) and pitfall.strip():
            pitfalls.append(" ".join(pitfall.casefold().split()))
        practice = row.get("practice", [])
        practice_items = practice if isinstance(practice, list) else [practice]
        for item in practice_items:
            if not isinstance(item, dict):
                missing_answers.append(row.get("id"))
                continue
            task_types[item.get("task_type", "unspecified")] += 1
            if not isinstance(item.get("expected_answer"), str) or not item["expected_answer"].strip():
                missing_answers.append(row.get("id"))

    duplicate_pitfalls = sorted((text, count) for text, count in Counter(pitfalls).items() if count > 1)
    if missing_answers:
        issues.append({"severity": "error", "code": "practice_missing_expected_answer",
                       "count": len(missing_answers), "lesson_ids": missing_answers})
    if explanations_equal:
        issues.append({"severity": "warning", "code": "explanation_duplicates_concept",
                       "count": len(explanations_equal), "lesson_ids": explanations_equal})
    if duplicate_pitfalls:
        issues.append({"severity": "warning", "code": "repeated_pitfall_templates",
                       "unique_repeated_texts": len(duplicate_pitfalls),
                       "repeated_rows": sum(count for _, count in duplicate_pitfalls)})
    if len(task_types) < 3:
        issues.append({"severity": "warning", "code": "low_task_type_diversity",
                       "unique_task_types": len(task_types), "counts": dict(task_types)})
    if len(domains) < 15:
        issues.append({"severity": "warning", "code": "narrow_domain_coverage", "domains": len(domains)})

    errors = sum(issue["severity"] == "error" for issue in issues)
    warnings = sum(issue["severity"] == "warning" for issue in issues)
    return {
        "status": "failed" if errors else "needs_revision" if warnings else "passed",
        "lesson_count": len(lessons),
        "domain_count": len(domains),
        "practice_task_count": sum(task_types.values()),
        "practice_task_type_counts": dict(sorted(task_types.items())),
        "explanation_equal_concept_count": len(explanations_equal),
        "unique_pitfall_count": len(set(pitfalls)),
        "missing_expected_answer_count": len(missing_answers),
        "error_count": errors,
        "warning_count": warnings,
        "issues": issues,
        "claim_scope": "Editorial structure and repetition audit only; does not establish technical correctness or model learning.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit foundation curriculum content quality")
    parser.add_argument("curriculum", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = audit_curriculum(json.loads(args.curriculum.read_text(encoding="utf-8")))
    rendered = json.dumps(result, ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\\n", encoding="utf-8")
    print(rendered)
    raise SystemExit(result["status"] != "passed")


if __name__ == "__main__":
    main()
