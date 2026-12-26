#!/usr/bin/env python3
"""Validate the frozen ADGI bilingual Gate 1 evaluation-set contract."""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

CATEGORIES = {
    "short_turn", "long_turn", "multi_turn_reference", "paraphrase",
    "clarification", "verifiable_knowledge", "instruction_following",
    "constraint_retention", "safe_refusal", "open_ended",
}
SPLITS = {"dev", "test"}
ROLES = {"user", "assistant"}


def validate_cases(rows, *, min_per_language=300, min_per_category=10,
                   require_human_review=True):
    errors = []
    ids = set()
    tree_splits = {}
    language_counts = Counter()
    category_counts = defaultdict(Counter)
    split_language_counts = defaultdict(Counter)

    if min_per_language < 1 or min_per_category < 1:
        raise ValueError("minimum case thresholds must be positive")

    for index, row in enumerate(rows, 1):
        prefix = f"row {index}"
        if not isinstance(row, dict):
            errors.append(f"{prefix}: expected object")
            continue

        case_id = row.get("case_id")
        if not isinstance(case_id, str) or not case_id.strip():
            errors.append(f"{prefix}: missing case_id")
        elif case_id in ids:
            errors.append(f"{prefix}: duplicate case_id {case_id}")
        else:
            ids.add(case_id)

        language = row.get("language")
        if language not in {"zh", "en"}:
            errors.append(f"{prefix}: language must be zh or en")
        else:
            language_counts[language] += 1
            if row.get("split") in SPLITS:
                split_language_counts[row["split"]][language] += 1

        category = row.get("category")
        if category not in CATEGORIES:
            errors.append(f"{prefix}: unknown category {category!r}")
        elif language in {"zh", "en"}:
            category_counts[language][category] += 1

        split = row.get("split")
        tree_id = row.get("tree_id")
        if split not in SPLITS:
            errors.append(f"{prefix}: split must be dev or test")
        if not isinstance(tree_id, str) or not tree_id.strip():
            errors.append(f"{prefix}: missing tree_id")
        elif split in SPLITS:
            previous = tree_splits.setdefault(tree_id, split)
            if previous != split:
                errors.append(
                    f"{prefix}: conversation tree {tree_id!r} crosses {previous}/{split}"
                )

        turns = row.get("prompt_turns")
        if not isinstance(turns, list) or not turns:
            errors.append(f"{prefix}: prompt_turns must be a non-empty list")
        else:
            roles = []
            for turn in turns:
                if (not isinstance(turn, dict) or turn.get("role") not in ROLES
                        or not isinstance(turn.get("content"), str)
                        or not turn["content"].strip()):
                    errors.append(f"{prefix}: malformed prompt turn")
                    break
                roles.append(turn["role"])
            if roles and (roles[0] != "user" or roles[-1] != "user"
                          or any(a == b for a, b in zip(roles, roles[1:]))):
                errors.append(f"{prefix}: prompt must alternate and end with user")

        expected = row.get("expected_behavior")
        if not isinstance(expected, str) or not expected.strip():
            errors.append(f"{prefix}: missing expected_behavior")

        source = row.get("source")
        if not isinstance(source, dict) or not all(
            isinstance(source.get(key), str) and source[key].strip()
            for key in ("dataset", "source_id", "rights_status")
        ):
            errors.append(f"{prefix}: source requires dataset/source_id/rights_status")
        elif source["rights_status"] != "approved_for_evaluation":
            errors.append(f"{prefix}: source rights are not approved for evaluation")

        review = row.get("human_review")
        if not isinstance(review, dict) or review.get("status") not in {
            "pending", "approved", "rejected"
        }:
            errors.append(f"{prefix}: human_review.status is invalid")
        elif require_human_review and review["status"] != "approved":
            errors.append(f"{prefix}: human review is not approved")

    for split in sorted(SPLITS):
        for language in ("zh", "en"):
            if split_language_counts[split][language] == 0:
                errors.append(f"{split}: missing {language} evaluation cases")

    for language in ("zh", "en"):
        if language_counts[language] < min_per_language:
            errors.append(
                f"{language}: {language_counts[language]} cases; requires {min_per_language}"
            )
        for category in sorted(CATEGORIES):
            count = category_counts[language][category]
            if count < min_per_category:
                errors.append(
                    f"{language}/{category}: {count} cases; requires {min_per_category}"
                )

    return {
        "valid": not errors,
        "case_count": len(rows),
        "language_counts": dict(sorted(language_counts.items())),
        "category_counts": {
            language: dict(sorted(category_counts[language].items()))
            for language in ("zh", "en")
        },
        "tree_count": len(tree_splits),
        "split_tree_counts": dict(sorted(Counter(tree_splits.values()).items())),
        "split_language_counts": {
            split: dict(sorted(split_language_counts[split].items()))
            for split in sorted(SPLITS)
        },
        "errors": errors,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jsonl", required=True)
    parser.add_argument("--min-per-language", type=int, default=300)
    parser.add_argument("--min-per-category", type=int, default=10)
    parser.add_argument("--allow-pending-review", action="store_true")
    args = parser.parse_args()

    path = Path(args.jsonl)
    if not path.is_file():
        parser.error(f"file does not exist: {path}")
    rows = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as exc:
            parser.error(f"{path}:{line_no}: invalid JSON: {exc}")

    result = validate_cases(
        rows,
        min_per_language=args.min_per_language,
        min_per_category=args.min_per_category,
        require_human_review=not args.allow_pending_review,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if not result["valid"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
