#!/usr/bin/env python3
"""Deterministic integrity/degeneration screen for generated dialogue samples.

This is a triage signal, not a semantic-quality judge. Human review remains required.
"""
import argparse
import json
from pathlib import Path


def longest_run(text):
    best = current = 0
    previous = None
    for char in text:
        if char == previous:
            current += 1
        else:
            previous, current = char, 1
        best = max(best, current)
    return best


def audit(rows):
    results = []
    for row in rows:
        generated = row.get("generated")
        if not isinstance(generated, str):
            generated = ""
        compact = "".join(char for char in generated if not char.isspace())
        replacement_count = generated.count("\ufffd")
        unique_ratio = len(set(compact)) / max(1, len(compact))
        max_run = longest_run(compact)
        flags = []
        if not compact:
            flags.append("empty")
        if replacement_count:
            flags.append("invalid_utf8_replacement_characters")
        if max_run >= 8:
            flags.append("long_single_character_run")
        if len(compact) >= 20 and unique_ratio < 0.10:
            flags.append("low_character_diversity")
        results.append({
            "id": row.get("id"),
            "tree_id": row.get("tree_id"),
            "language": row.get("language"),
            "characters": len(generated),
            "replacement_characters": replacement_count,
            "unique_character_ratio": round(unique_ratio, 6),
            "longest_single_character_run": max_run,
            "flags": flags,
            "screen": "REVIEW_REQUIRED" if flags else "NO_SIMPLE_INTEGRITY_FLAG",
        })
    flagged = sum(bool(item["flags"]) for item in results)
    return {
        "schema": "adgi-dialogue-generation-integrity-audit-v1",
        "scope": "mechanical triage only; not semantic quality or human acceptance",
        "sample_count": len(results),
        "flagged_sample_count": flagged,
        "unflagged_sample_count": len(results) - flagged,
        "overall_status": "REVIEW_REQUIRED" if flagged else "HUMAN_REVIEW_REQUIRED",
        "acceptance_status": "MECHANICAL_FAILURE" if flagged else "PENDING_HUMAN_REVIEW",
        "automatic_acceptance": False,
        "human_review_required": True,
        "samples": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    rows = []
    for line_number, line in enumerate(Path(args.input).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise SystemExit(f"{args.input}:{line_number}: invalid JSON") from exc
        if not isinstance(row, dict):
            raise SystemExit(f"{args.input}:{line_number}: expected JSON object")
        rows.append(row)
    if not rows:
        raise SystemExit("no generated samples to audit")
    report = audit(rows)
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: report[key] for key in ("sample_count", "flagged_sample_count", "overall_status")}, indent=2))


if __name__ == "__main__":
    main()
