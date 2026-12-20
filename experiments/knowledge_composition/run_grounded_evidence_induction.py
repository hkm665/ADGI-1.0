"""Derive component truth labels from signed grounded observations.

This adapter deliberately keeps the existing connective learner unchanged.
Each training row carries evidence records for left, right, and composed
propositions. The adapter resolves each slot to true/false/unknown/conflict,
then passes only fully resolved rows to the existing inducer.
"""
from __future__ import annotations

import hashlib
import json
import random
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from adgi.semantic_composition import induce_binary_connective, interpret_composition  # noqa: E402

DATA = ROOT / "experiments/knowledge_composition/datasets/opaque_connective_transfer.json"
SLOTS = ("left", "right", "result")
SEEDS = (13, 29, 47, 71, 103)


def resolve_evidence(records: Any) -> dict[str, Any]:
    """Resolve signed records; never let missing or contradictory evidence become False."""
    if not isinstance(records, list) or not records:
        return {"status": "unknown", "value": None, "reason": "no_evidence"}
    signs = set()
    for item in records:
        if not isinstance(item, dict):
            return {"status": "unknown", "value": None, "reason": "malformed_evidence"}
        polarity = item.get("polarity")
        source = item.get("source")
        if polarity not in ("supports_true", "supports_false") or not isinstance(source, str) or not source:
            return {"status": "unknown", "value": None, "reason": "malformed_evidence"}
        signs.add(polarity)
    if len(signs) > 1:
        return {"status": "conflict", "value": None, "reason": "opposing_evidence"}
    return {
        "status": "resolved",
        "value": next(iter(signs)) == "supports_true",
        "reason": "consistent_evidence",
    }


def evidence_for(value: bool, source: str) -> list[dict[str, str]]:
    return [{"source": source, "polarity": "supports_true" if value else "supports_false"}]


def make_evidence_row(row: dict[str, Any], index: int, *, missing: str | None = None,
                      conflict: str | None = None) -> dict[str, Any]:
    truth = {"left": row["left_truth"], "right": row["right_truth"], "result": row["result_truth"]}
    evidence = {}
    for slot, value in truth.items():
        evidence[slot] = evidence_for(value, f"sensor-{slot}-A")
        # Independent corroboration must not change a resolved result.
        evidence[slot] += evidence_for(value, f"ledger-{slot}-B")
    if missing:
        evidence[missing] = []
    if conflict:
        opposite = not truth[conflict]
        evidence[conflict].append({
            "source": f"contradictory-{conflict}-C",
            "polarity": "supports_true" if opposite else "supports_false",
        })
    return {
        "utterance": row["utterance"],
        "left_event": row["left_event"],
        "right_event": row["right_event"],
        "evidence": evidence,
        "row_id": f"obs-{index:03d}",
    }


def adapt_training(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, int]]:
    adapted = []
    counts = {"resolved": 0, "unknown": 0, "conflict": 0, "malformed": 0}
    for row in rows:
        values = {}
        usable = True
        for slot in SLOTS:
            resolved = resolve_evidence(row.get("evidence", {}).get(slot))
            if resolved["status"] != "resolved":
                counts[resolved["status"] if resolved["status"] in counts else "malformed"] += 1
                usable = False
                break
            values[slot] = resolved["value"]
        if not usable:
            continue
        adapted.append({
            "utterance": row["utterance"],
            "left_event": row["left_event"],
            "right_event": row["right_event"],
            "left_truth": values["left"],
            "right_truth": values["right"],
            "result_truth": values["result"],
        })
        counts["resolved"] += 1
    return adapted, counts


def run() -> dict[str, Any]:
    base = json.loads(DATA.read_text(encoding="utf-8"))
    training = base["training"]
    # Repeat each of the four truth-pairs using a distinct row context. The
    # marker's truth table is material implication, matching the base fixture.
    expanded = []
    for i, row in enumerate(training):
        expanded.append(make_evidence_row(row, i))
    adapted, evidence_counts = adapt_training(expanded)
    model = induce_binary_connective({**base, "training": adapted})

    holdout_checks = []
    for row in base["holdout"]:
        actual = interpret_composition(row["utterance"], model, row.get("left_truth"), row.get("right_truth"))
        expected = row.get("expected_status", "interpreted")
        passed = actual["status"] == "unknown" if expected == "unknown" else (
            actual["status"] == "interpreted" and actual["result_truth"] is row["expected_result_truth"]
        )
        holdout_checks.append({"passed": passed, "actual": actual, "expected_status": expected})

    # Each missing/conflicting slot independently removes exactly one training
    # observation. Therefore the full truth table cannot be identified.
    abstention_checks = []
    for slot in SLOTS:
        damaged = [make_evidence_row(row, i, missing=slot if i == 0 else None)
                   for i, row in enumerate(training)]
        clean, counts = adapt_training(damaged)
        candidate = induce_binary_connective({**base, "training": clean})
        abstention_checks.append({
            "case": f"missing_{slot}", "passed": candidate["status"] == "connective_unidentified",
            "usable_rows": len(clean), "evidence_counts": counts,
        })
    for slot in SLOTS:
        damaged = [make_evidence_row(row, i, conflict=slot if i == 0 else None)
                   for i, row in enumerate(training)]
        clean, counts = adapt_training(damaged)
        candidate = induce_binary_connective({**base, "training": clean})
        abstention_checks.append({
            "case": f"conflict_{slot}", "passed": candidate["status"] == "connective_unidentified",
            "usable_rows": len(clean), "evidence_counts": counts,
        })

    # Missing/contradictory evidence must not be silently coerced to False.
    resolver_checks = [
        (resolve_evidence([])["status"] == "unknown"),
        (resolve_evidence([{"source": "a", "polarity": "supports_true"}])["value"] is True),
        (resolve_evidence([{"source": "a", "polarity": "supports_false"}])["value"] is False),
        (resolve_evidence([
            {"source": "a", "polarity": "supports_true"},
            {"source": "b", "polarity": "supports_false"},
        ])["status"] == "conflict"),
        (resolve_evidence([
            {"source": "a", "polarity": "supports_true"},
            {"source": "b", "polarity": "supports_true"},
        ])["value"] is True),
        (resolve_evidence([{"source": "", "polarity": "supports_true"}])["status"] == "unknown"),
    ]

    groups = {
        "evidence_resolution": {"passed": sum(resolver_checks), "total": len(resolver_checks)},
        "evidence_to_connective_holdout": {
            "passed": sum(x["passed"] for x in holdout_checks), "total": len(holdout_checks)
        },
        "missing_and_conflicting_evidence_abstention": {
            "passed": sum(x["passed"] for x in abstention_checks), "total": len(abstention_checks)
        },
    }
    total = sum(v["total"] for v in groups.values())
    passed = sum(v["passed"] for v in groups.values())
    report = {
        "experiment": "grounded_signed_evidence_to_composition_induction",
        "status": "passed" if passed == total else "failed",
        "source_revision": None,
        "dataset_sha256": hashlib.sha256(DATA.read_bytes()).hexdigest(),
        "groups": groups,
        "passed_checks": passed,
        "total_checks": total,
        "evidence_resolution_counts": evidence_counts,
        "induced_model_status": model["status"],
        "holdout_cases": holdout_checks,
        "abstention_cases": abstention_checks,
        "assurance_boundary": (
            "Truth labels are derived from explicit signed evidence records rather than "
            "provided as booleans. These records are still externally supplied observations; "
            "this experiment does not infer world truth from raw text, images, or sensors. "
            "The evidence resolver is a deterministic four-state adapter, not probabilistic "
            "belief revision or a neural learning mechanism."
        ),
    }
    out = ROOT / "artifacts/knowledge_composition/grounded_evidence_induction.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if report["status"] != "passed":
        raise RuntimeError(f"Grounded evidence experiment failed: {passed}/{total}")
    return report


if __name__ == "__main__":
    print(json.dumps(run(), ensure_ascii=False, indent=2))
