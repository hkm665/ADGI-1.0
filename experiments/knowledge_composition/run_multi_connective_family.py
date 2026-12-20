"""Test independent induction of multiple opaque connective identities.

The current production API induces one connective per dataset. This experiment
builds an isolated family learner by partitioning observations by marker and
reusing that existing single-connective induction mechanism.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import random
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from adgi.semantic_composition import induce_binary_connective, interpret_composition  # noqa: E402

CLAUSE_LEFT = "ka dax mi"
CLAUSE_RIGHT = "su lom ka"
LEFT_EVENT = {"agent": "cat", "action": "chase", "patient": "dog"}
RIGHT_EVENT = {"agent": "fox", "action": "help", "patient": "cat"}
PAIRS = ((False, False), (False, True), (True, False), (True, True))


def source_revision() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def truth_table(function_id: int) -> dict[tuple[bool, bool], bool]:
    return {pair: bool((function_id >> i) & 1) for i, pair in enumerate(PAIRS)}


def make_rows(function_id: int, marker: str) -> list[dict[str, Any]]:
    table = truth_table(function_id)
    return [{
        "utterance": f"{CLAUSE_LEFT} {marker} {CLAUSE_RIGHT}",
        "left_event": LEFT_EVENT,
        "right_event": RIGHT_EVENT,
        "left_truth": left,
        "right_truth": right,
        "result_truth": table[(left, right)],
    } for left, right in PAIRS]


def induce_family(dataset: dict[str, Any]) -> dict[str, Any]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in dataset["training"]:
        tokens = row["utterance"].split()
        if len(tokens) != 7:
            raise ValueError("Malformed connective observation")
        grouped.setdefault(tokens[3], []).append(row)

    models = {}
    failures = {}
    for marker, rows in sorted(grouped.items()):
        single = induce_binary_connective({**dataset, "training": rows})
        if single["status"] == "connective_induced":
            models[marker] = single
        else:
            failures[marker] = single["status"]
    return {
        "status": "family_induced" if not failures else "family_partial",
        "models": models,
        "failures": failures,
        "marker_count": len(grouped),
    }


def evaluate() -> dict[str, Any]:
    base = json.loads(
        (ROOT / "experiments/knowledge_composition/datasets/opaque_connective_transfer.json")
        .read_text(encoding="utf-8")
    )
    rng_seeds = (7, 19, 41, 73, 101)
    all_table_checks = []
    cross_transfer_checks = []
    partial_control_checks = []
    conflict_control_checks = []
    total_markers = 16

    for seed in rng_seeds:
        rows = []
        expected = {}
        for function_id in range(total_markers):
            marker = f"op{function_id:02d}"
            rows.extend(make_rows(function_id, marker))
            expected[marker] = truth_table(function_id)
        random.Random(seed).shuffle(rows)
        dataset = {**base, "training": rows}
        family = induce_family(dataset)

        # Verify all 16 independently induced truth tables, all 4 entries each.
        for marker, expected_table in expected.items():
            actual_model = family["models"].get(marker)
            actual_table = actual_model["connective"]["truth_table"] if actual_model else []
            observed = {
                (item["left"], item["right"]): item["result"]
                for item in actual_table
            }
            ok = actual_model is not None and observed == expected_table
            all_table_checks.append({"seed": seed, "marker": marker, "passed": ok})

        # True compositional transfer: use clause combinations absent from every
        # connective-training utterance, and invoke ADGI's public interpreter.
        heldout_clause_pairs = (
            ("mi dax su", "ka lom mi"),
            ("su lom mi", "mi dax ka"),
            ("ka lom su", "su dax ka"),
            ("mi lom su", "ka dax su"),
        )
        for marker, table in expected.items():
            model = family["models"].get(marker)
            for left_clause, right_clause in heldout_clause_pairs:
                for left_truth, right_truth in PAIRS:
                    utterance = f"{left_clause} {marker} {right_clause}"
                    actual = interpret_composition(
                        utterance, model, left_truth, right_truth
                    ) if model else {"status": "unknown", "result_truth": None}
                    expected_truth = table[(left_truth, right_truth)]
                    ok = (
                        actual["status"] == "interpreted"
                        and actual["result_truth"] is expected_truth
                    )
                    cross_transfer_checks.append({
                        "seed": seed, "marker": marker,
                        "left_clause": left_clause, "right_clause": right_clause,
                        "left_truth": left_truth, "right_truth": right_truth,
                        "expected_result": expected_truth,
                        "actual_result": actual.get("result_truth"),
                        "passed": ok,
                    })

        # One marker with only 3 distinct rows must abstain, while the other 15 remain usable.
        partial_rows = [r for r in rows if r["utterance"].split()[3] != "op00"]
        partial_rows += make_rows(0, "op00")[:3]
        partial_family = induce_family({**base, "training": partial_rows})
        partial_ok = (
            "op00" not in partial_family["models"]
            and partial_family["failures"].get("op00") == "connective_unidentified"
            and len(partial_family["models"]) == 15
        )
        partial_control_checks.append({"seed": seed, "passed": partial_ok})

        # A contradiction for one marker must not contaminate the other marker models.
        conflict_rows = list(rows)
        bad = dict(make_rows(0, "op00")[0])
        bad["result_truth"] = not bad["result_truth"]
        conflict_rows.append(bad)
        conflict_family = induce_family({**base, "training": conflict_rows})
        conflict_ok = (
            "op00" not in conflict_family["models"]
            and conflict_family["failures"].get("op00") == "connective_unidentified"
            and len(conflict_family["models"]) == 15
        )
        conflict_control_checks.append({"seed": seed, "passed": conflict_ok})

    groups = [
        ("all_truth_tables", all_table_checks),
        ("heldout_truth_combinations", cross_transfer_checks),
        ("partial_evidence_isolation", partial_control_checks),
        ("contradiction_isolation", conflict_control_checks),
    ]
    total = sum(len(items) for _, items in groups)
    passed = sum(sum(bool(x["passed"]) for x in items) for _, items in groups)
    summary = {
        "experiment": "multi_opaque_connective_family_induction",
        "status": "passed" if passed == total else "failed",
        "source_revision": source_revision(),
        "base_dataset_sha256": hashlib.sha256(
            (ROOT / "experiments/knowledge_composition/datasets/opaque_connective_transfer.json").read_bytes()
        ).hexdigest(),
        "random_seeds": list(rng_seeds),
        "truth_functions_per_seed": total_markers,
        "truth_functions_exhausted": 16,
        "checks": {name: {"passed": sum(bool(x["passed"]) for x in items), "total": len(items)}
                   for name, items in groups},
        "passed_checks": passed,
        "total_checks": total,
        "assurance_boundary": (
            "Exhaustive enumeration of all 16 binary Boolean truth functions, "
            "five deterministic row shuffles, and per-marker partial/conflict controls. "
            "For transfer, ADGI interpret_composition is invoked on four clause pairings "
            "absent from connective training, across all four truth-value inputs. "
            "The family learner is an isolated experiment wrapper around the existing "
            "single-connective inducer; this does not establish neural or open-domain "
            "language compositionality."
        ),
    }
    out = ROOT / "artifacts/knowledge_composition/multi_connective_family.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if summary["status"] != "passed":
        raise RuntimeError(f"Multi-connective experiment failed: {passed}/{total}")
    return summary


if __name__ == "__main__":
    result = evaluate()
    print(json.dumps(result, ensure_ascii=False, indent=2))
