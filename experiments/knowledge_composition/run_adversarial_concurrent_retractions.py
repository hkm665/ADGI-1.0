"""Adversarial same-time evidence and interacting retraction tests.

This is a synthetic stress extension of the deterministic event-ledger prototype.
It deliberately distinguishes independent-source concurrency from same-source
same-time contradiction, and tests overlapping/late retractions and DAG invalidation.
"""
from __future__ import annotations

import hashlib
import importlib.util
import itertools
import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
MODULE_PATH = Path(__file__).with_name("run_deterministic_event_propagation.py")
spec = importlib.util.spec_from_file_location("deterministic_event_propagation", MODULE_PATH)
module = importlib.util.module_from_spec(spec)
assert spec and spec.loader
spec.loader.exec_module(module)
Ledger = module.DeterministicLedger
DAG = module.DerivedDAG


def canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def fingerprint(value: Any) -> str:
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def check(rows: list[dict[str, Any]], name: str, ok: bool, detail: Any = None) -> None:
    row = {"name": name, "passed": bool(ok)}
    if detail is not None:
        row["detail"] = detail
    rows.append(row)


def load_events(order, events, weights, margin=0.15):
    ledger = Ledger(weights, margin)
    for i in order:
        ledger.ingest(events[i])
    return ledger


def run() -> dict[str, Any]:
    checks: list[dict[str, Any]] = []

    # Different sources may legitimately report opposite values at the same event time.
    concurrent = [
        {"id": "p-trusted", "kind": "assert", "proposition": "P", "value": True,
         "source": "trusted", "event_time": 50},
        {"id": "p-weak", "kind": "assert", "proposition": "P", "value": False,
         "source": "weak", "event_time": 50},
    ]
    concurrent_states = set()
    for order in itertools.permutations(range(2)):
        ledger = load_events(order, concurrent, {"trusted": 0.8, "weak": 0.3})
        concurrent_states.add(canonical(ledger.resolve("P", 50)))
    sample = json.loads(next(iter(concurrent_states)))
    check(checks, "opposing same-time assertions from independent sources resolve by fixed weights",
          len(concurrent_states) == 1 and sample["status"] == "resolved" and sample["value"] is True,
          {"permutations": 2, "distinct_states": len(concurrent_states), "state": sample})

    balanced_states = set()
    for order in itertools.permutations(range(2)):
        ledger = load_events(order, concurrent, {"trusted": 0.5, "weak": 0.5})
        balanced_states.add(canonical(ledger.resolve("P", 50)))
    balanced = json.loads(next(iter(balanced_states)))
    check(checks, "equal-weight independent disagreement abstains regardless of arrival order",
          len(balanced_states) == 1 and balanced["status"] == "conflict"
          and balanced["value"] is None,
          {"permutations": 2, "distinct_states": len(balanced_states)})

    # Multiple separately identified retractions of one assertion must not double-subtract
    # or change the restored state; target arrives after both retract events in some orders.
    overlapping = [
        {"id": "old", "kind": "assert", "proposition": "Q", "value": True,
         "source": "S", "event_time": 10},
        {"id": "new", "kind": "assert", "proposition": "Q", "value": False,
         "source": "S", "event_time": 20},
        {"id": "undo-1", "kind": "retract", "proposition": "Q", "target_id": "new",
         "source": "S", "event_time": 30},
        {"id": "undo-2", "kind": "retract", "proposition": "Q", "target_id": "new",
         "source": "S", "event_time": 31},
    ]
    overlap_states = set()
    for order in itertools.permutations(range(4)):
        ledger = load_events(order, overlapping, {"S": 0.9})
        overlap_states.add(canonical(ledger.resolve("Q", 40)))
    overlap = json.loads(next(iter(overlap_states)))
    check(checks, "overlapping retractions are arrival-order independent and restore one prior vote",
          len(overlap_states) == 1 and overlap["status"] == "resolved"
          and overlap["value"] is True and overlap["retracted_event_ids"] == ["new"],
          {"permutations": 24, "distinct_states": len(overlap_states), "state": overlap})

    # Invalid ownership, proposition, target kind, and event-time relations must fail closed.
    invalid_cases = [
        ("wrong owner", {"id": "bad-owner", "kind": "retract", "proposition": "Q",
                         "target_id": "new", "source": "OTHER", "event_time": 30},
         {"S": 0.9, "OTHER": 0.8}),
        ("wrong proposition", {"id": "bad-prop", "kind": "retract", "proposition": "R",
                               "target_id": "new", "source": "S", "event_time": 30},
         {"S": 0.9}),
        ("retract precedes target event-time", {"id": "bad-time", "kind": "retract",
                         "proposition": "Q", "target_id": "new", "source": "S",
                         "event_time": 19}, {"S": 0.9}),
    ]
    invalid_passed = []
    for _, bad, weights in invalid_cases:
        ledger = Ledger(weights)
        ledger.ingest(overlapping[1])
        ledger.ingest(bad)
        try:
            ledger.resolve("Q", 40)
            invalid_passed.append(False)
        except ValueError:
            invalid_passed.append(True)
    check(checks, "invalid retraction owner/proposition/event-time combinations are rejected",
          all(invalid_passed), {"cases": [x[0] for x in invalid_cases], "passed": invalid_passed})

    # Retractions can themselves be retracted. Strictly increasing event time
    # makes this a causal chain and prevents cycles.
    base = {"id": "base", "kind": "assert", "proposition": "R", "value": True,
            "source": "S", "event_time": 1}
    retract = {"id": "retract-base", "kind": "retract", "proposition": "R",
               "target_id": "base", "source": "S", "event_time": 2}
    undo_retract = {"id": "undo-retract", "kind": "retract", "proposition": "R",
                    "target_id": "retract-base", "source": "S", "event_time": 3}
    re_undo = {"id": "re-undo", "kind": "retract", "proposition": "R",
               "target_id": "undo-retract", "source": "S", "event_time": 4}
    chain_events = [base, retract, undo_retract, re_undo]
    chain_signatures = set()
    for order in itertools.permutations(range(4)):
        ledger = load_events(order, chain_events, {"S": 1.0})
        chain_signatures.add(canonical({
            "at_2": ledger.resolve("R", 2),
            "at_3": ledger.resolve("R", 3),
            "at_4": ledger.resolve("R", 4),
        }))
    chain = json.loads(next(iter(chain_signatures)))
    check(checks, "three-level retraction chain restores then re-retracts the assertion",
          len(chain_signatures) == 1
          and chain["at_2"]["status"] == "unknown"
          and chain["at_3"]["status"] == "resolved" and chain["at_3"]["value"] is True
          and chain["at_4"]["status"] == "unknown"
          and chain["at_4"]["retracted_event_ids"] == ["base"],
          {"permutations": 24, "distinct_states": len(chain_signatures),
           "as_of_statuses": {k: v["status"] for k, v in chain.items()}})

    # Two independent premise retractions invalidate B and then C; all event orders converge.
    cascade_events = [
        {"id": "a", "kind": "assert", "proposition": "A", "value": True,
         "source": "S", "event_time": 1},
        {"id": "x", "kind": "assert", "proposition": "X", "value": True,
         "source": "S", "event_time": 1},
        {"id": "y", "kind": "assert", "proposition": "Y", "value": True,
         "source": "S", "event_time": 1},
        {"id": "ra", "kind": "retract", "proposition": "A", "target_id": "a",
         "source": "S", "event_time": 2},
        {"id": "rx", "kind": "retract", "proposition": "X", "target_id": "x",
         "source": "S", "event_time": 2},
    ]
    cascade_signatures = set()
    for order in itertools.permutations(range(len(cascade_events))):
        ledger = load_events(order, cascade_events, {"S": 0.9})
        dag = DAG(ledger, {"B": ("A", "X"), "C": ("B", "Y")})
        state = {"A": ledger.resolve("A", 3), "X": ledger.resolve("X", 3),
                 "B": dag.evaluate("B", 3), "C": dag.evaluate("C", 3)}
        cascade_signatures.add(canonical(state))
    cascade = json.loads(next(iter(cascade_signatures)))
    check(checks, "two premise retractions invalidate all downstream conclusions in all 120 orders",
          len(cascade_signatures) == 1 and cascade["A"]["status"] == "unknown"
          and cascade["X"]["status"] == "unknown"
          and cascade["B"]["status"] == "unknown"
          and cascade["C"]["status"] == "unknown",
          {"permutations": 120, "distinct_states": len(cascade_signatures),
           "statuses": {k: v["status"] for k, v in cascade.items()}})

    passed = sum(row["passed"] for row in checks)
    report = {
        "experiment": "adversarial_concurrent_retractions",
        "status": "passed" if passed == len(checks) else "failed",
        "passed_checks": passed, "total_checks": len(checks), "checks": checks,
        "tested_orderings": {"same_time_source_pair": 2, "overlapping_retractions": 24, "nested_retraction_chain": 24,
                             "two_premise_retraction_cascade": 120},
        "semantics_boundary": {
            "cross_source_same_time": "independent votes, resolved by fixed reliability weights and margin",
            "same_source_same_time_opposition": "conflict, covered by prior deterministic ledger experiment",
            "duplicate_retraction": "distinct retract event IDs targeting the same assertion are idempotent in effect",
            "nested_retraction": "causally later retraction events may retract earlier retraction events",
            "distributed_concurrency": "not tested; event arrival permutations are not concurrent transaction isolation",
        },
        "assurance_boundary": (
            "Finite synthetic event sets and fixed source weights. This tests deterministic event-order "
            "semantics and a two-layer implication DAG, not distributed consensus, concurrent database "
            "transactions, cryptographic provenance, automatic reliability learning, or neural learning."
        ),
    }
    out = ROOT / "artifacts/knowledge_composition/adversarial_concurrent_retractions.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if report["status"] != "passed":
        raise RuntimeError(json.dumps([x for x in checks if not x["passed"]], ensure_ascii=False))
    return report


if __name__ == "__main__":
    print(json.dumps(run(), ensure_ascii=False, indent=2))
