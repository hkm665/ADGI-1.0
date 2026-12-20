"""Cross-linked retraction chains and shared-premise DAG stress test."""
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


def check(rows: list[dict[str, Any]], name: str, ok: bool, detail: Any = None) -> None:
    row = {"name": name, "passed": bool(ok)}
    if detail is not None:
        row["detail"] = detail
    rows.append(row)


def make_ledger(order, events):
    ledger = Ledger({"S-P": 0.9, "S-Q": 0.8, "S-X": 0.7, "S-Y": 0.7})
    for i in order:
        ledger.ingest(events[i])
    return ledger


def run() -> dict[str, Any]:
    checks: list[dict[str, Any]] = []

    # Two independent proposition chains interleave at the same event times.
    events = [
        {"id": "p0", "kind": "assert", "proposition": "P", "value": True, "source": "S-P", "event_time": 1},
        {"id": "p1", "kind": "retract", "proposition": "P", "target_id": "p0", "source": "S-P", "event_time": 2},
        {"id": "p2", "kind": "retract", "proposition": "P", "target_id": "p1", "source": "S-P", "event_time": 3},
        {"id": "p3", "kind": "retract", "proposition": "P", "target_id": "p2", "source": "S-P", "event_time": 4},
        {"id": "q0", "kind": "assert", "proposition": "Q", "value": False, "source": "S-Q", "event_time": 1},
        {"id": "q1", "kind": "retract", "proposition": "Q", "target_id": "q0", "source": "S-Q", "event_time": 2},
        {"id": "q2", "kind": "retract", "proposition": "Q", "target_id": "q1", "source": "S-Q", "event_time": 3},
    ]
    snapshots = set()
    for order in itertools.permutations(range(len(events))):
        ledger = make_ledger(order, events)
        snapshots.add(canonical({
            "P": [ledger.resolve("P", t) for t in (1, 2, 3, 4)],
            "Q": [ledger.resolve("Q", t) for t in (1, 2, 3, 4)],
        }))
    state = json.loads(next(iter(snapshots)))
    p_status = [x["status"] for x in state["P"]]
    q_status = [x["status"] for x in state["Q"]]
    check(checks, "two interleaved retraction chains converge across every arrival permutation",
          len(snapshots) == 1 and p_status == ["resolved", "unknown", "resolved", "unknown"]
          and q_status == ["resolved", "unknown", "resolved", "resolved"],
          {"permutations": 5040, "distinct_snapshots": len(snapshots),
           "P_status": p_status, "Q_status": q_status})

    # Shared premise P fans out into several derived nodes; downstream nodes
    # consume already-derived nodes and share subexpressions.
    graph_events = [
        {"id": "gp", "kind": "assert", "proposition": "P", "value": True, "source": "S-P", "event_time": 1},
        {"id": "gx", "kind": "assert", "proposition": "X", "value": True, "source": "S-X", "event_time": 1},
        {"id": "gy", "kind": "assert", "proposition": "Y", "value": False, "source": "S-Y", "event_time": 1},
        {"id": "gz", "kind": "assert", "proposition": "Z", "value": True, "source": "S-X", "event_time": 1},
        {"id": "gpr", "kind": "retract", "proposition": "P", "target_id": "gp", "source": "S-P", "event_time": 2},
        {"id": "gundo", "kind": "retract", "proposition": "P", "target_id": "gpr", "source": "S-P", "event_time": 3},
        {"id": "gfinal", "kind": "retract", "proposition": "P", "target_id": "gundo", "source": "S-P", "event_time": 4},
    ]
    rules = {
        "B": ("P", "X"),
        "C": ("P", "Y"),
        "D": ("B", "C"),
        "E": ("P", "Z"),
        "F": ("D", "E"),
    }
    dag_states = set()
    for order in itertools.permutations(range(len(graph_events))):
        ledger = make_ledger(order, graph_events)
        dag = DAG(ledger, rules)
        dag_states.add(canonical({
            str(t): {node: dag.evaluate(node, t) for node in ("B", "C", "D", "E", "F")}
            for t in (1, 2, 3, 4)
        }))
    dag = json.loads(next(iter(dag_states)))
    statuses = {t: {n: v["status"] for n, v in nodes.items()} for t, nodes in dag.items()}
    check(checks, "shared-premise fan-out and multi-level fan-in converge across all event orders",
          len(dag_states) == 1
          and all(status == "derived" for status in statuses["1"].values())
          and all(status == "unknown" for status in statuses["2"].values())
          and all(status == "derived" for status in statuses["3"].values())
          and all(status == "unknown" for status in statuses["4"].values()),
          {"permutations": 5040, "distinct_snapshots": len(dag_states), "statuses": statuses})

    # Every downstream node must depend transitively on the changed premise.
    # Direct fan-out nodes B/C/E change, then D/F change via those versions.
    versions = dag["1"]
    changed = dag["2"]
    version_deltas = {
        node: versions[node]["version"] != changed[node]["version"]
        for node in ("B", "C", "D", "E", "F")
    }
    check(checks, "all shared-premise dependents invalidate transitively when P is retracted",
          all(version_deltas.values()), version_deltas)

    # Reusing a memo across as-of snapshots must not leak stale values.
    ledger = make_ledger(range(len(graph_events)), graph_events)
    dag = DAG(ledger, rules)
    shared_memo: dict[str, dict[str, Any]] = {}
    before = dag.evaluate("F", 1, shared_memo)
    during = dag.evaluate("F", 2, shared_memo)
    after = dag.evaluate("F", 3, shared_memo)
    check(checks, "memoization is snapshot-safe across changing as-of times",
          before["status"] == "derived" and during["status"] == "unknown"
          and after["status"] == "derived"
          and before["version"] != during["version"] != after["version"],
          {"statuses": [before["status"], during["status"], after["status"]],
           "versions_distinct": len({before["version"], during["version"], after["version"]}) == 3})

    # A same-time contradiction on one shared premise must fan out as conflict,
    # not be converted into unknown or a derived boolean.
    conflict_events = graph_events[:4] + [
        {"id": "gp-neg", "kind": "assert", "proposition": "P", "value": False,
         "source": "S-P", "event_time": 1}
    ]
    ledger = make_ledger(range(len(conflict_events)), conflict_events)
    dag = DAG(ledger, rules)
    conflict_states = {node: dag.evaluate(node, 1)["status"] for node in ("B", "C", "D", "E", "F")}
    check(checks, "source-internal premise conflict propagates through every dependent node",
          all(value == "conflict" for value in conflict_states.values()), conflict_states)

    # Duplicate delivery of an entire chain cannot create extra effects; event-ID
    # collision must still fail closed after other chain events are present.
    ledger = Ledger({"S-P": 0.9})
    for event in events[:4]:
        ledger.ingest(event)
    duplicate_result = ledger.ingest(dict(events[1]))
    collision = dict(events[1], event_time=22)
    try:
        ledger.ingest(collision)
        collision_rejected = False
    except ValueError:
        collision_rejected = True
    check(checks, "cross-chain duplicate delivery remains idempotent and event-ID collision is rejected",
          duplicate_result == "duplicate_idempotent" and collision_rejected,
          {"duplicate_result": duplicate_result, "collision_rejected": collision_rejected})

    passed = sum(x["passed"] for x in checks)
    report = {
        "experiment": "cross_linked_retraction_chains_shared_premise_dag",
        "status": "passed" if passed == len(checks) else "failed",
        "passed_checks": passed, "total_checks": len(checks), "checks": checks,
        "enumeration": {"interleaved_chains": 5040, "shared_premise_dag": 5040},
        "assurance_boundary": (
            "Finite synthetic events, fixed source weights, and a five-node derived DAG. "
            "Permutation convergence does not prove distributed transaction isolation, consensus, "
            "crash recovery, unbounded graph correctness, or learned knowledge revision."
        ),
    }
    out = ROOT / "artifacts/knowledge_composition/cross_linked_retraction_chains.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if report["status"] != "passed":
        raise RuntimeError(json.dumps([x for x in checks if not x["passed"]], ensure_ascii=False))
    return report


if __name__ == "__main__":
    print(json.dumps(run(), ensure_ascii=False, indent=2))
