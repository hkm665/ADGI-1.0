"""Deterministic event-sourced evidence and dependency propagation experiment.

Synthetic prototype only. It tests arrival-order independence, idempotent event
ingestion, deterministic same-time conflict handling, delayed retractions,
and transitive invalidation across a small derived-knowledge DAG.
"""
from __future__ import annotations

import hashlib
import itertools
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]


def canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def digest(value: Any) -> str:
    return hashlib.sha256(canonical(value).encode("utf-8")).hexdigest()


class DeterministicLedger:
    def __init__(self, reliability: dict[str, float], margin: float = 0.15):
        if not reliability or any(not 0.0 <= x <= 1.0 for x in reliability.values()):
            raise ValueError("source reliability must be non-empty and within [0, 1]")
        if margin < 0:
            raise ValueError("margin must be non-negative")
        self.reliability = dict(reliability)
        self.margin = margin
        self.events: dict[str, dict[str, Any]] = {}

    def ingest(self, event: dict[str, Any]) -> str:
        required = {"id", "kind", "proposition", "source", "event_time"}
        if not required.issubset(event):
            raise ValueError("event is missing required fields")
        item = dict(event)
        if item["source"] not in self.reliability:
            raise ValueError("unknown source")
        if item["kind"] == "assert":
            if "value" not in item or not isinstance(item["value"], bool):
                raise ValueError("assert event requires a boolean value")
        elif item["kind"] == "retract":
            if not item.get("target_id"):
                raise ValueError("retract event requires target_id")
        else:
            raise ValueError("unsupported event kind")

        previous = self.events.get(item["id"])
        if previous is not None:
            if canonical(previous) == canonical(item):
                return "duplicate_idempotent"
            raise ValueError("event id collision: payload differs")
        self.events[item["id"]] = item
        return "inserted"

    def _inactive_events(self, as_of: int) -> set[str]:
        visible = {key: event for key, event in self.events.items()
                   if event["event_time"] <= as_of}
        for event in visible.values():
            if event["kind"] != "retract":
                continue
            target = self.events.get(event["target_id"])
            # An out-of-order target may arrive later; until then the retraction is pending.
            if target is None:
                continue
            if (target["kind"] not in {"assert", "retract"}
                    or target["source"] != event["source"]
                    or target["proposition"] != event["proposition"]
                    or event["event_time"] <= target["event_time"]):
                raise ValueError("invalid retraction target, owner, proposition, or causal time")

        # Process retractions newest-first. A retraction canceled by a later
        # active retraction must not cancel its own target.
        inactive: set[str] = set()
        retractions = sorted(
            (event for event in visible.values() if event["kind"] == "retract"),
            key=lambda item: (item["event_time"], item["id"]),
            reverse=True,
        )
        for event in retractions:
            if event["id"] in inactive:
                continue
            if event["target_id"] in visible:
                inactive.add(event["target_id"])
        return inactive

    def resolve(self, proposition: str, as_of: int) -> dict[str, Any]:
        inactive = self._inactive_events(as_of)
        relevant = [e for e in self.events.values()
                    if e["proposition"] == proposition and e["event_time"] <= as_of
                    and e["kind"] == "assert" and e["id"] not in inactive]
        by_source: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for event in relevant:
            by_source[event["source"]].append(event)

        votes: list[dict[str, Any]] = []
        source_conflicts: list[str] = []
        for source, records in sorted(by_source.items()):
            latest_time = max(x["event_time"] for x in records)
            latest = [x for x in records if x["event_time"] == latest_time]
            values = {x["value"] for x in latest}
            if len(values) != 1:
                source_conflicts.append(source)
                continue
            selected_value = next(iter(values))
            votes.append({
                "source": source, "value": selected_value,
                "weight": self.reliability[source],
                "event_ids": sorted(x["id"] for x in latest),
                "event_time": latest_time,
            })

        positive = sum(x["weight"] for x in votes if x["value"])
        negative = sum(x["weight"] for x in votes if not x["value"])
        if source_conflicts:
            status, value = "conflict", None
        elif not votes:
            status, value = "unknown", None
        elif abs(positive - negative) <= self.margin:
            status, value = "conflict", None
        else:
            status, value = "resolved", positive > negative

        state = {
            "proposition": proposition, "as_of": as_of,
            "status": status, "value": value,
            "positive_weight": round(positive, 8),
            "negative_weight": round(negative, 8),
            "votes": votes, "source_conflicts": source_conflicts,
            "retracted_event_ids": sorted(
                event_id for event_id in inactive
                if event_id in self.events and self.events[event_id]["kind"] == "assert"
                and self.events[event_id]["proposition"] == proposition
            ),
        }
        state["version"] = digest(state)
        return state


class DerivedDAG:
    """Small deterministic DAG whose derived nodes are implication rules."""
    def __init__(self, ledger: DeterministicLedger, rules: dict[str, tuple[str, str]]):
        self.ledger = ledger
        self.rules = dict(rules)
        self._validate_acyclic()

    def _validate_acyclic(self) -> None:
        visiting: set[str] = set()
        visited: set[str] = set()

        def visit(node: str) -> None:
            if node in visiting:
                raise ValueError("derived knowledge graph contains a cycle")
            if node in visited:
                return
            visiting.add(node)
            if node in self.rules:
                left, right = self.rules[node]
                visit(left)
                visit(right)
            visiting.remove(node)
            visited.add(node)

        for node in sorted(self.rules):
            visit(node)

    def evaluate(self, node: str, as_of: int, memo: dict[tuple[int, str], dict[str, Any]] | None = None):
        memo = {} if memo is None else memo
        memo_key = (as_of, node)
        if memo_key in memo:
            return memo[memo_key]
        if node not in self.rules:
            result = self.ledger.resolve(node, as_of)
            memo[memo_key] = result
            return result
        left_key, right_key = self.rules[node]
        left = self.evaluate(left_key, as_of, memo)
        right = self.evaluate(right_key, as_of, memo)
        if left["status"] == "conflict" or right["status"] == "conflict":
            status, value = "conflict", None
        elif left["status"] not in {"resolved", "derived"} or right["status"] not in {"resolved", "derived"}:
            status, value = "unknown", None
        else:
            status, value = "derived", (not left["value"]) or right["value"]
        result = {
            "proposition": node, "status": status, "value": value,
            "dependencies": {
                left_key: left["version"], right_key: right["version"]
            },
        }
        result["version"] = digest(result)
        memo[memo_key] = result
        return result


def check(checks: list[dict[str, Any]], name: str, passed: bool, detail: Any = None) -> None:
    row = {"name": name, "passed": bool(passed)}
    if detail is not None:
        row["detail"] = detail
    checks.append(row)


def event_set() -> list[dict[str, Any]]:
    # r2 deliberately precedes its target assertion in several arrival orders.
    return [
        {"id": "a1", "kind": "assert", "proposition": "A", "value": True,
         "source": "trusted", "event_time": 10},
        {"id": "a2", "kind": "assert", "proposition": "A", "value": False,
         "source": "trusted", "event_time": 20},
        {"id": "r2", "kind": "retract", "proposition": "A", "target_id": "a2",
         "source": "trusted", "event_time": 30},
        {"id": "x1", "kind": "assert", "proposition": "X", "value": False,
         "source": "independent", "event_time": 12},
        {"id": "y1", "kind": "assert", "proposition": "Y", "value": False,
         "source": "trusted", "event_time": 13},
    ]


def build(order: tuple[int, ...]) -> tuple[DeterministicLedger, dict[str, Any]]:
    ledger = DeterministicLedger({"trusted": 0.9, "independent": 0.8}, margin=0.15)
    events = event_set()
    outcomes = []
    for index in order:
        outcomes.append(ledger.ingest(events[index]))
    return ledger, {"ingest_outcomes": outcomes}


def run() -> dict[str, Any]:
    checks: list[dict[str, Any]] = []
    events = event_set()
    signatures = set()
    for order in itertools.permutations(range(len(events))):
        ledger, _ = build(order)
        state = ledger.resolve("A", 40)
        signature = canonical({
            "A": state,
            "X": ledger.resolve("X", 40),
            "Y": ledger.resolve("Y", 40),
        })
        signatures.add(signature)
    check(checks, "all 120 arrival permutations converge to one canonical state",
          len(signatures) == 1, {"permutations": 120, "distinct_final_states": len(signatures)})

    ledger, _ = build(tuple(range(len(events))))
    duplicate_result = ledger.ingest(dict(events[0]))
    check(checks, "exact duplicate event delivery is idempotent",
          duplicate_result == "duplicate_idempotent"
          and len(ledger.events) == len(events))

    collision_rejected = False
    try:
        changed = dict(events[0], value=False)
        ledger.ingest(changed)
    except ValueError:
        collision_rejected = True
    check(checks, "same event id with different payload is rejected", collision_rejected)

    same_time = DeterministicLedger({"S": 0.9}, margin=0.1)
    same_time.ingest({"id": "s1", "kind": "assert", "proposition": "P",
                      "value": True, "source": "S", "event_time": 7})
    same_time.ingest({"id": "s2", "kind": "assert", "proposition": "P",
                      "value": False, "source": "S", "event_time": 7})
    tie_state = same_time.resolve("P", 7)
    check(checks, "same-source opposing assertions at identical event time conflict",
          tie_state["status"] == "conflict" and tie_state["value"] is None)

    future_state = ledger.resolve("A", 25)
    check(checks, "as-of query excludes future retraction",
          future_state["status"] == "resolved" and future_state["value"] is False)
    final_state = ledger.resolve("A", 40)
    check(checks, "delayed retraction restores latest remaining assertion",
          final_state["status"] == "resolved" and final_state["value"] is True
          and final_state["retracted_event_ids"] == ["a2"])

    # A -> B -> C: each derived node is a rule over its two dependencies.
    dag = DerivedDAG(ledger, {"B": ("A", "X"), "C": ("B", "Y")})
    before_b = dag.evaluate("B", 40)
    before_c = dag.evaluate("C", 40)
    # A new trusted assertion supersedes the earlier one at event time 50.
    ledger.ingest({"id": "a3", "kind": "assert", "proposition": "A",
                   "value": False, "source": "trusted", "event_time": 50})
    after_b = dag.evaluate("B", 50)
    after_c = dag.evaluate("C", 50)
    check(checks, "premise revision changes B and transitively changes C",
          before_b["value"] != after_b["value"]
          and before_c["value"] != after_c["value"]
          and before_c["version"] != after_c["version"],
          {"before_B": before_b, "after_B": after_b, "before_C": before_c, "after_C": after_c})
    check(checks, "derived cache identity includes dependency versions",
          before_b["dependencies"]["A"] != after_b["dependencies"]["A"]
          and before_c["dependencies"]["B"] != after_c["dependencies"]["B"])

    # A conflicted premise must invalidate every downstream conclusion.
    conflict_ledger = DeterministicLedger({"S1": 0.8, "S2": 0.8}, margin=0.1)
    conflict_ledger.ingest({"id": "c1", "kind": "assert", "proposition": "A",
                            "value": True, "source": "S1", "event_time": 1})
    conflict_ledger.ingest({"id": "c2", "kind": "assert", "proposition": "A",
                            "value": False, "source": "S2", "event_time": 1})
    conflict_dag = DerivedDAG(conflict_ledger, {"B": ("A", "X"), "C": ("B", "Y")})
    check(checks, "conflict propagates through all dependent layers",
          conflict_dag.evaluate("C", 1)["status"] == "conflict")

    cycle_rejected = False
    try:
        DerivedDAG(ledger, {"B": ("C", "A"), "C": ("B", "Y")})
    except ValueError:
        cycle_rejected = True
    check(checks, "cyclic derived dependencies are rejected", cycle_rejected)

    passed = sum(x["passed"] for x in checks)
    report = {
        "experiment": "deterministic_event_sourced_knowledge_propagation",
        "status": "passed" if passed == len(checks) else "failed",
        "passed_checks": passed, "total_checks": len(checks),
        "checks": checks,
        "arrival_permutations": 120,
        "distinct_canonical_final_states": len(signatures),
        "final_A": final_state,
        "derived_before": {"B": before_b, "C": before_c},
        "derived_after": {"B": after_b, "C": after_c},
        "semantics": {
            "duplicate_delivery": "same event id and identical payload is idempotent",
            "event_id_collision": "same id with different payload is rejected",
            "same_time_tie": "opposing assertions from one source at equal event_time conflict",
            "retraction": "retraction targets one assertion; remaining earlier assertion may become current",
            "arrival_order": "arrival order does not define truth; event_time and canonical event identity do",
            "derived_state": "derived versions include dependency versions; conflict/unknown propagates",
        },
        "assurance_boundary": (
            "Finite synthetic event ledger and a two-level implication DAG. The 120 permutations "
            "test arrival-order independence for this fixed event set, not distributed consensus, "
            "concurrent transactions, durable storage, cryptographic provenance, automatic source "
            "reliability learning, natural-language extraction, or neural/48-layer learning."
        ),
    }
    out = ROOT / "artifacts/knowledge_composition/deterministic_event_sourced_propagation.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if report["status"] != "passed":
        failed = [item for item in checks if not item["passed"]]
        raise RuntimeError(f"Deterministic propagation failed: {passed}/{len(checks)}; failed={json.dumps(failed, ensure_ascii=False, sort_keys=True)}")
    return report


if __name__ == "__main__":
    print(json.dumps(run(), ensure_ascii=False, indent=2))
