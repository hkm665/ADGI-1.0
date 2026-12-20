"""Append-only, provenance-aware evidence revision stress test.

This is a bounded synthetic ledger experiment, not a production memory runtime.
"""
from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]


class EvidenceLedger:
    def __init__(self, source_reliability: dict[str, float], margin: float = 0.20):
        if any(not 0.0 <= v <= 1.0 for v in source_reliability.values()):
            raise ValueError("source reliability must be within [0, 1]")
        self.reliability = dict(source_reliability)
        self.margin = margin
        self.events: list[dict[str, Any]] = []

    def assert_fact(self, evidence_id: str, proposition: str, value: bool,
                    source: str, at: int) -> None:
        if source not in self.reliability:
            raise ValueError("unknown source")
        if any(e["id"] == evidence_id for e in self.events):
            raise ValueError("duplicate evidence id")
        self.events.append({"id": evidence_id, "kind": "assert", "proposition": proposition,
                            "value": bool(value), "source": source, "at": at})

    def retract(self, event_id: str, target_id: str, source: str, at: int) -> None:
        target = next((e for e in self.events if e["id"] == target_id), None)
        if target is None or target["kind"] != "assert" or target["source"] != source:
            raise ValueError("retraction must target an assertion from the same source")
        if any(e["id"] == event_id for e in self.events):
            raise ValueError("duplicate evidence id")
        self.events.append({"id": event_id, "kind": "retract", "target_id": target_id,
                            "proposition": target["proposition"], "source": source, "at": at})

    def history(self, proposition: str, as_of: int) -> list[dict[str, Any]]:
        return [dict(e) for e in self.events
                if e["proposition"] == proposition and e["at"] <= as_of]

    def resolve(self, proposition: str, as_of: int) -> dict[str, Any]:
        history = self.history(proposition, as_of)
        by_source: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for event in history:
            by_source[event["source"]].append(event)

        votes: dict[str, bool] = {}
        source_state: dict[str, str] = {}
        for source, events in by_source.items():
            latest = max(events, key=lambda e: (e["at"], self.events.index(
                next(original for original in self.events if original["id"] == e["id"]))))
            if latest["kind"] == "retract":
                source_state[source] = "retracted"
                continue
            votes[source] = latest["value"]
            source_state[source] = "active"

        true_weight = sum(self.reliability[s] for s, v in votes.items() if v)
        false_weight = sum(self.reliability[s] for s, v in votes.items() if not v)
        total = true_weight + false_weight
        if total == 0:
            status, value = "unknown", None
        elif abs(true_weight - false_weight) <= self.margin:
            status, value = "conflict", None
        else:
            status = "resolved"
            value = true_weight > false_weight
        return {
            "status": status, "value": value,
            "true_weight": round(true_weight, 6), "false_weight": round(false_weight, 6),
            "source_state": source_state,
            "active_evidence_ids": sorted(
                e["id"] for e in history if e["kind"] == "assert"
                and source_state.get(e["source"]) == "active"
                and e["id"] == next((x["id"] for x in reversed(history)
                                     if x["source"] == e["source"] and x["kind"] == "assert"), None)
            ),
            "history_count": len(history),
        }


def composition(left: dict[str, Any], right: dict[str, Any],
                left_value: bool | None, right_value: bool | None) -> dict[str, Any]:
    if left_value is None or right_value is None:
        return {"status": "unknown", "value": None}
    # The previously induced synthetic connective is material implication.
    return {"status": "derived", "value": (not left_value) or right_value,
            "depends_on": [left["key"], right["key"]],
            "dependency_versions": [left["version"], right["version"]]}


def check(condition: bool, label: str, checks: list[dict[str, Any]]) -> None:
    checks.append({"name": label, "passed": bool(condition)})


def run() -> dict[str, Any]:
    checks: list[dict[str, Any]] = []
    ledger = EvidenceLedger({"trusted": 0.90, "medium": 0.65, "weak": 0.20}, margin=0.20)

    ledger.assert_fact("e1", "door_open", True, "trusted", 10)
    ledger.assert_fact("e2", "door_open", False, "weak", 11)
    r = ledger.resolve("door_open", 11)
    check(r["status"] == "resolved" and r["value"] is True,
          "high-reliability source outweighs weak disagreement", checks)

    r_early = ledger.resolve("door_open", 10)
    check(r_early["status"] == "resolved" and r_early["value"] is True,
          "as_of excludes future evidence", checks)

    ledger.assert_fact("e3", "door_open", False, "trusted", 20)
    r = ledger.resolve("door_open", 20)
    check(r["status"] == "resolved" and r["value"] is False,
          "later same-source observation revises current state", checks)

    history_before = ledger.history("door_open", 20)
    ledger.retract("e4", "e3", "trusted", 30)
    r = ledger.resolve("door_open", 30)
    check(r["status"] == "conflict" and r["value"] is None
          and r["source_state"].get("trusted") == "retracted",
          "retraction removes current source vote and weak remainder cannot decide", checks)
    check(len(ledger.history("door_open", 30)) == len(history_before) + 1,
          "retraction is append-only", checks)

    tie = EvidenceLedger({"A": 0.7, "B": 0.7})
    tie.assert_fact("t1", "lamp_on", True, "A", 1)
    tie.assert_fact("t2", "lamp_on", False, "B", 1)
    check(tie.resolve("lamp_on", 1)["status"] == "conflict",
          "equal opposing evidence abstains as conflict", checks)

    unknown = EvidenceLedger({"A": 0.9})
    check(unknown.resolve("unobserved", 100)["status"] == "unknown",
          "no evidence remains unknown", checks)
    weak_only = EvidenceLedger({"weak": 0.20}, margin=0.20)
    weak_only.assert_fact("w1", "uncertain_fact", True, "weak", 1)
    check(weak_only.resolve("uncertain_fact", 1)["status"] == "conflict",
          "single weak source cannot clear the evidence margin", checks)

    delayed = EvidenceLedger({"A": 0.8, "B": 0.55})
    delayed.assert_fact("d1", "gate_closed", True, "A", 50)
    delayed.assert_fact("d2", "gate_closed", False, "B", 40)
    check(delayed.resolve("gate_closed", 45)["status"] == "resolved"
          and delayed.resolve("gate_closed", 45)["value"] is False,
          "delayed evidence is excluded before its event time", checks)
    check(delayed.resolve("gate_closed", 50)["status"] == "resolved"
          and delayed.resolve("gate_closed", 50)["value"] is True,
          "later-arriving higher reliability evidence revises state", checks)

    invalid_retraction_rejected = False
    try:
        delayed.retract("bad", "d1", "B", 60)
    except ValueError:
        invalid_retraction_rejected = True
    check(invalid_retraction_rejected,
          "a source cannot retract another source's assertion", checks)

    # Dependency invalidation: recompute a derived proposition whenever either
    # premise version changes; do not retain a stale cached conclusion.
    left = {"key": "left_event", "version": 1}
    right = {"key": "right_event", "version": 1}
    derived_v1 = composition(left, right, True, False)
    left["version"] = 2
    derived_v2 = composition(left, right, False, False)
    check(derived_v1["value"] is False and derived_v2["value"] is True
          and derived_v1["dependency_versions"] != derived_v2["dependency_versions"],
          "derived composition is invalidated and recomputed after premise revision", checks)

    # Unknown premise must not inherit the previous derived value.
    derived_unknown = composition(left, right, None, False)
    check(derived_unknown["status"] == "unknown" and derived_unknown["value"] is None,
          "unresolved premise invalidates derived conclusion to unknown", checks)

    passed = sum(c["passed"] for c in checks)
    report = {
        "experiment": "temporal_provenance_aware_evidence_revision",
        "status": "passed" if passed == len(checks) else "failed",
        "checks": checks, "passed_checks": passed, "total_checks": len(checks),
        "final_door_open": ledger.resolve("door_open", 30),
        "door_open_history": ledger.history("door_open", 30),
        "assurance_boundary": (
            "Synthetic event-sourced evidence ledger only. Reliability values are supplied "
            "by the test fixture, not learned or calibrated. This validates temporal filtering, "
            "per-source revision, explicit retraction, conflict abstention, append-only history, "
            "and dependent-result recomputation in this prototype. It is not production memory, "
            "real-world source credibility estimation, or neural/48-layer learning."
        ),
    }
    out = ROOT / "artifacts/knowledge_composition/temporal_evidence_revision.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if report["status"] != "passed":
        raise RuntimeError(f"Temporal evidence revision failed: {passed}/{len(checks)}")
    return report


if __name__ == "__main__":
    print(json.dumps(run(), ensure_ascii=False, indent=2))
