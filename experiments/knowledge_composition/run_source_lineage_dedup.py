"""Prevent mirrored reports from one upstream lineage counting as independent votes."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]


class LineageResolver:
    def __init__(self, sources: dict[str, dict[str, Any]], margin: float = 0.15):
        self.sources = sources
        self.margin = margin
        self.records: list[dict[str, Any]] = []

    def add(self, evidence_id: str, proposition: str, value: bool,
            source: str, upstream_id: str, at: int) -> None:
        if source not in self.sources:
            raise ValueError("unregistered source")
        if upstream_id != self.sources[source]["upstream_id"]:
            raise ValueError("upstream lineage does not match source registry")
        if any(x["id"] == evidence_id for x in self.records):
            raise ValueError("duplicate evidence id")
        self.records.append({"id": evidence_id, "proposition": proposition,
                             "value": bool(value), "source": source,
                             "upstream_id": upstream_id, "at": at})

    def resolve(self, proposition: str, as_of: int) -> dict[str, Any]:
        records = [x for x in self.records
                   if x["proposition"] == proposition and x["at"] <= as_of]
        by_lineage: dict[str, list[dict[str, Any]]] = {}
        for record in records:
            by_lineage.setdefault(record["upstream_id"], []).append(record)

        votes = []
        lineage_conflicts = []
        for lineage, group in by_lineage.items():
            latest_time = max(x["at"] for x in group)
            latest = [x for x in group if x["at"] == latest_time]
            values = {x["value"] for x in latest}
            if len(values) != 1:
                lineage_conflicts.append(lineage)
                continue
            # One lineage contributes at most one vote. Use the reliability of
            # the source that emitted the latest record, never the sum of mirrors.
            selected = sorted(latest, key=lambda x: x["source"])[-1]
            votes.append({
                "lineage": lineage, "value": selected["value"],
                "weight": self.sources[selected["source"]]["reliability"],
                "evidence_ids": sorted(x["id"] for x in latest),
                "source": selected["source"],
            })

        positive = sum(x["weight"] for x in votes if x["value"])
        negative = sum(x["weight"] for x in votes if not x["value"])
        if lineage_conflicts:
            status, value = "conflict", None
        elif not votes:
            status, value = "unknown", None
        elif abs(positive - negative) <= self.margin:
            status, value = "conflict", None
        else:
            status, value = "resolved", positive > negative
        return {"status": status, "value": value,
                "positive_weight": round(positive, 6),
                "negative_weight": round(negative, 6),
                "lineage_votes": votes,
                "lineage_conflicts": sorted(lineage_conflicts),
                "raw_record_count": len(records),
                "independent_lineage_count": len(by_lineage)}


def run() -> dict[str, Any]:
    resolver = LineageResolver({
        "wire_copy_a": {"reliability": 0.55, "upstream_id": "origin_wire"},
        "wire_copy_b": {"reliability": 0.55, "upstream_id": "origin_wire"},
        "original_sensor": {"reliability": 0.80, "upstream_id": "sensor_17"},
        "independent_sensor": {"reliability": 0.70, "upstream_id": "sensor_29"},
    })
    checks = []

    resolver.add("m1", "bridge_safe", True, "wire_copy_a", "origin_wire", 10)
    resolver.add("m2", "bridge_safe", True, "wire_copy_b", "origin_wire", 11)
    r = resolver.resolve("bridge_safe", 11)
    checks.append(("two mirrors count as one lineage", r["independent_lineage_count"] == 1
                   and len(r["lineage_votes"]) == 1
                   and r["positive_weight"] == 0.55))

    resolver.add("s1", "bridge_safe", False, "original_sensor", "sensor_17", 12)
    r = resolver.resolve("bridge_safe", 12)
    checks.append(("independent contrary source is separately represented",
                   r["independent_lineage_count"] == 2
                   and len(r["lineage_votes"]) == 2))

    # A third copy must not increase the upstream lineage's aggregate weight.
    resolver.add("m3", "bridge_safe", True, "wire_copy_a", "origin_wire", 13)
    r3 = resolver.resolve("bridge_safe", 13)
    checks.append(("repeated same-origin reports do not inflate support",
                   r3["positive_weight"] == 0.55 and r3["independent_lineage_count"] == 2))

    # Same-lineage simultaneous disagreement cannot be resolved by counting
    # multiple mirrors; it is an internal lineage conflict.
    conflict = LineageResolver({
        "copy_a": {"reliability": 0.8, "upstream_id": "same_origin"},
        "copy_b": {"reliability": 0.8, "upstream_id": "same_origin"},
    })
    conflict.add("c1", "claim", True, "copy_a", "same_origin", 20)
    conflict.add("c2", "claim", False, "copy_b", "same_origin", 20)
    cr = conflict.resolve("claim", 20)
    checks.append(("same-lineage simultaneous disagreement abstains",
                   cr["status"] == "conflict" and cr["value"] is None))

    # A later correction from the same upstream replaces that lineage's prior
    # current vote while preserving both raw records.
    correction = LineageResolver({
        "source": {"reliability": 0.75, "upstream_id": "origin"},
    })
    correction.add("old", "temperature_ok", True, "source", "origin", 1)
    correction.add("new", "temperature_ok", False, "source", "origin", 2)
    rr = correction.resolve("temperature_ok", 2)
    checks.append(("later same-lineage correction replaces current vote",
                   rr["status"] == "resolved" and rr["value"] is False
                   and rr["raw_record_count"] == 2))

    # Incorrect lineage claims are rejected rather than silently deduplicated.
    mismatch_rejected = False
    try:
        correction.add("bad", "temperature_ok", True, "source", "forged_origin", 3)
    except ValueError:
        mismatch_rejected = True
    checks.append(("unregistered lineage alias is rejected", mismatch_rejected))

    # Time-travel guard.
    checks.append(("future lineage record excluded by as-of",
                   correction.resolve("temperature_ok", 1)["value"] is True))

    report = {
        "experiment": "source_lineage_deduplication",
        "status": "passed" if all(x[1] for x in checks) else "failed",
        "passed_checks": sum(x[1] for x in checks),
        "total_checks": len(checks),
        "checks": [{"name": name, "passed": passed} for name, passed in checks],
        "assurance_boundary": (
            "Synthetic lineage registry. Upstream identities are supplied by the fixture; "
            "the experiment does not discover provenance, verify cryptographic origin, or "
            "estimate source reliability. It only tests that known mirrors do not multiply "
            "one lineage's vote and that ambiguous same-lineage evidence abstains."
        ),
    }
    out = ROOT / "artifacts/knowledge_composition/source_lineage_deduplication.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if report["status"] != "passed":
        raise RuntimeError(f"Source-lineage deduplication failed: {report['passed_checks']}/{report['total_checks']}")
    return report


if __name__ == "__main__":
    print(json.dumps(run(), ensure_ascii=False, indent=2))
