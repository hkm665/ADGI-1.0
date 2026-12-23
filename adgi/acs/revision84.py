"""Revision that keeps the old model, and evidence that never gets promoted by accident.

Two rules, both cheap to state and easy to violate in practice:

1. A model is never overwritten. A counterexample appends a new version, records that the parent is
   downgraded, records why, and narrows the parent's stated scope to the region where it still
   holds. Nothing is edited in place: versions and opinions are both append-only, so "we used to
   believe X, and here is the cell that changed our mind" stays checkable.
2. A claim carries the tier of the evidence that produced it, and nothing in this module can raise
   that tier. ``do()`` inside a simulation produces simulated evidence; it does not become a fact
   about the world because the numbers looked clean.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json

TIERS = ("simulated", "laboratory", "field", "observational")
_TIER_RANK = {name: i for i, name in enumerate(TIERS)}


class TierViolation(RuntimeError):
    """Raised when something tries to present weaker evidence as stronger."""


@dataclasses.dataclass(frozen=True)
class Version:
    version: int
    structure: str
    tier: str
    scope: tuple
    parent: int | None
    reason: str
    evidence: dict


def _hash(previous: str, payload: dict) -> str:
    body = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256((previous + body).encode()).hexdigest()


class ModelRegistry:
    """Append-only registry. There is no method that deletes or rewrites a version."""

    def __init__(self):
        self._versions: list[Version] = []
        self._log: list[dict] = []
        self._head = "genesis"

    def __len__(self):
        return len(self._versions)

    @property
    def versions(self):
        return list(self._versions)

    @property
    def log(self):
        return list(self._log)

    def _append(self, kind: str, payload: dict) -> dict:
        entry = {"seq": len(self._log) + 1, "kind": kind, **payload}
        entry["hash"] = _hash(self._head, entry)
        self._head = entry["hash"]
        self._log.append(entry)
        return entry

    def register(self, structure: str, tier: str, scope, evidence: dict,
                 parent: int | None = None, reason: str = "initial") -> Version:
        if tier not in _TIER_RANK:
            raise TierViolation(f"unknown evidence tier: {tier}")
        version = Version(len(self._versions) + 1, structure, tier,
                          tuple(sorted((int(a), int(b)) for a, b in scope)),
                          parent, reason, dict(evidence))
        self._versions.append(version)
        self._append("register", {"version": version.version, "structure": structure,
                                  "tier": tier, "scope": [list(c) for c in version.scope],
                                  "parent": parent, "reason": reason})
        return version

    def state(self) -> dict:
        """Current opinion, derived by replaying the log. Never stored mutably."""
        out = {}
        for entry in self._log:
            if entry["kind"] == "register":
                out[entry["version"]] = {"status": "active", "scope": entry["scope"],
                                         "reason": entry["reason"]}
            elif entry["kind"] == "downgrade":
                out[entry["version"]]["status"] = "downgraded"
                out[entry["version"]]["reason"] = entry["reason"]
            elif entry["kind"] == "narrow_scope":
                out[entry["version"]]["scope"] = entry["scope"]
        return out

    def revise(self, counterexample: dict, new_structure: str, surviving_scope,
               validation: dict) -> dict:
        if not self._versions:
            raise RuntimeError("nothing to revise")
        parent = self._versions[-1]
        if self.state()[parent.version]["status"] != "active":
            raise RuntimeError("only an active version can be revised")
        reason = (f"counterexample at {counterexample.get('cell')}: observed "
                  f"{counterexample.get('observed')}, predicted {counterexample.get('predicted')}")
        self._append("downgrade", {"version": parent.version, "reason": reason,
                                   "counterexample": counterexample})
        self._append("narrow_scope", {"version": parent.version,
                                      "scope": [list(c) for c in
                                                sorted((int(a), int(b)) for a, b in surviving_scope)]})
        child = self.register(new_structure, parent.tier, validation.get("scope", ()),
                              {"validation": validation, "counterexample": counterexample},
                              parent=parent.version, reason="revised after counterexample")
        return {"parent": parent.version, "child": child.version,
                "parent_status": self.state()[parent.version]["status"],
                "parent_scope": self.state()[parent.version]["scope"],
                "child_status": self.state()[child.version]["status"],
                "log_length": len(self._log)}

    def verify_log(self) -> bool:
        head = "genesis"
        for entry in self._log:
            body = {k: v for k, v in entry.items() if k != "hash"}
            if _hash(head, body) != entry["hash"]:
                return False
            head = entry["hash"]
        return True

    def promotion_attempt(self, version: int, target_tier: str) -> dict:
        current = self._versions[version - 1]
        if _TIER_RANK[target_tier] > _TIER_RANK[current.tier]:
            return {"allowed": False, "current": current.tier, "requested": target_tier,
                    "reason": "a simulation is not a field experiment; the evidence tier cannot be "
                              "raised by re-labelling"}
        return {"allowed": True, "current": current.tier, "requested": target_tier,
                "reason": "no strengthening requested"}

    def snapshot(self) -> dict:
        state = self.state()
        return {"versions": [{"version": v.version, "structure": v.structure, "tier": v.tier,
                              "status": state[v.version]["status"],
                              "scope": state[v.version]["scope"],
                              "reason": state[v.version]["reason"], "parent": v.parent}
                             for v in self._versions],
                "log_length": len(self._log), "log_ok": self.verify_log()} 


def scope_of(cells) -> tuple:
    return tuple(sorted((int(a), int(b)) for a, b in cells))