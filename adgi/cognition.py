"""Persistent, auditable cognitive state for evidence-backed claims.

This store manages provenance and dependency invalidation. It does not itself
establish that a claim is true; validation status is an explicit assertion
that must be supported by recorded evidence and reviewed externally.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import unicodedata
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


CLAIM_STATUSES = {"candidate", "validated", "conditional", "rejected", "unknown"}


class CognitiveStateError(ValueError):
    pass


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class CognitiveStateStore:
    def __init__(self, path: str | Path, *, defer_writes: bool = False):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.defer_writes = defer_writes
        self._dirty = False
        if self.path.exists():
            try:
                self.data = json.loads(self.path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise CognitiveStateError(f"cannot load cognitive state: {exc}") from exc
            if not isinstance(self.data, dict) or self.data.get("schema_version") != 1:
                raise CognitiveStateError("unsupported or malformed cognitive state file")
            self.data.setdefault("strategy_experiences", [])
        else:
            self.data = {"schema_version": 1, "revision": 0, "evidence": {}, "claims": {}, "events": [], "strategy_experiences": []}
            self._save()

    def _event(self, event_type: str, payload: dict[str, Any]) -> None:
        self.data["revision"] += 1
        self.data["events"].append({"revision": self.data["revision"], "timestamp": _now(),
                                    "type": event_type, "payload": payload})
        self._save()

    def _save(self) -> None:
        if self.defer_writes:
            self._dirty = True
            return
        fd, temp_path = tempfile.mkstemp(prefix=self.path.name + ".", suffix=".tmp", dir=str(self.path.parent))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(self.data, handle, ensure_ascii=False, indent=2)
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temp_path, self.path)
        finally:
            if os.path.exists(temp_path):
                os.unlink(temp_path)

    def commit(self) -> None:
        """Atomically persist all deferred changes as one transaction."""
        if not self.defer_writes:
            return
        was_dirty = self._dirty
        self.defer_writes = False
        self._dirty = False
        if was_dirty:
            self._save()

    def add_evidence(self, evidence_id: str, content: str, source: str, independence_group: str) -> None:
        if not all(isinstance(value, str) and value.strip() for value in (evidence_id, content, source, independence_group)):
            raise CognitiveStateError("evidence id, content, source, and independence_group must be non-empty strings")
        if evidence_id in self.data["evidence"]:
            raise CognitiveStateError(f"evidence already exists: {evidence_id}")
        created_at = _now()
        self.data["evidence"][evidence_id] = {
            "id": evidence_id, "content": content, "source": source,
            "independence_group": independence_group, "revision": 1,
            "created_at": created_at, "updated_at": created_at,
            "history": [{
                "revision": 1, "content": content, "source": source,
                "independence_group": independence_group, "recorded_at": created_at,
                "change": "created",
            }],
        }
        self._event("evidence_added", {"evidence_id": evidence_id})

    def add_claim(self, claim_id: str, content: str, evidence_ids: list[str] | None = None,
                  depends_on: list[str] | None = None, scope: dict[str, str] | None = None) -> None:
        if not isinstance(claim_id, str) or not claim_id.strip() or not isinstance(content, str) or not content.strip():
            raise CognitiveStateError("claim id and content must be non-empty strings")
        if claim_id in self.data["claims"]:
            raise CognitiveStateError(f"claim already exists: {claim_id}")
        evidence_ids = list(evidence_ids or [])
        depends_on = list(depends_on or [])
        if len(set(evidence_ids)) != len(evidence_ids) or any(item not in self.data["evidence"] for item in evidence_ids):
            raise CognitiveStateError("claim references missing or duplicate evidence")
        if len(set(depends_on)) != len(depends_on) or claim_id in depends_on or any(item not in self.data["claims"] for item in depends_on):
            raise CognitiveStateError("claim dependencies must be unique references to existing claims")
        if scope is not None and (
            not isinstance(scope, dict)
            or not scope
            or any(not isinstance(key, str) or not key.strip()
                   or not isinstance(value, str) or not value.strip()
                   for key, value in scope.items())
        ):
            raise CognitiveStateError("claim scope must be a non-empty mapping of non-empty string dimensions and values")
        created_at = _now()
        self.data["claims"][claim_id] = {
            "id": claim_id, "content": content, "status": "candidate",
            "evidence_ids": evidence_ids, "depends_on": depends_on,
            "scope": dict(scope or {}),
            "evidence_revision_snapshot": {item: self.data["evidence"][item].get("revision", 1) for item in evidence_ids},
            "reassessment_required": False,
            "reason": "awaiting assessment", "revision": 1,
            "created_at": created_at, "updated_at": created_at,
            "status_history": [{
                "revision": 1, "status": "candidate", "reason": "awaiting assessment",
                "recorded_at": created_at,
            }],
        }
        self._event("claim_added", {"claim_id": claim_id, "evidence_ids": evidence_ids, "depends_on": depends_on})

    def set_claim_status(self, claim_id: str, status: str, reason: str) -> list[str]:
        if claim_id not in self.data["claims"]:
            raise CognitiveStateError(f"unknown claim: {claim_id}")
        if status not in CLAIM_STATUSES:
            raise CognitiveStateError(f"unsupported claim status: {status}")
        if not isinstance(reason, str) or not reason.strip():
            raise CognitiveStateError("a non-empty status reason is required")
        claim = self.data["claims"][claim_id]
        if status in {"conditional", "validated"}:
            counter_ids = claim.get("counter_evidence_ids", [])
            resolutions = claim.get("counter_evidence_resolutions", {})
            unresolved = [
                item for item in counter_ids
                if resolutions.get(item, {}).get("disposition") != "rebutted"
            ]
            if unresolved:
                raise CognitiveStateError(
                    "a claim with unresolved counterevidence cannot be reopened or reused: "
                    + ", ".join(unresolved)
                )
        if status == "validated":
            if claim.get("reassessment_required", False):
                raise CognitiveStateError("claim evidence or dependencies changed; explicit reassessment is required before validation")
            current_revisions = {
                item: self.data["evidence"].get(item, {}).get("revision", 1)
                for item in claim["evidence_ids"]
            }
            recorded_revisions = claim.get("evidence_revision_snapshot", {})
            if current_revisions != recorded_revisions:
                raise CognitiveStateError("claim evidence revisions are stale; explicit reassessment is required before validation")
            if not claim["evidence_ids"]:
                raise CognitiveStateError("a claim cannot be marked validated without recorded evidence")
            counter_ids = claim.get("counter_evidence_ids", [])
            resolutions = claim.get("counter_evidence_resolutions", {})
            unresolved = [item for item in counter_ids if resolutions.get(item, {}).get("disposition") != "rebutted"]
            if unresolved:
                raise CognitiveStateError("counterevidence must be explicitly rebutted with independent evidence before validation: " + ", ".join(unresolved))
            blocked = [dep for dep in claim["depends_on"] if self.data["claims"][dep]["status"] != "validated"]
            if blocked:
                raise CognitiveStateError("cannot validate while dependencies are not validated: " + ", ".join(blocked))
        previous_status = claim["status"]
        recorded_at = _now()
        claim.setdefault("status_history", [{
            "revision": max(1, claim.get("revision", 1)),
            "status": previous_status,
            "reason": claim.get("reason", "legacy record"),
            "recorded_at": claim.get("updated_at", claim.get("created_at", recorded_at)),
        }])
        claim["status"] = status
        claim["reason"] = reason
        claim["revision"] += 1
        claim["updated_at"] = recorded_at
        claim["status_history"].append({
            "revision": claim["revision"], "status": status,
            "reason": reason, "recorded_at": recorded_at,
        })
        invalidated: set[str] = set()
        if previous_status == "validated" and status != "validated":
            invalidated = {other_id for other_id, other in self.data["claims"].items()
                           if claim_id in other["depends_on"]}
            changed = True
            while changed:
                changed = False
                for other_id, other in self.data["claims"].items():
                    if other_id not in invalidated and any(dep in invalidated for dep in other["depends_on"]):
                        invalidated.add(other_id)
                        changed = True
            for other_id in invalidated:
                other = self.data["claims"][other_id]
                invalidation_reason = f"dependency {claim_id} changed from validated to {status}; reassessment required"
                invalidated_at = _now()
                other.setdefault("status_history", [{
                    "revision": max(1, other.get("revision", 1)),
                    "status": other.get("status", "unknown"),
                    "reason": other.get("reason", "legacy record"),
                    "recorded_at": other.get("updated_at", other.get("created_at", invalidated_at)),
                }])
                other["status"] = "unknown"
                other["reason"] = invalidation_reason
                other["revision"] += 1
                other["updated_at"] = invalidated_at
                other["status_history"].append({
                    "revision": other["revision"], "status": "unknown",
                    "reason": invalidation_reason, "recorded_at": invalidated_at,
                })
        self._event("claim_status_changed", {"claim_id": claim_id, "status": status, "reason": reason,
                                              "invalidated_dependents": sorted(invalidated)})
        return sorted(invalidated)

    def challenge_claim(self, claim_id: str, counter_evidence_id: str, reason: str) -> list[str]:
        """Attach counterevidence, reject a challenged claim, and invalidate dependents."""
        if claim_id not in self.data["claims"]:
            raise CognitiveStateError(f"unknown claim: {claim_id}")
        if counter_evidence_id not in self.data["evidence"]:
            raise CognitiveStateError(f"unknown counterevidence: {counter_evidence_id}")
        if not isinstance(reason, str) or not reason.strip():
            raise CognitiveStateError("a non-empty counterevidence reason is required")
        claim = self.data["claims"][claim_id]
        counter_ids = claim.setdefault("counter_evidence_ids", [])
        if counter_evidence_id in counter_ids:
            raise CognitiveStateError("counterevidence is already linked to this claim")
        counter_ids.append(counter_evidence_id)
        invalidated = self.set_claim_status(
            claim_id, "rejected",
            f"challenged by counterevidence {counter_evidence_id}: {reason}",
        )
        self._event("claim_challenged", {
            "claim_id": claim_id,
            "counter_evidence_id": counter_evidence_id,
            "reason": reason,
            "invalidated_dependents": invalidated,
        })
        return invalidated

    def resolve_counterevidence(self, claim_id: str, counter_evidence_id: str, disposition: str,
                                reason: str, resolution_evidence_ids: list[str] | None = None) -> dict[str, Any]:
        """Record an explicit, evidence-backed disposition for linked counterevidence."""
        if claim_id not in self.data["claims"]:
            raise CognitiveStateError(f"unknown claim: {claim_id}")
        claim = self.data["claims"][claim_id]
        if counter_evidence_id not in claim.get("counter_evidence_ids", []):
            raise CognitiveStateError("counterevidence is not linked to this claim")
        if not isinstance(reason, str) or not reason.strip():
            raise CognitiveStateError("counterevidence resolution reason must be non-empty")
        if disposition not in {"rebutted", "accepted"}:
            raise CognitiveStateError("unsupported counterevidence disposition")
        resolutions = claim.setdefault("counter_evidence_resolutions", {})
        if counter_evidence_id in resolutions:
            raise CognitiveStateError("counterevidence already has a recorded disposition")
        evidence_ids = list(resolution_evidence_ids or [])
        if disposition == "rebutted":
            if not evidence_ids or len(set(evidence_ids)) != len(evidence_ids):
                raise CognitiveStateError("rebuttal requires unique, independent resolution evidence")
            if any(item not in self.data["evidence"] for item in evidence_ids):
                raise CognitiveStateError("rebuttal references missing resolution evidence")
            if set(evidence_ids) & (set(claim.get("evidence_ids", [])) | {counter_evidence_id}):
                raise CognitiveStateError("rebuttal must use evidence not already supporting or challenging the claim")
            counter_group = self.data["evidence"][counter_evidence_id]["independence_group"]
            if not any(self.data["evidence"][item]["independence_group"] != counter_group
                       for item in evidence_ids):
                raise CognitiveStateError("rebuttal evidence must include an independence group distinct from counterevidence")
        elif evidence_ids:
            raise CognitiveStateError("accepted counterevidence must not include rebuttal evidence")
        record = {
            "disposition": disposition,
            "reason": reason.strip(),
            "resolution_evidence_ids": evidence_ids,
            "recorded_at": _now(),
        }
        resolutions[counter_evidence_id] = record
        self._event("counterevidence_resolved", {
            "claim_id": claim_id,
            "counter_evidence_id": counter_evidence_id,
            "disposition": disposition,
            "resolution_evidence_ids": evidence_ids,
        })
        return dict(record)

    def revise_evidence(self, evidence_id: str, content: str, source: str | None = None,
                        independence_group: str | None = None) -> list[str]:
        if evidence_id not in self.data["evidence"]:
            raise CognitiveStateError(f"unknown evidence: {evidence_id}")
        if not isinstance(content, str) or not content.strip():
            raise CognitiveStateError("revised evidence content must be non-empty")
        if source is not None and (not isinstance(source, str) or not source.strip()):
            raise CognitiveStateError("revised evidence source must be a non-empty string when supplied")
        if independence_group is not None and (
            not isinstance(independence_group, str) or not independence_group.strip()
        ):
            raise CognitiveStateError(
                "revised evidence independence_group must be a non-empty string when supplied"
            )
        evidence = self.data["evidence"][evidence_id]
        previous_revision = evidence["revision"]
        next_source = source if source is not None else evidence["source"]
        next_group = independence_group if independence_group is not None else evidence["independence_group"]
        recorded_at = _now()
        history = evidence.setdefault("history", [{
            "revision": previous_revision,
            "content": evidence["content"],
            "source": evidence["source"],
            "independence_group": evidence["independence_group"],
            "recorded_at": evidence.get("updated_at", evidence.get("created_at", recorded_at)),
            "change": "history_initialized_from_existing_record",
        }])
        history.append({
            "revision": previous_revision + 1,
            "content": content,
            "source": next_source,
            "independence_group": next_group,
            "recorded_at": recorded_at,
            "change": "revised",
        })
        evidence["content"] = content
        evidence["source"] = next_source
        evidence["independence_group"] = next_group
        evidence["revision"] = previous_revision + 1
        evidence["updated_at"] = recorded_at

        affected = {claim_id for claim_id, claim in self.data["claims"].items()
                    if evidence_id in claim["evidence_ids"]}
        changed = True
        while changed:
            changed = False
            for claim_id, claim in self.data["claims"].items():
                if claim_id not in affected and any(dep in affected for dep in claim["depends_on"]):
                    affected.add(claim_id)
                    changed = True
        for claim_id in affected:
            claim = self.data["claims"][claim_id]
            claim["reassessment_required"] = True
            invalidated_at = _now()
            invalidation_reason = f"evidence {evidence_id} revised; reassessment required"
            claim.setdefault("status_history", [{
                "revision": max(1, claim.get("revision", 1)),
                "status": claim.get("status", "unknown"),
                "reason": claim.get("reason", "legacy record"),
                "recorded_at": claim.get("updated_at", claim.get("created_at", invalidated_at)),
            }])
            claim["status"] = "unknown"
            claim["reason"] = invalidation_reason
            claim["revision"] += 1
            claim["updated_at"] = invalidated_at
            claim["status_history"].append({
                "revision": claim["revision"], "status": "unknown",
                "reason": invalidation_reason, "recorded_at": invalidated_at,
            })
        self._event("evidence_revised", {"evidence_id": evidence_id, "invalidated_claims": sorted(affected)})
        return sorted(affected)

    def reassess_claim(self, claim_id: str, reason: str) -> dict[str, Any]:
        """Explicitly acknowledge current evidence revisions after human review.

        This records review of the claim's current evidence set; it does not
        validate the claim or bypass dependency/counterevidence gates.
        """
        if claim_id not in self.data["claims"]:
            raise CognitiveStateError(f"unknown claim: {claim_id}")
        if not isinstance(reason, str) or not reason.strip():
            raise CognitiveStateError("reassessment reason must be non-empty")
        claim = self.data["claims"][claim_id]
        missing = [item for item in claim.get("evidence_ids", []) if item not in self.data["evidence"]]
        if missing:
            raise CognitiveStateError("cannot reassess with missing evidence: " + ", ".join(missing))
        reviewed = {item: self.data["evidence"][item].get("revision", 1) for item in claim.get("evidence_ids", [])}
        claim["evidence_revision_snapshot"] = reviewed
        claim["reassessment_required"] = False
        claim["reassessment"] = {"reason": reason.strip(), "evidence_revisions": dict(reviewed), "recorded_at": _now()}
        self._event("claim_reassessed", {"claim_id": claim_id, "reason": reason.strip(), "evidence_revisions": reviewed})
        return dict(claim["reassessment"])

    def evidence_integrity_report(self, claim_id: str) -> dict[str, Any]:
        """Report exact-content duplication and source independence without guessing truth."""
        if claim_id not in self.data["claims"]:
            raise CognitiveStateError(f"unknown claim: {claim_id}")
        claim = self.data["claims"][claim_id]
        fingerprints: dict[str, list[str]] = {}
        groups: dict[str, list[str]] = {}
        for evidence_id in claim.get("evidence_ids", []):
            evidence = self.data["evidence"].get(evidence_id)
            if not isinstance(evidence, dict):
                raise CognitiveStateError(f"claim references missing evidence: {evidence_id}")
            normalized = " ".join(unicodedata.normalize("NFKC", evidence["content"]).casefold().split())
            fingerprint = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
            fingerprints.setdefault(fingerprint, []).append(evidence_id)
            groups.setdefault(evidence["independence_group"], []).append(evidence_id)
        duplicate_clusters = [
            {"fingerprint": fingerprint, "evidence_ids": sorted(ids)}
            for fingerprint, ids in sorted(fingerprints.items()) if len(ids) > 1
        ]
        independence_groups = [
            {"independence_group": group, "evidence_ids": sorted(ids)}
            for group, ids in sorted(groups.items())
        ]
        independent_count = len(independence_groups)
        return {
            "claim_id": claim_id,
            "evidence_count": len(claim.get("evidence_ids", [])),
            "unique_content_count": len(fingerprints),
            "exact_duplicate_clusters": duplicate_clusters,
            "independence_groups": independence_groups,
            "independent_group_count": independent_count,
            "independent_support_assessment": (
                "multiple_independence_groups" if independent_count > 1
                else "single_or_no_independent_group"
            ),
            "limitations": [
                "content fingerprints detect exact normalized duplicates only, not paraphrases",
                "independence_group is an asserted provenance label, not cryptographic source authentication",
                "multiple groups do not by themselves prove correctness or causal validity",
            ],
        }

    def independence_report(self, claim_id: str) -> dict[str, Any]:
        if claim_id not in self.data["claims"]:
            raise CognitiveStateError(f"unknown claim: {claim_id}")
        claim = self.data["claims"][claim_id]
        groups = sorted({self.data["evidence"][item]["independence_group"] for item in claim["evidence_ids"]})
        return {"claim_id": claim_id, "evidence_count": len(claim["evidence_ids"]),
                "independence_groups": groups, "independent_group_count": len(groups),
                "assessment": "multiple_groups" if len(groups) > 1 else "single_or_no_group"}

    def propose_knowledge_transfer(
        self,
        source_claim_id: str,
        new_claim_id: str,
        target_scope: dict[str, str],
        new_evidence_ids: list[str],
        reason: str,
    ) -> dict[str, Any]:
        """Create a new candidate claim from prior knowledge using fresh evidence.

        This never copies the source claim's validation status. The new claim is
        always a candidate, must cite evidence already recorded for this task,
        and must explicitly cover every dimension of the source claim's scope.
        """
        if source_claim_id not in self.data["claims"]:
            raise CognitiveStateError(f"unknown source claim: {source_claim_id}")
        if not isinstance(new_claim_id, str) or not new_claim_id.strip():
            raise CognitiveStateError("new claim id must be a non-empty string")
        if new_claim_id in self.data["claims"]:
            raise CognitiveStateError(f"claim already exists: {new_claim_id}")
        if not isinstance(reason, str) or not reason.strip():
            raise CognitiveStateError("transfer reason must be a non-empty string")
        if not isinstance(target_scope, dict) or not target_scope or any(
            not isinstance(key, str) or not key.strip()
            or not isinstance(value, str) or not value.strip()
            for key, value in target_scope.items()
        ):
            raise CognitiveStateError("target_scope must map non-empty string dimensions to non-empty values")
        if not isinstance(new_evidence_ids, list) or not new_evidence_ids:
            raise CognitiveStateError("knowledge transfer requires fresh evidence ids")
        if len(set(new_evidence_ids)) != len(new_evidence_ids):
            raise CognitiveStateError("new evidence ids must be unique")
        if any(item not in self.data["evidence"] for item in new_evidence_ids):
            raise CognitiveStateError("knowledge transfer references missing new evidence")
        source = self.data["claims"][source_claim_id]
        if source.get("status") not in {"conditional", "validated"}:
            raise CognitiveStateError("only conditional or validated claims can be proposed for transfer")
        if set(new_evidence_ids) & set(source.get("evidence_ids", [])):
            raise CognitiveStateError("transferred claims must be supported by new task evidence, not source evidence")
        source_groups = {
            self.data["evidence"][item]["independence_group"]
            for item in source.get("evidence_ids", [])
        }
        new_groups = {
            self.data["evidence"][item]["independence_group"]
            for item in new_evidence_ids
        }
        if not (new_groups - source_groups):
            raise CognitiveStateError(
                "knowledge transfer requires at least one evidence source from an independence group "
                "not used by the source claim"
            )
        source_scope = source.get("scope") or {}
        if not source_scope:
            raise CognitiveStateError(
                "source claim has no declared scope; transfer applicability cannot be established"
            )
        unresolved_counterevidence = [
            item for item in source.get("counter_evidence_ids", [])
            if source.get("counter_evidence_resolutions", {}).get(item, {}).get("disposition") != "rebutted"
        ]
        if unresolved_counterevidence:
            raise CognitiveStateError(
                "source claim has unresolved counterevidence and cannot be transferred: "
                + ", ".join(unresolved_counterevidence)
            )
        if any(key not in target_scope for key in source_scope):
            raise CognitiveStateError("target scope must explicitly cover every source-scope dimension")
        mismatches = [key for key, value in source_scope.items() if target_scope[key] != value]
        if mismatches:
            raise CognitiveStateError("target scope conflicts with source claim dimensions: " + ", ".join(mismatches))
        dependencies = [self.data["claims"].get(item) for item in source.get("depends_on", [])]
        if any(not isinstance(item, dict) or item.get("status") != "validated" for item in dependencies):
            raise CognitiveStateError("source claim has unresolved dependencies and cannot be transferred")
        self.add_claim(
            new_claim_id,
            source["content"],
            evidence_ids=list(new_evidence_ids),
            scope=dict(target_scope),
        )
        created = self.data["claims"][new_claim_id]
        created["transfer"] = {
            "source_claim_id": source_claim_id,
            "source_status_at_transfer": source["status"],
            "source_scope": dict(source_scope),
            "target_scope": dict(target_scope),
            "source_independence_groups": sorted(source_groups),
            "new_independence_groups": sorted(new_groups),
            "independent_group_overlap": sorted(source_groups & new_groups),
            "reason": reason.strip(),
            "recorded_at": _now(),
            "status_inherited": False,
        }
        self._event("knowledge_transfer_proposed", {
            "source_claim_id": source_claim_id,
            "new_claim_id": new_claim_id,
            "new_evidence_ids": list(new_evidence_ids),
            "target_scope": dict(target_scope),
        })
        return self.snapshot()["claims"][new_claim_id]

    def find_reusable_knowledge(self, query: str, limit: int = 10,
                                target_scope: dict[str, str] | None = None) -> dict[str, Any]:
        """Retrieve prior evidence-backed claims without promoting them to facts.

        Matching is deterministic lexical overlap, not semantic inference. Only
        conditional/validated claims with intact provenance and currently
        usable dependencies are returned; every result carries its caveats.
        """
        if not isinstance(query, str) or not query.strip():
            raise CognitiveStateError("knowledge query must be a non-empty string")
        if type(limit) is not int or limit < 1 or limit > 100:
            raise CognitiveStateError("knowledge retrieval limit must be an integer from 1 to 100")

        def tokens(value: str) -> set[str]:
            result: set[str] = set()
            chunks = re.findall(r"[A-Za-z0-9]+|[\u3400-\u4dbf\u4e00-\u9fff]+", value.casefold())
            for chunk in chunks:
                if re.fullmatch(r"[\u3400-\u4dbf\u4e00-\u9fff]+", chunk):
                    if len(chunk) == 1:
                        result.add(chunk)
                    result.update(chunk[index:index + 2] for index in range(len(chunk) - 1))
                elif len(chunk) > 1:
                    result.add(chunk)
            return result

        if target_scope is not None and (
            not isinstance(target_scope, dict)
            or not target_scope
            or any(not isinstance(key, str) or not key.strip()
                   or not isinstance(value, str) or not value.strip()
                   for key, value in target_scope.items())
        ):
            raise CognitiveStateError("target_scope must be a non-empty mapping of non-empty string dimensions and values")
        query_tokens = tokens(query)
        if not query_tokens:
            raise CognitiveStateError("knowledge query must contain at least one searchable token")
        matches = []
        excluded = {"candidate": 0, "unknown": 0, "rejected": 0, "invalid_provenance": 0,
                    "scope_mismatch": 0, "scope_unverified": 0}
        for claim_id, claim in self.data["claims"].items():
            if claim.get("status") not in {"conditional", "validated"}:
                excluded[claim.get("status", "unknown")] = excluded.get(claim.get("status", "unknown"), 0) + 1
                continue
            unresolved_counterevidence = [
                item for item in claim.get("counter_evidence_ids", [])
                if claim.get("counter_evidence_resolutions", {}).get(item, {}).get("disposition") != "rebutted"
            ]
            if unresolved_counterevidence:
                excluded["counterevidence_unresolved"] = excluded.get("counterevidence_unresolved", 0) + 1
                continue
            current_revisions = {item: self.data["evidence"].get(item, {}).get("revision", 1) for item in claim.get("evidence_ids", [])}
            if claim.get("reassessment_required", False) or current_revisions != claim.get("evidence_revision_snapshot", current_revisions):
                excluded["evidence_reassessment_required"] = excluded.get("evidence_reassessment_required", 0) + 1
                continue
            evidence_items = [self.data["evidence"].get(item) for item in claim.get("evidence_ids", [])]
            if not evidence_items or any(
                not isinstance(item, dict)
                or not all(isinstance(item.get(field), str) and item[field].strip()
                           for field in ("content", "source", "independence_group"))
                for item in evidence_items
            ):
                excluded["invalid_provenance"] += 1
                continue
            dependencies = [self.data["claims"].get(item) for item in claim.get("depends_on", [])]
            if any(not isinstance(dep, dict) or dep.get("status") != "validated" for dep in dependencies):
                excluded["invalid_provenance"] += 1
                continue
            claim_scope = claim.get("scope") or {}
            scope_assessment = "not_requested"
            if target_scope is not None:
                if not claim_scope or set(claim_scope) != set(target_scope):
                    excluded["scope_unverified"] += 1
                    continue
                mismatches = [key for key, value in target_scope.items() if claim_scope.get(key) != value]
                if mismatches:
                    excluded["scope_mismatch"] += 1
                    continue
                scope_assessment = "exact_declared_scope_match"
            searchable = " ".join(
                [claim.get("content", ""), claim.get("reason", "")]
                + [item["content"] for item in evidence_items]
            )
            matched = query_tokens & tokens(searchable)
            if not matched:
                continue
            matches.append({
                "claim_id": claim_id,
                "content": claim["content"],
                "status": claim["status"],
                "reason": claim.get("reason", ""),
                "scope": dict(claim_scope),
                "scope_assessment": scope_assessment,
                "status_history": list(claim.get("status_history", [])),
                "matched_terms": sorted(matched),
                "match_ratio": round(len(matched) / len(query_tokens), 6),
                "evidence": [{
                    "evidence_id": item["id"],
                    "source": item["source"],
                    "independence_group": item["independence_group"],
                    "revision": item.get("revision", 1),
                } for item in evidence_items],
                "depends_on": list(claim.get("depends_on", [])),
                "reuse_rule": (
                    "conditional: treat as a hypothesis and revalidate in the new task"
                    if claim["status"] == "conditional"
                    else "validated in its original scope only; verify applicability before transfer"
                ),
            })
        matches.sort(key=lambda item: (-item["match_ratio"], -len(item["matched_terms"]), item["claim_id"]))
        return {
            "query": query,
            "matching_method": "deterministic lexical token overlap; not semantic similarity",
            "returned_count": min(len(matches), limit),
            "total_matching_count": len(matches),
            "excluded_claim_counts": excluded,
            "results": matches[:limit],
            "target_scope": dict(target_scope) if target_scope is not None else None,
            "transfer_boundary": "retrieval is advisory; it does not alter candidate generation or validate claims in a new task; scope matching checks only declared dimensions, missing dimensions are excluded as unverified, and cross-domain applicability is not established",
        }

    def record_strategy_experience(self, *, mission_id: str, trigger: str, action: str,
                                   context: dict[str, Any], outcome: str,
                                   before_fingerprint: str | None = None,
                                   after_fingerprint: str | None = None,
                                   assessment: dict[str, Any] | None = None,
                                   trial_id: str | None = None) -> dict[str, Any]:
        """Append an auditable, non-authoritative observation about a strategy trial."""
        if not all(isinstance(value, str) and value.strip()
                   for value in (mission_id, trigger, action, outcome)):
            raise CognitiveStateError("strategy experience identity, trigger, action, and outcome must be non-empty")
        if outcome not in {"effective", "ineffective", "inconclusive"}:
            raise CognitiveStateError("strategy experience outcome must be effective, ineffective, or inconclusive")
        if not isinstance(context, dict) or (assessment is not None and not isinstance(assessment, dict)):
            raise CognitiveStateError("strategy experience context and assessment must be objects")
        try:
            safe_context = json.loads(json.dumps(context, ensure_ascii=False))
            safe_assessment = json.loads(json.dumps(assessment or {}, ensure_ascii=False))
        except (TypeError, ValueError) as exc:
            raise CognitiveStateError("strategy experience context and assessment must be JSON serializable") from exc
        if trial_id is not None and (not isinstance(trial_id, str) or not trial_id.strip()):
            raise CognitiveStateError("strategy experience trial_id must be a non-empty string when supplied")
        effective_trial_id = trial_id or f"{trigger}:{action}"
        if any(item.get("mission_id") == mission_id and item.get("trial_id") == effective_trial_id
               for item in self.data.setdefault("strategy_experiences", [])):
            raise CognitiveStateError("duplicate strategy experience trial for this mission")
        record = {
            "experience_id": f"strategy:{len(self.data['strategy_experiences']) + 1}",
            "mission_id": mission_id, "trial_id": effective_trial_id,
            "trigger": trigger, "action": action,
            "context": safe_context, "outcome": outcome, "assessment": safe_assessment,
            "before_fingerprint": before_fingerprint,
            "after_fingerprint": after_fingerprint,
            "recorded_at": _now(),
            "authority": "observational_only_requires_target_task_revalidation",
        }
        self.data["strategy_experiences"].append(record)
        self._event("strategy_experience_recorded", {
            "experience_id": record["experience_id"], "mission_id": mission_id,
            "trigger": trigger, "action": action, "outcome": outcome,
        })
        return dict(record)

    def find_strategy_experiences(self, trigger: str, context: dict[str, Any] | None = None) -> dict[str, Any]:
        """Summarize prior strategy trials; never treats historical success as proof."""
        if not isinstance(trigger, str) or not trigger.strip():
            raise CognitiveStateError("strategy trigger must be a non-empty string")
        if context is not None and not isinstance(context, dict):
            raise CognitiveStateError("strategy context must be an object")
        context_matches = []
        for item in self.data.get("strategy_experiences", []):
            if item.get("trigger") != trigger:
                continue
            recorded_context = item.get("context", {})
            if context is not None and any(recorded_context.get(key) != value for key, value in context.items()):
                continue
            context_matches.append(dict(item))
        # Legacy assessments may depend on holdout-selected survivors. Preserve for audit only.
        matches = [item for item in context_matches if item.get("assessment", {}).get("assessment_version") == 2]
        excluded_legacy_count = len(context_matches) - len(matches)
        by_action = {}
        for item in matches:
            summary = by_action.setdefault(item["action"], {"missions": set(), "effective": 0,
                                                               "ineffective": 0, "inconclusive": 0})
            summary["missions"].add(item["mission_id"])
            summary[item["outcome"]] += 1
        recommendations = []
        for action, summary in sorted(by_action.items()):
            independent_missions = len(summary["missions"])
            recommendations.append({
                "action": action, "independent_mission_count": independent_missions,
                "effective_trials": summary["effective"],
                "ineffective_trials": summary["ineffective"],
                "inconclusive_trials": summary["inconclusive"],
                "historical_signal": (
                    "repeated_positive_signal_candidate_for_revalidation"
                    if independent_missions >= 2 and summary["effective"] > summary["ineffective"]
                    else "repeated_negative_signal_candidate_for_replacement"
                    if independent_missions >= 2 and summary["ineffective"] > summary["effective"]
                    else "insufficient_or_mixed_evidence"
                ),
                "effectiveness_rate": round(
                    summary["effective"] / max(1, summary["effective"] + summary["ineffective"]), 6
                ),
                "automatic_adoption": False,
            })
        recommendations.sort(key=lambda item: (-item["independent_mission_count"],
                                                -item["effective_trials"], item["action"]))
        return {"trigger": trigger, "matched_experience_count": len(matches),
                "excluded_legacy_experience_count": excluded_legacy_count,
                "independent_mission_count": len({item["mission_id"] for item in matches}),
                "experiences": matches, "action_signals": recommendations,
                "policy_eligible_assessment_version": 2,
                "boundary": "only version-2 training-only assessments inform policy; legacy outcomes remain auditable but are excluded; historical outcomes are observational and cannot establish causality or be auto-adopted without target-task revalidation"}

    def snapshot(self) -> dict[str, Any]:
        return json.loads(json.dumps(self.data, ensure_ascii=False))

    def summary(self) -> dict[str, Any]:
        counts = {status: 0 for status in sorted(CLAIM_STATUSES)}
        for claim in self.data["claims"].values():
            counts[claim["status"]] = counts.get(claim["status"], 0) + 1
        strategy_experiences = self.data.get("strategy_experiences", [])
        return {"revision": self.data["revision"], "evidence_count": len(self.data["evidence"]),
                "claim_count": len(self.data["claims"]), "claim_status_counts": counts,
                "strategy_experience_count": len(strategy_experiences),
                "strategy_experience_mission_count": len({item.get("mission_id") for item in strategy_experiences}),
                "event_count": len(self.data["events"])}
