"""Conservative resolution of expert evidence references against ADGI's cognitive ledger.

Resolution proves that a referenced ledger record exists and that its current
revision agrees with its append-only history. It does not prove that the source
is truthful, independent in fact, or supports the expert's claim.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any

from .cognition import CognitiveStateStore

EVIDENCE_REF_PREFIX = "cognitive:evidence:"
MAX_EVIDENCE_REFERENCE_BYTES = 512


class ExpertEvidenceResolutionError(ValueError):
    """Raised when an evidence-resolution request violates its contract."""


def _canonical(value: Any) -> bytes:
    try:
        return json.dumps(
            value, ensure_ascii=False, sort_keys=True,
            separators=(",", ":"), allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError, UnicodeEncodeError) as exc:
        raise ExpertEvidenceResolutionError(
            "evidence record must contain finite UTF-8 JSON"
        ) from exc


@dataclass(frozen=True)
class EvidenceResolution:
    reference: str
    status: str
    reason: str
    evidence_id: str | None = None
    revision: int | None = None
    record_digest: str | None = None
    source: str | None = None
    independence_group: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "reference": self.reference,
            "status": self.status,
            "reason": self.reason,
            "evidence_id": self.evidence_id,
            "revision": self.revision,
            "record_digest": self.record_digest,
            "source": self.source,
            "independence_group": self.independence_group,
        }


class CognitiveEvidenceResolver:
    """Resolve only explicit cognitive:evidence:<id> references.

    The resolver snapshots the store per call. It rejects missing records,
    malformed metadata, and current/history divergence. A resolved reference
    remains provenance metadata, never a truth certificate.
    """

    def __init__(self, store: CognitiveStateStore) -> None:
        if not isinstance(store, CognitiveStateStore):
            raise ExpertEvidenceResolutionError(
                "store must be a CognitiveStateStore"
            )
        self._store = store

    def resolve(self, reference: str) -> EvidenceResolution:
        if not isinstance(reference, str) or not reference.strip():
            raise ExpertEvidenceResolutionError(
                "evidence reference must be a non-empty string"
            )
        try:
            reference_size = len(reference.encode("utf-8"))
        except UnicodeEncodeError as exc:
            raise ExpertEvidenceResolutionError(
                "evidence reference must be valid UTF-8"
            ) from exc
        if reference_size > MAX_EVIDENCE_REFERENCE_BYTES:
            raise ExpertEvidenceResolutionError(
                "evidence reference exceeds the size limit"
            )
        if not reference.startswith(EVIDENCE_REF_PREFIX):
            return EvidenceResolution(
                reference, "unresolved", "unsupported_reference_scheme",
            )
        reference_target = reference[len(EVIDENCE_REF_PREFIX):]
        if "@" not in reference_target:
            return EvidenceResolution(
                reference, "invalid", "evidence_reference_must_pin_revision",
            )
        evidence_id, revision_text = reference_target.rsplit("@", 1)
        if (not evidence_id or evidence_id.strip() != evidence_id
                or not revision_text.isascii() or not revision_text.isdigit()
                or revision_text.startswith("0")):
            return EvidenceResolution(
                reference, "invalid", "malformed_cognitive_evidence_reference",
            )
        requested_revision = int(revision_text)
        snapshot = self._store.snapshot()
        evidence_map = snapshot.get("evidence")
        if not isinstance(evidence_map, dict):
            return EvidenceResolution(
                reference, "invalid", "cognitive_ledger_evidence_map_malformed",
                evidence_id=evidence_id,
            )
        record = evidence_map.get(evidence_id)
        if record is None:
            return EvidenceResolution(
                reference, "not_found", "evidence_record_not_found",
                evidence_id=evidence_id,
            )
        if not isinstance(record, dict) or record.get("id") != evidence_id:
            return EvidenceResolution(
                reference, "invalid", "evidence_record_identity_mismatch",
                evidence_id=evidence_id,
            )
        for field in ("content", "source", "independence_group"):
            if not isinstance(record.get(field), str) or not record[field].strip():
                return EvidenceResolution(
                    reference, "invalid", f"evidence_record_{field}_missing",
                    evidence_id=evidence_id,
                )
        revision = record.get("revision")
        if type(revision) is not int or revision < 1:
            return EvidenceResolution(
                reference, "invalid", "evidence_revision_invalid",
                evidence_id=evidence_id,
            )
        if revision != requested_revision:
            return EvidenceResolution(
                reference, "stale", "referenced_evidence_revision_is_not_current",
                evidence_id=evidence_id, revision=revision,
            )
        history = record.get("history")
        if not isinstance(history, list) or not history:
            return EvidenceResolution(
                reference, "invalid", "evidence_history_missing",
                evidence_id=evidence_id, revision=revision,
            )
        expected_revision = 1
        for item in history:
            if (not isinstance(item, dict)
                    or type(item.get("revision")) is not int
                    or item.get("revision") != expected_revision):
                return EvidenceResolution(
                    reference, "invalid", "evidence_history_revision_sequence_invalid",
                    evidence_id=evidence_id, revision=revision,
                )
            if any(not isinstance(item.get(field), str) or not item[field].strip()
                   for field in ("content", "source", "independence_group")):
                return EvidenceResolution(
                    reference, "invalid", "evidence_history_entry_malformed",
                    evidence_id=evidence_id, revision=revision,
                )
            expected_revision += 1
        latest = history[-1]
        if (revision != latest["revision"]
                or record["content"] != latest["content"]
                or record["source"] != latest["source"]
                or record["independence_group"] != latest["independence_group"]):
            return EvidenceResolution(
                reference, "stale", "current_evidence_differs_from_latest_history",
                evidence_id=evidence_id, revision=revision,
            )
        body = {
            "id": evidence_id,
            "content": record["content"],
            "source": record["source"],
            "independence_group": record["independence_group"],
            "revision": revision,
            "history": history,
        }
        digest = hashlib.sha256(_canonical(body)).hexdigest()
        return EvidenceResolution(
            reference=reference,
            status="resolved",
            reason="ledger_record_exists_and_current_revision_matches_history",
            evidence_id=evidence_id,
            revision=revision,
            record_digest=digest,
            source=record["source"],
            independence_group=record["independence_group"],
        )

    def resolve_many(self, references: list[str]) -> list[EvidenceResolution]:
        if not isinstance(references, list):
            raise ExpertEvidenceResolutionError(
                "evidence references must be a list"
            )
        if len(references) > 32:
            raise ExpertEvidenceResolutionError(
                "evidence reference count exceeds the limit"
            )
        return [self.resolve(reference) for reference in references]
