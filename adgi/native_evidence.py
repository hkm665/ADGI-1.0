"""Evidence normalization for Native Transformer cognitive-context consumption.

This adapter starts AFTER an authorized retrieval provider has returned records.
It does not perform vector search, ACL checks, or claim that retrieval itself is
semantic understanding. It validates freshness/scope metadata and encodes evidence
through ADGI's existing six-channel cognitive-context interface.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Iterable, Optional

from .cognitive_context import CognitiveContextItem, encode_cognitive_context
from .native_transformer import ByteTokenizer


@dataclass(frozen=True)
class EvidenceRecord:
    record_id: str
    content: str
    source_ref: str
    domain: str
    verification_status: str
    observed_at: Optional[str] = None
    version: Optional[str] = None
    valid_from: Optional[str] = None
    valid_until: Optional[str] = None
    spatial_scope: Optional[str] = None
    subject_scope: Optional[str] = None


def _parse_time(value: str, field: str) -> datetime:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a non-empty ISO-8601 timestamp")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError(f"{field} must be a valid ISO-8601 timestamp") from exc
    if parsed.tzinfo is None:
        raise ValueError(f"{field} must include a timezone")
    return parsed.astimezone(timezone.utc)


def _parse_date(value: Optional[str], field: str):
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be null or an ISO date")
    from datetime import date
    try:
        return date.fromisoformat(value)
    except ValueError as exc:
        raise ValueError(f"{field} must be a valid ISO date") from exc


def build_evidence_context(
    records: Iterable[EvidenceRecord],
    *,
    as_of: str,
    authorized: bool,
    tokenizer=None,
    max_context_tokens: Optional[int] = None,
    domain: Optional[str] = None,
    spatial_scope: Optional[str] = None,
    subject_scope: Optional[str] = None,
    max_age_seconds: Optional[int] = None,
) -> dict:
    """Normalize authorized retrieval hits into provenance-labelled model context.

    Expired/not-yet-valid and out-of-scope records are excluded. Contradicted
    records are rejected. Unverified/candidate records remain explicitly untrusted
    candidates; only verified records receive the verified trust label.
    """
    if authorized is not True:
        raise PermissionError("caller must complete current ACL/authorization checks before context assembly")
    for field, value in (("domain", domain), ("spatial_scope", spatial_scope), ("subject_scope", subject_scope)):
        if value is not None and (not isinstance(value, str) or not value.strip()):
            raise ValueError(f"{field} must be null or a non-empty string")
    now = _parse_time(as_of, "as_of")
    now_date = now.date()
    if max_age_seconds is not None and (isinstance(max_age_seconds, bool) or not isinstance(max_age_seconds, int) or max_age_seconds <= 0):
        raise ValueError("max_age_seconds must be a positive integer when supplied")
    tokenizer = tokenizer or ByteTokenizer()
    selected = []
    seen = set()
    for record in records:
        if not isinstance(record, EvidenceRecord):
            raise TypeError("records must contain EvidenceRecord instances")
        for field in ("record_id", "content", "source_ref", "domain", "verification_status"):
            value = getattr(record, field)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{field} must be a non-empty string")
        if record.record_id in seen:
            raise ValueError(f"duplicate evidence record_id: {record.record_id}")
        seen.add(record.record_id)
        if not isinstance(record.verification_status, str) or record.verification_status not in {"unverified", "candidate", "corroborated", "verified", "contradicted"}:
            raise ValueError("unsupported evidence verification_status")
        if record.verification_status == "contradicted":
            raise ValueError(f"contradicted evidence cannot enter model context: {record.record_id}")
        observed = _parse_time(record.observed_at, "observed_at") if record.observed_at is not None else None
        valid_from = _parse_date(record.valid_from, "valid_from")
        valid_until = _parse_date(record.valid_until, "valid_until")
        if observed is not None and observed > now:
            continue
        if max_age_seconds is not None and (observed is None or (now - observed).total_seconds() > max_age_seconds):
            continue
        if valid_from and now_date < valid_from:
            continue
        if valid_until and now_date > valid_until:
            continue
        if domain is not None and record.domain != domain:
            continue
        if spatial_scope is not None and record.spatial_scope not in {None, spatial_scope}:
            continue
        if subject_scope is not None and record.subject_scope not in {None, subject_scope}:
            continue
        selected.append((record, observed))
    selected.sort(key=lambda pair: (
        0 if pair[0].verification_status == "verified" else 1,
        -(pair[1].timestamp()) if pair[1] is not None else float("inf"),
        pair[0].record_id,
    ))
    items = []
    for record, _ in selected:
        trust = "verified" if record.verification_status == "verified" else "candidate"
        metadata = [
            f"record_id={record.record_id}",
            f"domain={record.domain}",
            f"verification={record.verification_status}",
            "observed_at=" + (record.observed_at or "unknown"),
            f"version={record.version or 'unspecified'}",
            f"valid_from={record.valid_from or 'unspecified'}",
            f"valid_until={record.valid_until or 'unspecified'}",
            f"spatial_scope={record.spatial_scope or 'unspecified'}",
            f"subject_scope={record.subject_scope or 'unspecified'}",
            f"source_ref={record.source_ref}",
        ]
        items.append(CognitiveContextItem(
            channel="evidence",
            text="[" + "; ".join(metadata) + "] " + record.content,
            source_ref=record.source_ref,
            trust=trust,
        ))
    encoded = encode_cognitive_context(items, tokenizer)
    if max_context_tokens is not None:
        if isinstance(max_context_tokens, bool) or not isinstance(max_context_tokens, int) or max_context_tokens <= 0:
            raise ValueError("max_context_tokens must be a positive integer")
        if len(encoded["input_ids"]) > max_context_tokens:
            raise ValueError("evidence context exceeds max_context_tokens; reduce retrieval set without truncating provenance")
    return {
        "input_ids": encoded["input_ids"],
        "type_ids": encoded["type_ids"],
        "attention_mask": [1] * len(encoded["input_ids"]),
        "provenance": encoded["provenance"],
        "selected_record_ids": [record.record_id for record, _ in selected],
        "excluded_count": len(seen) - len(selected),
        "token_count": len(encoded["input_ids"]),
        "schema": "adgi-native-evidence-context-v1",
    }
