"""Explicit bridge from NLP semantic candidates into ADGI's existing cognitive ledger.

This bridge records provenance as evidence and creates a *candidate* claim only.
It never validates claims, promotes facts, or authorizes reuse.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

from .cognition import CognitiveStateStore


class NLPMemoryBridgeError(ValueError):
    """Invalid or unsafe NLP-to-memory bridge request."""


def _canonical(value: Any) -> str:
    try:
        return json.dumps(value, ensure_ascii=False, sort_keys=True,
                          separators=(",", ":"), allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise NLPMemoryBridgeError("candidate payload must be finite JSON") from exc


def _identifier(prefix: str, *parts: str) -> str:
    digest = hashlib.sha256("\0".join(parts).encode("utf-8")).hexdigest()
    return f"{prefix}-{digest[:32]}"


def record_nlp_candidate(
    store: CognitiveStateStore,
    *,
    conversation_id: str,
    turn_id: str,
    interpretation_id: str,
    raw_text: str,
    semantic_frame: Mapping[str, Any],
    provider: str,
    model: str,
    prompt_version: str,
    scope: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Persist one model interpretation as provenance evidence + candidate claim.

    The raw utterance is retained in the evidence payload for traceability. The
    semantic frame is explicitly marked as model-generated and unverified.
    Repeated calls for the same interpretation are idempotent.
    """
    required = {
        "conversation_id": conversation_id,
        "turn_id": turn_id,
        "interpretation_id": interpretation_id,
        "raw_text": raw_text,
        "provider": provider,
        "model": model,
        "prompt_version": prompt_version,
    }
    if any(not isinstance(value, str) or not value.strip() for value in required.values()):
        raise NLPMemoryBridgeError("all identity, source, and raw-text fields must be non-empty strings")
    if not isinstance(semantic_frame, Mapping) or not semantic_frame:
        raise NLPMemoryBridgeError("semantic_frame must be a non-empty object")
    safe_scope = dict(scope or {"conversation_id": conversation_id})
    if (not safe_scope or any(not isinstance(k, str) or not k.strip()
                              or not isinstance(v, str) or not v.strip()
                              for k, v in safe_scope.items())):
        raise NLPMemoryBridgeError("scope must map non-empty string dimensions to non-empty string values")

    frame_json = _canonical(dict(semantic_frame))
    evidence_payload = {
        "schema_version": "adgi-nlp-candidate-evidence-v1",
        "conversation_id": conversation_id,
        "turn_id": turn_id,
        "interpretation_id": interpretation_id,
        "raw_text": raw_text,
        "semantic_frame": json.loads(frame_json),
        "epistemic_status": "model_generated_candidate_not_verified_fact",
        "provider": provider,
        "model": model,
        "prompt_version": prompt_version,
    }
    evidence_content = _canonical(evidence_payload)
    evidence_id = _identifier("nlp-evidence", conversation_id, interpretation_id)
    claim_id = _identifier("nlp-claim", conversation_id, interpretation_id)

    snapshot = store.snapshot()
    existing_evidence = evidence_id in snapshot["evidence"]
    existing_claim = claim_id in snapshot["claims"]
    if existing_evidence or existing_claim:
        if not (existing_evidence and existing_claim):
            raise NLPMemoryBridgeError("cognitive ledger contains a partial prior NLP candidate; manual repair required")
        if snapshot["evidence"][evidence_id]["content"] != evidence_content:
            raise NLPMemoryBridgeError("interpretation identity was reused with different content; immutable candidate conflict")
        return {
            "status": "already_recorded",
            "evidence_id": evidence_id,
            "claim_id": claim_id,
            "claim_status": snapshot["claims"][claim_id]["status"],
            "epistemic_status": "candidate_not_verified_fact",
            "automatic_validation": False,
        }

    source = f"nlp_candidate:{provider}:{model}:prompt={prompt_version}:sha256={hashlib.sha256(evidence_content.encode('utf-8')).hexdigest()}"
    store.add_evidence(
        evidence_id, evidence_content, source,
        independence_group=f"nlp_model:{provider}:{model}",
    )
    store.add_claim(
        claim_id,
        "Unverified NLP interpretation candidate: " + frame_json,
        evidence_ids=[evidence_id],
        scope=safe_scope,
    )
    return {
        "status": "recorded",
        "evidence_id": evidence_id,
        "claim_id": claim_id,
        "claim_status": store.snapshot()["claims"][claim_id]["status"],
        "epistemic_status": "candidate_not_verified_fact",
        "automatic_validation": False,
        "evidence_digest": hashlib.sha256(evidence_content.encode("utf-8")).hexdigest(),
        "scope": safe_scope,
    }


def record_nlp_candidate_from_path(path: str | Path, **kwargs: Any) -> dict[str, Any]:
    """Open the existing CognitiveStateStore and record a non-authoritative candidate."""
    if not str(path).strip():
        raise NLPMemoryBridgeError("cognitive_state_path must be non-empty")
    return record_nlp_candidate(CognitiveStateStore(path), **kwargs)
