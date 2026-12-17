"""Authorization-preserving retrieval-to-Native-answer integration.

This composes an existing validated corpus retriever with the Native
Transformer evidence answerer. Retrieval is never treated as proof that an
answer is correct: generated text remains an unverified candidate.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from typing import Any

from .native_evidence import EvidenceRecord


class NativeEvidenceRAGError(ValueError):
    """Invalid retrieval-to-answer integration contract."""


class NativeEvidenceRAGPipeline:
    """Retrieve authorized evidence and pass it to the Native evidence answerer.

    The same host authorization callback must be bound to both this pipeline
    and the answerer. The pipeline checks before dispatch; the answerer checks
    again immediately before materializing evidence into model context.
    """

    def __init__(
        self,
        retriever: Any,
        answerer: Any,
        *,
        domain: str,
        trusted_scope: Mapping[str, str],
        authorize_evidence: Callable[[EvidenceRecord], bool],
    ) -> None:
        if not callable(retriever):
            raise TypeError("retriever must be callable")
        if not callable(answerer):
            raise TypeError("answerer must be callable")
        if not isinstance(domain, str) or not domain.strip():
            raise ValueError("domain must be a non-empty string")
        if (
            not isinstance(trusted_scope, Mapping)
            or not trusted_scope
            or any(
                not isinstance(key, str) or not key.strip()
                or not isinstance(value, str) or not value.strip()
                for key, value in trusted_scope.items()
            )
        ):
            raise ValueError("trusted_scope must contain non-empty string dimensions")
        if not callable(authorize_evidence):
            raise TypeError("authorize_evidence callback is required")
        if getattr(answerer, "authorization_check", None) is not authorize_evidence:
            raise ValueError(
                "the identical authorization callback must be bound to the Native evidence answerer"
            )
        self.retriever = retriever
        self.answerer = answerer
        self.domain = domain
        self.trusted_scope = dict(trusted_scope)
        self.authorize_evidence = authorize_evidence

    @classmethod
    def from_checkpoint(
        cls,
        retriever: Any,
        checkpoint_path: str,
        *,
        domain: str,
        trusted_scope: Mapping[str, str],
        authorize_evidence: Callable[[EvidenceRecord], bool],
        device: str = "cpu",
        max_new_tokens: int = 192,
    ) -> "NativeEvidenceRAGPipeline":
        """Load a verified Native base checkpoint and bind its answerer to the same ACL callback."""
        from .native_evidence_answerer import NativeTransformerEvidenceAnswerer

        answerer = NativeTransformerEvidenceAnswerer.from_checkpoint(
            checkpoint_path,
            device=device,
            max_new_tokens=max_new_tokens,
            authorization_check=authorize_evidence,
        )
        return cls(
            retriever,
            answerer,
            domain=domain,
            trusted_scope=trusted_scope,
            authorize_evidence=authorize_evidence,
        )

    def answer(
        self,
        question: str,
        *,
        knowledge_kind: str,
        entities: list[str] | None = None,
        limit: int = 5,
    ) -> dict[str, Any]:
        if not isinstance(question, str) or not question.strip():
            raise ValueError("question must be a non-empty string")
        if not isinstance(knowledge_kind, str) or not knowledge_kind.strip():
            raise ValueError("knowledge_kind must be a non-empty string")
        if entities is None:
            entities = []
        if not isinstance(entities, list) or any(
            not isinstance(item, str) or not item.strip() for item in entities
        ):
            raise ValueError("entities must be a list of non-empty strings")
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 20:
            raise ValueError("limit must be an integer from 1 to 20")

        hits = self.retriever(
            query=question.strip(),
            domain=self.domain,
            knowledge_kind=knowledge_kind,
            entities=list(entities),
            limit=limit,
            trusted_scope=dict(self.trusted_scope),
            authorization_required=True,
        )
        if not isinstance(hits, (list, tuple)):
            raise NativeEvidenceRAGError("retriever must return a list or tuple of evidence hits")

        records: list[EvidenceRecord] = []
        hit_metadata: list[dict[str, Any]] = []
        seen: set[str] = set()
        for hit in hits:
            evidence = getattr(hit, "evidence", None)
            if not isinstance(evidence, EvidenceRecord):
                raise NativeEvidenceRAGError("every retrieval hit must contain an EvidenceRecord")
            if evidence.record_id in seen:
                raise NativeEvidenceRAGError("retriever returned duplicate evidence record IDs")
            seen.add(evidence.record_id)
            score = getattr(hit, "score", None)
            if isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(float(score)):
                raise NativeEvidenceRAGError("retrieval hit score must be finite")
            if self.authorize_evidence(evidence) is not True:
                raise PermissionError(
                    f"current authorization denied evidence record {evidence.record_id!r}"
                )
            records.append(evidence)
            hit_metadata.append({
                "record_id": evidence.record_id,
                "score": float(score),
                "topic": getattr(hit, "topic", None),
                "task_type": getattr(hit, "task_type", None),
                "source_ref": evidence.source_ref,
                "verification_status": evidence.verification_status,
            })

        generated = self.answerer(question=question.strip(), evidence=records)
        if not isinstance(generated, Mapping) or not isinstance(generated.get("answer_text"), str):
            raise NativeEvidenceRAGError("Native evidence answerer returned an invalid response")
        return {
            "status": "answer_candidate_generated" if records else "no_evidence_answer_candidate",
            "answer_text": generated["answer_text"],
            "retrieval": {
                "method": getattr(self.retriever, "retrieval_method", type(self.retriever).__name__),
                "hit_count": len(records),
                "hits": hit_metadata,
            },
            "generation": dict(generated),
            "epistemic_status": "unverified_model_generated_candidate",
            "independent_answer_verification_required": True,
            "external_capability_dispatch": False,
            "world_state_mutated": False,
        }
