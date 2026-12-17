"""Authorization-preserving retrieval-to-Native-answer integration.

This composes an existing validated corpus retriever with the Native
Transformer evidence answerer. Retrieval is never treated as proof that an
answer is correct: generated text remains an unverified candidate.
"""
from __future__ import annotations

import hashlib
import math
from collections.abc import Callable, Mapping
from typing import Any

from .native_evidence import EvidenceRecord
from .native_evidence_prompt import (
    EVIDENCE_ANSWER_PROMPT_TEMPLATE_ID,
    EVIDENCE_ANSWER_PROMPT_TEMPLATE_SHA256,
)


class NativeEvidenceRAGError(ValueError):
    """Invalid retrieval-to-answer integration contract."""


_QUALIFIED_PIPELINE_TOKEN = object()


def _validate_evidence_sft_checkpoint(path: str) -> str:
    """Require a completed evidence-conditioned SFT checkpoint before qualified RAG serving."""
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("PyTorch is required to validate an evidence-SFT checkpoint") from exc

    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    checkpoint_digest = digest.hexdigest()

    try:
        payload = torch.load(path, map_location="meta", weights_only=True)
    except Exception as exc:
        raise NativeEvidenceRAGError(
            "evidence-SFT checkpoint is not a valid restricted Native checkpoint"
        ) from exc
    if not isinstance(payload, Mapping) or payload.get("schema") != "adgi-native-transformer-checkpoint-v1":
        raise NativeEvidenceRAGError("evidence-SFT checkpoint has an unsupported Native checkpoint schema")

    metadata = payload.get("tokenizer_metadata")
    state = payload.get("training_state")
    if not isinstance(metadata, Mapping):
        raise NativeEvidenceRAGError("evidence-SFT checkpoint is missing tokenizer training metadata")
    if not isinstance(state, Mapping):
        raise NativeEvidenceRAGError("evidence-SFT checkpoint is missing training_state")
    if metadata.get("objective") != "native-evidence-conditioned-answer-sft-v1":
        raise NativeEvidenceRAGError("checkpoint objective is not native evidence-conditioned answer SFT")
    if metadata.get("loss_scope") != "answer-completion-only; evidence-is-context-only":
        raise NativeEvidenceRAGError("evidence-SFT checkpoint has an unsupported loss scope")
    if metadata.get("context_channel") != "evidence":
        raise NativeEvidenceRAGError("evidence-SFT checkpoint must declare the evidence context channel")
    if (
        metadata.get("prompt_template_id") != EVIDENCE_ANSWER_PROMPT_TEMPLATE_ID
        or metadata.get("prompt_template_sha256") != EVIDENCE_ANSWER_PROMPT_TEMPLATE_SHA256
    ):
        raise NativeEvidenceRAGError(
            "evidence-SFT checkpoint prompt template identity does not match the serving prompt"
        )

    for field in ("pretrained_checkpoint_sha256", "dataset_sha256"):
        value = metadata.get(field)
        if (
            not isinstance(value, str) or len(value) != 64
            or any(char not in "0123456789abcdef" for char in value)
        ):
            raise NativeEvidenceRAGError(
                f"evidence-SFT metadata {field} must be a lowercase SHA-256 digest"
            )

    for field in ("pretrained_global_step", "example_count"):
        value = metadata.get(field)
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise NativeEvidenceRAGError(f"evidence-SFT metadata {field} must be a positive integer")

    train_ids = metadata.get("train_example_ids")
    validation_ids = metadata.get("validation_example_ids")
    if (
        not isinstance(train_ids, list) or not train_ids
        or not isinstance(validation_ids, list) or not validation_ids
        or any(not isinstance(item, str) or not item for item in train_ids + validation_ids)
        or len(set(train_ids + validation_ids)) != len(train_ids) + len(validation_ids)
        or len(train_ids) + len(validation_ids) != metadata["example_count"]
    ):
        raise NativeEvidenceRAGError(
            "evidence-SFT train/validation example manifest is incomplete or overlapping"
        )

    completed_epochs = state.get("completed_epochs")
    global_step = state.get("global_step")
    if isinstance(completed_epochs, bool) or not isinstance(completed_epochs, int) or completed_epochs <= 0:
        raise NativeEvidenceRAGError("evidence-SFT checkpoint must contain at least one completed epoch")
    if isinstance(global_step, bool) or not isinstance(global_step, int) or global_step <= 0:
        raise NativeEvidenceRAGError("evidence-SFT checkpoint must contain at least one optimizer step")
    if (
        state.get("partial_epoch") is True
        or state.get("checkpoint_kind") == "partial_inference_snapshot"
        or state.get("resume_supported") is False
    ):
        raise NativeEvidenceRAGError(
            "partial inference snapshots cannot qualify as evidence-SFT serving checkpoints"
        )
    return checkpoint_digest


class LongContextSourceRetriever:
    """Source-isolated lexical evidence adapter over an ingested LongContextRuntime source."""

    retrieval_method = "long_context_source_lexical_overlap"

    def __init__(
        self,
        runtime: Any,
        *,
        source_id: str,
        source_sha256: str,
        domain: str,
        trusted_scope: Mapping[str, str],
        authorize_source: Callable[[Mapping[str, str], str, str], bool],
    ) -> None:
        source = getattr(runtime, "sources", {}).get(source_id)
        if source is None or getattr(source, "sha256", None) != source_sha256:
            raise NativeEvidenceRAGError("long-context source identity or digest does not match runtime state")
        if not callable(getattr(runtime, "retrieve_evidence", None)) or not callable(
            getattr(runtime, "get_evidence_bytes", None)
        ):
            raise TypeError("runtime must expose source-scoped evidence retrieval")
        if not callable(authorize_source):
            raise TypeError("authorize_source callback is required")
        self.runtime = runtime
        self.source_id = source_id
        self.source_sha256 = source_sha256
        self.domain = domain
        self.trusted_scope = dict(trusted_scope)
        self.authorize_source = authorize_source

    def __call__(
        self, *, query: str, domain: str, knowledge_kind: str,
        entities: list[str], limit: int, trusted_scope,
        authorization_required: bool,
    ):
        if authorization_required is not True:
            raise PermissionError("long-context source retrieval requires authorization")
        if dict(trusted_scope) != self.trusted_scope:
            raise PermissionError("trusted scope does not match the source-bound retrieval scope")
        if domain != self.domain:
            raise ValueError("requested domain does not match the source-bound retrieval domain")
        source = self.runtime.sources.get(self.source_id)
        if source is None or source.sha256 != self.source_sha256:
            raise NativeEvidenceRAGError("long-context source changed or was evicted")
        if self.authorize_source(
            dict(self.trusted_scope), self.source_id, self.source_sha256
        ) is not True:
            raise PermissionError("current authorization denied the long-context source")
        spans = self.runtime.retrieve_evidence(
            query, top_k=limit, source_ids=(self.source_id,),
        )
        query_terms = self.runtime._terms(query)
        from .foundation_retrieval import FoundationRetrievalHit

        hits = []
        for span in spans:
            raw = self.runtime.get_evidence_bytes(span)
            content = raw.decode("utf-8", errors="strict")
            overlap = len(query_terms & self.runtime._terms(content))
            if overlap <= 0:
                continue
            evidence = EvidenceRecord(
                record_id=(
                    f"longctx-{self.source_sha256[:16]}-"
                    f"{span.byte_start}-{span.byte_end}"
                ),
                content=content,
                source_ref=(
                    f"adgi-context://{self.source_id}/sha256/{self.source_sha256}"
                    f"#bytes={span.byte_start}-{span.byte_end}"
                ),
                domain=self.domain,
                verification_status="candidate",
                version=self.source_sha256,
            )
            hits.append(FoundationRetrievalHit(
                evidence=evidence,
                score=float(overlap),
                topic="long_context_source",
                task_type="source_span",
            ))
        return hits


class NativeEvidenceRAGPipeline:
    """Retrieve authorized evidence and pass it to the Native evidence answerer.

    The same host authorization callback must be bound to both this pipeline
    and the answerer. The pipeline checks before dispatch; the answerer checks
    again immediately before materializing evidence into model context.

    Qualified serving is created through from_checkpoint(). Direct construction
    requires an explicit allow_unqualified_answerer=True smoke-test opt-in.
    """

    def __init__(
        self,
        retriever: Any,
        answerer: Any,
        *,
        domain: str,
        trusted_scope: Mapping[str, str],
        authorize_evidence: Callable[[EvidenceRecord], bool],
        allow_unqualified_answerer: bool = False,
        _qualification_token: Any = None,
        _qualified_checkpoint_digest: str | None = None,
    ) -> None:
        if not isinstance(allow_unqualified_answerer, bool):
            raise TypeError("allow_unqualified_answerer must be a boolean")
        if _qualification_token is not None and _qualification_token is not _QUALIFIED_PIPELINE_TOKEN:
            raise NativeEvidenceRAGError("invalid private evidence-SFT qualification token")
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
        if _qualification_token is _QUALIFIED_PIPELINE_TOKEN:
            if (
                not isinstance(_qualified_checkpoint_digest, str)
                or len(_qualified_checkpoint_digest) != 64
                or any(char not in "0123456789abcdef" for char in _qualified_checkpoint_digest)
                or getattr(answerer, "checkpoint_sha256", None) != _qualified_checkpoint_digest
            ):
                raise NativeEvidenceRAGError(
                    "qualified pipeline requires the exact checkpoint digest validated by the serving factory"
                )
            self.answerer_qualification_status = "qualified_evidence_sft_checkpoint"
        elif allow_unqualified_answerer:
            self.answerer_qualification_status = "unqualified_smoke_only"
        else:
            raise NativeEvidenceRAGError(
                "direct pipeline construction is unqualified; use from_checkpoint() "
                "or explicitly set allow_unqualified_answerer=True for smoke tests"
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
        require_evidence_sft: bool = True,
    ) -> "NativeEvidenceRAGPipeline":
        """Load a completed evidence-SFT checkpoint and bind its answerer to the host ACL.

        Set require_evidence_sft=False only for explicitly unqualified smoke tests.
        """
        from .native_evidence_answerer import NativeTransformerEvidenceAnswerer

        if not isinstance(require_evidence_sft, bool):
            raise TypeError("require_evidence_sft must be a boolean")
        expected_digest = (
            _validate_evidence_sft_checkpoint(checkpoint_path)
            if require_evidence_sft else None
        )
        answerer = NativeTransformerEvidenceAnswerer.from_checkpoint(
            checkpoint_path,
            device=device,
            max_new_tokens=max_new_tokens,
            authorization_check=authorize_evidence,
        )
        if expected_digest is not None and getattr(answerer, "checkpoint_sha256", None) != expected_digest:
            raise NativeEvidenceRAGError(
                "checkpoint changed between evidence-SFT qualification and answerer loading"
            )
        return cls(
            retriever,
            answerer,
            domain=domain,
            trusted_scope=trusted_scope,
            authorize_evidence=authorize_evidence,
            allow_unqualified_answerer=not require_evidence_sft,
            _qualification_token=(
                _QUALIFIED_PIPELINE_TOKEN if require_evidence_sft else None
            ),
            _qualified_checkpoint_digest=expected_digest,
        )

    def answer_from_long_source(
        self,
        runtime: Any,
        *,
        source_id: str,
        raw_bytes: bytes,
        question: str,
        knowledge_kind: str,
        authorize_source: Callable[[Mapping[str, str], str, str], bool],
        session_id: str | None = None,
        entities: list[str] | None = None,
        limit: int = 5,
    ) -> dict[str, Any]:
        """Process a long source through all runtime windows, then answer from exact source spans.

        This is bounded-window source processing plus evidence retrieval, not
        dense global attention. The source is ACL-checked before any model work.
        """
        if not isinstance(raw_bytes, bytes):
            raise TypeError("raw_bytes must be bytes")
        if not isinstance(source_id, str) or not source_id.strip():
            raise ValueError("source_id must be a non-empty string")
        if not callable(authorize_source):
            raise TypeError("authorize_source callback is required")
        if session_id is not None and session_id != source_id:
            raise NativeEvidenceRAGError(
                "long-source RAG requires a source-isolated session_id equal to source_id"
            )
        # A document's CMR state must not inherit another document's memory.
        session_id = source_id
        runtime_model = getattr(runtime, "model", None)
        answer_model = getattr(self.answerer, "model", None)
        if runtime_model is None or runtime_model is not answer_model:
            raise ValueError("long-context runtime must use the exact same Native model instance as the answerer")
        source_digest = hashlib.sha256(raw_bytes).hexdigest()
        if authorize_source(dict(self.trusted_scope), source_id, source_digest) is not True:
            raise PermissionError("current authorization denied the long-context source before model processing")
        if source_id in getattr(runtime, "sources", {}):
            raise NativeEvidenceRAGError("source_id already exists; use a fresh immutable source identity")
        source = runtime.process_bytes(
            source_id, raw_bytes, session_id=session_id,
        )
        if source.sha256 != source_digest:
            raise NativeEvidenceRAGError("processed source digest differs from the authorized source digest")
        retriever = LongContextSourceRetriever(
            runtime,
            source_id=source_id,
            source_sha256=source.sha256,
            domain=self.domain,
            trusted_scope=self.trusted_scope,
            authorize_source=authorize_source,
        )
        result = self.answer(
            question,
            knowledge_kind=knowledge_kind,
            entities=entities,
            limit=limit,
            retriever=retriever,
        )
        result["long_context"] = {
            "source_id": source.source_id,
            "source_sha256": source.sha256,
            "source_byte_length": len(source.raw_bytes),
            "source_token_count": source.token_count,
            "processed_chunk_count": len(source.spans),
            "all_source_bytes_preserved": (
                b"".join(runtime.get_evidence_bytes(span) for span in source.spans)
                == source.raw_bytes
            ),
            "all_source_tokens_processed": sum(
                span.token_end - span.token_start for span in source.spans
            ) == source.token_count,
            "retrieval_scope": "exact_source_id_only",
            "attention_semantics": "bounded_windows_not_dense_global_attention",
        }
        if not result["long_context"]["all_source_bytes_preserved"] or not result[
            "long_context"
        ]["all_source_tokens_processed"]:
            raise NativeEvidenceRAGError("long-context source coverage verification failed")
        return result

    def answer(
        self,
        question: str,
        *,
        knowledge_kind: str,
        entities: list[str] | None = None,
        limit: int = 5,
        retriever: Any | None = None,
    ) -> dict[str, Any]:
        active_retriever = self.retriever if retriever is None else retriever
        if not callable(active_retriever):
            raise TypeError("retriever override must be callable")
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

        hits = active_retriever(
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

        context_selection = None
        selected_records = records
        selector = getattr(self.answerer, "select_evidence_for_context", None)
        if callable(selector):
            context_selection = selector(question=question.strip(), evidence=records)
            if not isinstance(context_selection, Mapping) or not isinstance(
                context_selection.get("records"), list
            ):
                raise NativeEvidenceRAGError("Native evidence context selector returned an invalid response")
            selected_records = context_selection["records"]
            selected_ids = set(context_selection.get("selected_record_ids", ()))
            for metadata in hit_metadata:
                metadata["selected_for_context"] = metadata["record_id"] in selected_ids

        generated = self.answerer(question=question.strip(), evidence=selected_records)
        if not isinstance(generated, Mapping) or not isinstance(generated.get("answer_text"), str):
            raise NativeEvidenceRAGError("Native evidence answerer returned an invalid response")
        return {
            "status": (
                "answer_candidate_generated" if selected_records
                else "no_evidence_answer_candidate" if not records
                else "no_evidence_fit_answer_candidate"
            ),
            "answer_text": generated["answer_text"],
            "retrieval": {
                "method": getattr(active_retriever, "retrieval_method", type(active_retriever).__name__),
                "hit_count": len(records),
                "context_selected_hit_count": len(selected_records),
                "hits": hit_metadata,
                "context_excluded_record_ids": (
                    list(context_selection.get("excluded_record_ids", ()))
                    if context_selection is not None else []
                ),
                "context_output_reserve_tokens": (
                    context_selection.get("output_reserve_tokens")
                    if context_selection is not None else None
                ),
                "context_available_evidence_token_budget": (
                    context_selection.get("available_evidence_token_budget")
                    if context_selection is not None else None
                ),
            },
            "generation": dict(generated),
            "answerer_qualification_status": self.answerer_qualification_status,
            "epistemic_status": "unverified_model_generated_candidate",
            "independent_answer_verification_required": True,
            "external_capability_dispatch": False,
            "world_state_mutated": False,
        }
