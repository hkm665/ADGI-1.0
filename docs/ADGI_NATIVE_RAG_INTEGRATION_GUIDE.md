# ADGI Native retrieval and long-source answering integration

This guide describes the explicit host integration added to the ADGI public API. It does not enable external actions or infer authorization from a model response.

## 1. Build the authorized corpus retriever

The lexical baseline accepts only the validated `training_eligible.jsonl` corpus. Its authorization callback receives the authenticated scope and each source row. The scope must come from the trusted host, not request text.

```python
from adgi.foundation_retrieval import FoundationCorpusRetriever
from adgi.native_rag import NativeEvidenceRAGPipeline
from adgi.nlp_system import NLPSystem

trusted_scope = {
    # Resolve these from the authenticated server principal.
    "tenant_id": authenticated_tenant_id,
    "subject": authenticated_subject_id,
}

def authorize_corpus(scope, row):
    return acl_service.can_read_foundation_record(scope, row)

def authorize_evidence(record):
    return acl_service.can_read_source_ref(trusted_scope, record.source_ref)

retriever = FoundationCorpusRetriever(
    "data/foundation/training_eligible.jsonl",
    authorize=authorize_corpus,
)

pipeline = NativeEvidenceRAGPipeline.from_checkpoint(
    retriever,
    "artifacts/native-evidence-sft-checkpoint.pt",
    domain="software",
    trusted_scope=trusted_scope,
    authorize_evidence=authorize_evidence,
    device="cuda",
)

system = NLPSystem.from_environment(evidence_pipeline=pipeline)
result = system.answer_with_evidence(
    "How do I configure feature X?",
    knowledge_kind="configuration",
    entities=["feature X"],
    limit=5,
)
```

Direct `NativeEvidenceRAGPipeline(...) ` construction is not a qualified serving path: it requires the explicit `allow_unqualified_answerer=True` opt-in and marks every result `unqualified_smoke_only`. Production hosts should use `from_checkpoint()` with the default strict evidence-SFT gate.

The serving factory requires a completed checkpoint produced by `scripts/train_native_evidence_sft.py`. It validates the evidence-conditioned objective, answer-only loss scope, evidence context channel, source/data digests, disjoint train/validation example manifest, and completed training state. Ordinary base checkpoints and partial inference snapshots are rejected. `require_evidence_sft=False` is reserved for explicitly unqualified smoke tests and must not be used for production serving.

The same `authorize_evidence` function object is bound to the Native answerer and the pipeline. The pipeline rechecks every returned evidence record before generation; the answerer rechecks again before building model context.

## 2. Use dense or hybrid retrieval when a qualified retriever checkpoint exists

The same pipeline accepts any retriever that implements the existing authorized retrieval contract. For dense/hybrid retrieval, construct `NativeDenseCorpusRetriever` or `HybridFoundationRetriever` with:
- the same validated foundation corpus and ACL provider;
- the exact Native base checkpoint;
- a retrieval checkpoint bound to that base fingerprint;
- the matching tokenizer metadata.

Do not silently substitute random dense-head weights for a trained retrieval checkpoint. BM25-only retrieval is the explicit baseline when no qualified dense artifact exists.

## 3. Answer from a long source document

`NLPSystem.answer_from_long_source()` connects a long source to the same evidence answerer. The runtime must use the exact same model instance as the answerer.

```python
from adgi.long_context_runtime import LongContextRuntime

runtime = LongContextRuntime(
    pipeline.answerer.model,
    pipeline.answerer.tokenizer,
    chunk_tokens=1024,
)

def authorize_source(scope, source_id, source_sha256):
    return acl_service.can_ingest_and_read_source(
        scope, source_id, source_sha256
    )

result = system.answer_from_long_source(
    runtime,
    source_id=server_generated_immutable_source_id,
    raw_bytes=uploaded_document_bytes,
    question="What does the document say about feature X?",
    knowledge_kind="document_evidence",
    authorize_source=authorize_source,
    session_id=server_generated_immutable_source_id,
    limit=5,
)
```

The long-source RAG adapter binds the runtime session to the same immutable `source_id`; passing a shared conversation/session ID is rejected to prevent causal-memory state from crossing document boundaries. Call `runtime.release_source(source_id)` when the document is no longer needed. If multiple documents intentionally share a CMR session through the lower-level runtime API, release them together with `release_session(session_id)`; releasing one source from a shared CMR session fails closed.

The source ACL is checked against the exact SHA-256 before any model window runs, then checked again during source retrieval. Evidence retrieval is restricted to that exact source ID; unrelated sources in the same runtime are not searched. The source is processed through bounded windows and exact byte/token coverage is checked before returning.

## 4. Interpret the result correctly

- `answer_candidate_generated`: at least one authorized evidence span was supplied.
- `no_evidence_answer_candidate`: no matching evidence span was found. The answer text is still model-generated; it is not a guaranteed abstention.
- `no_evidence_fit_answer_candidate`: retrieval returned hits, but none fit the context budget as whole provenance-bearing records; the answerer received the explicit no-evidence marker.
- `epistemic_status=unverified_model_generated_candidate`: every generated answer needs independent claim verification.
- `external_capability_dispatch=false` and `world_state_mutated=false`: this pipeline never executes tools or mutates external state.

The long-source path is bounded-window document processing plus source-scoped lexical evidence retrieval. It is not dense global attention, does not prove arbitrary-length multi-turn chat context, and does not qualify 128K/256K support. The ordinary Native provider remains bounded by its checkpoint's active context window.
