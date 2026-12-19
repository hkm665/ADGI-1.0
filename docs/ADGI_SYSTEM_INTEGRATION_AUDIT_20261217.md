# Historical ADGI system integration audit — 2026-12-17

**Historical snapshot only.** This audit describes candidate SHA `ac6ce7c724eb403e4d5394f0b17b5305b7efd0b1` and is not the current integration assessment. Use [the 2026-12-19 system integration audit](ADGI_SYSTEM_INTEGRATION_AUDIT_20261219.md) for the current code-bearing candidate review. Historical statuses and pending-test notes below must not be read as current-head status.

Reviewed candidate: `ac6ce7c724eb403e4d5394f0b17b5305b7efd0b1`
PR: #133 (Draft; not merged or released)

## Purpose

This audit distinguishes four different states that must not be conflated:

- **Implemented**: source code exists.
- **Callable**: a documented API, CLI or workflow can invoke it.
- **Integrated**: it participates in a coherent end-to-end ADGI user/training path.
- **Qualified**: exact-head tests, real artifacts/hardware and held-out quality evidence satisfy the declared acceptance gate.

A unit test for an isolated module proves neither system integration nor model capability.

## Confirmed integration map

| Capability | Current source-level connection | Status / missing link |
|---|---|---|
| Native Transformer + tokenizer + checkpoint | `native_pretrain.py` builds/trains Native checkpoints; `NativeTransformerLanguageProvider` loads a checkpoint; `NLPSystem.from_environment()` prefers `ADGI_NATIVE_CHECKPOINT`. | **Connected at provider/API level.** No trained checkpoint quality claim follows from this wiring. |
| Multi-turn NLP | `NLPSystem.process()` stores turns, builds context, calls `understand_text()`, and records an untrusted semantic candidate. | **Connected.** It intentionally does not verify facts, dispatch capabilities, mutate world state or execute tools. |
| NLP workflow handler | `capability_registry._nlp_system_process` calls `NLPSystem.from_environment()`. | **Connected for semantic-candidate processing.** It does not configure persistent causal-memory runtime or a retrieval-grounded answer pipeline by default. |
| Persistent causal memory | `NLPSystem` supports injected `CausalMemoryRuntime` plus a trusted host scope resolver; retrieval is used to form model cognitive context. | **Optional integration point only.** Default workflow handler supplies neither dependency; no ACL scope may be fabricated from user/model text. |
| LCSI read path | Native Transformer has opt-in cognitive-state input; Native language provider encodes retrieved memory/context records and supplies LCSI tensors. | **Connected when enabled and supplied with state.** Not default-on; trained benefit/ablation remains a separate qualification. |
| Long-context request processing | `LongContextRuntime.process_request()` admits a canonical serialized request and processes bounded windows with evidence spans; `FullContextComputer` has a generation adapter. | **Partially connected through an explicit long-source API, not the default chat path.** `NLPSystem.answer_from_long_source()` calls `LongContextRuntime.process_bytes()` on the complete source, retrieves evidence from the exact source ID only, and passes those spans to the Native evidence answerer. The runtime and answerer must share the exact same model instance; source authorization is checked before any model window runs and rechecked during retrieval. This is bounded-window long-document RAG, not dense global attention or proof of arbitrary 128K/256K chat context. The ordinary Native provider still fits/trims chat prompts to `model.config.max_seq_len`. `FullContextComputer` latent weights still need a verified training/checkpoint lifecycle before serving. |
| Foundation lexical retrieval | `FoundationCorpusRetriever` reads only validated `training_eligible.jsonl`, enforces provenance and invokes per-record ACL. | **Callable research/library API; not a default runtime handler.** |
| Native dense / hybrid retrieval | `NativeDenseCorpusRetriever` requires a base checkpoint, retrieval checkpoint and matching tokenizer metadata; `HybridFoundationRetriever` fuses BM25+dense results over the same ACL corpus. | **Callable with qualified artifacts; not default serving.** Dense retrieval quality is not established by having the retriever class. |
| Retrieval → Native evidence answer | Previously the retriever and `NativeTransformerEvidenceAnswerer` were separate components. This candidate adds `NativeEvidenceRAGPipeline`, composing retrieval, host ACL recheck and Native evidence-conditioned generation. | **New explicit public API integration.** `NativeEvidenceRAGPipeline.from_checkpoint()` loads the Native answerer; `NLPSystem.answer_with_evidence()` exposes the host-injected pipeline. `answer_from_long_source()` additionally connects exact long-source windowing and source-isolated evidence retrieval to the same answerer. It returns an unverified answer candidate, requires independent verification, and cannot dispatch external capabilities. Host ACL callbacks and the retriever remain explicit dependencies. Exact-head tests are pending. |
| Planner / verifier / executor | `nlp_task_pipeline` recalls and reconstructs plans, independently verifies them and simulates the caller-supplied declarative DSL. | **Connected for finite-state simulation only.** It explicitly does not turn model text into arbitrary external actions. |
| MoE | Native Transformer has an opt-in MoE FFN implementation. | **Not exposed through the canonical `native_pretrain.py` CLI at this candidate.** MoE + activation checkpointing is deliberately rejected pending a validated aux-loss/router-stat recompute contract. |
| EWC / approved replay | `train_native_transformer()` accepts EWC state/strength and approved replay buffer/count and persists their state in checkpoints. | **Training-function integration exists; canonical pretrain CLI does not expose this lifecycle.** Needs a separate verified-base continual-training entrypoint, not random-base pretraining flags. |
| LoRA | Adapter injection/save/load primitives exist. | **Not a complete Native adapter fine-tuning lifecycle.** Keep separate from random-initialized base pretraining; require verified base checkpoint and topology-bound resume. |
| Multi-round knowledge extraction | `native_pretrain.py` validates round manifests, prior ledger/checkpoint identity and explicit later-round resume transition. | **Connected to the Native pretraining CLI.** Semantic value across rounds still needs held-out measurement. |
| Version package / registry | Immutable version package and registry modules are present and exported from the package API. | **Library APIs exist; verify/complete the automatic post-training package → registry → promotion/rollback lifecycle.** Presence/export is not a release workflow. |

## High-priority integration work

1. **One serving orchestrator**: canonical request serialization and token admission → conversation/memory/retrieval (with host-resolved ACL) → Native interpretation/answer generation → independent claim verification → capability binding/planning. Long-source RAG now exists as an explicit path, but it is not yet unified with ordinary multi-turn chat. Side effects remain separately authorized and confirmed.
2. **Long-context serving**: connect a trained, identity-bound full-context/cross-window component to the actual provider path. Do not substitute sequential window execution or a random latent reducer for semantic continuity.
3. **Continual training entrypoint**: build a separate pretrained-base workflow that can load approved replay and EWC state, validate identities, train, checkpoint/resume and report old/new-task retention. Do not mix LoRA into base pretraining.
4. **MoE training lifecycle**: expose only after training CLI, checkpoint identity, router/aux-loss telemetry, resume and ablation gates are integrated.
5. **Post-training artifact lifecycle**: make checkpoint → tokenizer/base fingerprint → immutable version package → registry promotion/rollback a single auditable workflow.
6. **End-to-end value tests**: use a real trained checkpoint and approved corpus; test retrieval hit → authorized evidence → answer → independent claim verification, plus no-evidence abstention, conflicting evidence, ACL revocation and failure rollback.

## Non-negotiable safety and quality boundaries

- Model-generated semantic frames and answers remain candidates, not verified facts.
- Retrieval authorization is rechecked at materialization; a retriever result is not an ACL grant.
- No default external side-effect dispatch from generated language.
- Randomly initialized model smoke tests prove wiring only, not language capability.
- A 4,096-token active compute window, a 1M RoPE ceiling, or bounded windows do not establish 128K/256K semantic context capability.
- CPU tests do not establish 4 GiB GPU fit.
- Open PRs, cancelled workflows, and predecessor-SHA successes do not qualify the current candidate.

## Current implementation added during this audit

- Added `adgi/native_rag.py` and exported `NativeEvidenceRAGPipeline` from the package surface.
- Added `NativeEvidenceRAGPipeline.from_checkpoint()` to load the answerer from a Native checkpoint with the same host ACL callback.
- Added `NLPSystem.answer_with_evidence()` and `NLPSystem.answer_from_long_source()` as conversation-subsystem entry points; no trusted scope or permission is inferred from model/user text.
- Added source-ID-scoped retrieval to `LongContextRuntime.retrieve_evidence()` to prevent evidence from unrelated sources entering the answer context.
- Added `tests/test_native_rag.py` covering retrieval-to-generation wiring, ACL denial before model invocation, empty retrieval, callback identity, duplicate evidence rejection, checkpoint factory, NLPSystem API wiring, long-source multi-window processing, exact byte/token coverage and pre-inference source authorization.
- Added source-isolation and unknown-source rejection tests to `tests/test_long_context_runtime.py`.
- Added the focused test to the Native Transformer workflow and updated architecture reachability classification.
- Exact candidate SHA is recorded above. The new tests have not yet been run successfully on that exact SHA; no pass is claimed.

This is a living integration ledger. Each row must be updated from exact-source inspection and exact-head test evidence as integration work proceeds.
