# ADGI Native Transformer — executable architecture baseline

## Status and truth boundary

The initial architecture milestone introduced a randomly initialized decoder-only
Transformer. Subsequent work added a native pretraining pipeline, byte-level BPE
tokenizer, train/validation data path, token-balanced bilingual sampler, optimizer
and checkpoint lifecycle, generation evaluator, and an optional
`NativeTransformerLanguageProvider`. The default model and pretraining CLI depth is
12 Transformer layers; smaller diagnostic runs are not the language-quality baseline.

These are implementation and integration facts, **not evidence that the 12-layer
model has learned useful Chinese or English**. The OASST1 corpus remains an internal
research pilot, production training is not approved, and no production-quality
checkpoint has passed human-reviewed bilingual generation and held-out capability
acceptance. `NLPSystem.from_environment` selects an explicitly configured in-process
provider first; otherwise it selects the native provider when
`ADGI_NATIVE_CHECKPOINT` is set, and falls back to the OpenAI-compatible provider
when no native checkpoint is configured.

## Integration status and required bridge

The native Transformer is an **optional candidate provider**, not an accepted production-quality language model. The current boundary is:

- NLPSystem -> LanguageProvider -> explicitly configured in-process provider, otherwise native checkpoint when `ADGI_NATIVE_CHECKPOINT` is set, otherwise OpenAI-compatible provider.
- Native training -> ADGI checkpoint -> `NativeTransformerLanguageProvider` / native `generate()` API.

Do not infer language competence from provider wiring. Current implementation status:

1. **Checkpoint loading — implemented.** The loader validates model/checkpoint structure and restores the checkpoint-bound tokenizer metadata; incompatible artifacts fail closed.
2. **Prompt/output contracts — partial.** Semantic SFT and retrieval-plan paths share deterministic prompt builders and strict candidate-only validators. This is not yet a generally accepted Chinese multi-turn dialogue protocol.
3. **Generation — partially implemented.** Token limits, EOS handling, KV cache and context-window limits exist. The model API rejects an initial prompt that exceeds the available text window instead of silently dropping its prefix; callers must make any truncation explicit. `NativeTransformerLanguageProvider` budgets and compacts prior context before generation, and errors if the current utterance alone cannot fit. A serving-grade timeout/cancellation contract is still missing.
4. **Untrusted output handling — implemented for defined tasks.** Semantic-frame and retrieval-plan parsers validate candidate data and do not grant execution authority. This does not make arbitrary generated text safe to execute.
5. **Evaluation tooling — implemented; capability acceptance pending.** Held-out generation and task evaluators exist. The required 12-layer bilingual human review and per-case acceptance report have not passed.
6. **Production acceptance — not passed.** The native provider remains an optional research candidate; the external provider remains the default serving path.

## Implemented

- Deterministic byte-level BPE tokenizer fitted on the training partition and stored in checkpoint metadata; the legacy byte tokenizer remains available for fixtures and compatibility.
- Multi-layer decoder-only Transformer with a 12-layer default configuration.
- Grouped-query self-attention (GQA), causal masking and PyTorch SDPA.
- Rotary position embeddings (RoPE).
- Pre-norm residual blocks and RMSNorm.
- SwiGLU feed-forward network.
- Optional tied token embedding/output projection.
- Shifted next-token cross entropy, autograd, greedy/top-k/top-p generation and KV caching.
- Native AdamW training with warmup, gradient accumulation, finite-gradient rejection,
  checkpointed optimizer/RNG/DataLoader state, and epoch-boundary resume.
- Token-balanced Chinese/English block sampling with realized target-token exposure
  recorded in training history.
- Optional checkpoint-backed NativeTransformerLanguageProvider adapter.

## Tensor contract

For batch B, sequence T, model width D, query heads H, KV heads Hkv,
head width Dh=D/H and FFN width F:

1. Token IDs -> embedding X[B,T,D].
2. Q/K/V projections -> [B,H,T,Dh], [B,Hkv,T,Dh], [B,Hkv,T,Dh].
3. Apply RoPE to Q/K; repeat K/V across query-head groups.
4. Causal scaled dot-product attention; position t cannot observe positions >t.
5. X = X + GQA(RMSNorm(X)).
6. X = X + SwiGLU(RMSNorm(X)).
7. Final RMSNorm and vocabulary projection -> logits[B,T,V].
8. Shifted next-token cross entropy; labels -100 are ignored.

## Run

Install PyTorch, then run:

    python -m unittest discover -s tests -p 'test_native_transformer.py' -v

Tests cover tensor shapes, causal non-leakage, finite loss, gradient flow, bounded
plain and context-conditioned generation, combined context/text window limits, and Chinese UTF-8 round-trip. They do not validate convergence or language
skill.

## Remaining acceptance gates before calling this a capable language model

1. **Numerical and architecture coverage:** core causal-mask, padding, RoPE, GQA,
   checkpoint and gradient tests exist. Mixed-precision and distributed execution
   are not implemented; cross-hardware bitwise replay is not promised.
2. **Tokenizer quality:** byte-level BPE is implemented and versioned. Compare
   multilingual coverage and compression against 32K/44K BPE baselines before
   choosing a production vocabulary.
3. **Corpus quality and isolation:** train/validation splitting groups exact
   normalized content and complete shared-context bundles. Token-balanced bilingual
   sampling and exposure telemetry are implemented. Streaming/sharded ingestion,
   corpus-wide near-duplicate detection and a separately sealed pretraining test set
   remain incomplete; source/license approval remains corpus-specific.
4. **Training scale:** AdamW, warmup, accumulation, gradient clipping, finite-gradient
   checks and epoch-boundary checkpoint/RNG/DataLoader resume are implemented.
   AMP, distributed training, packed cross-document sequences and resource-scale
   benchmarking remain outstanding.
5. **ADGI cognitive objectives:** task/constraint/evidence/uncertainty objectives
   remain separate research tracks. They must not be used to bypass base language
   capability failures.
6. **Capability acceptance:** run the 12-layer baseline on an approved corpus, then
   inspect sufficient held-out Chinese and English generations for readability,
   coherence, repetition and generalization. Add human-reviewed multi-turn tasks,
   calibration, abstention and contamination controls. No such acceptance result is
   claimed by the current smoke/contract tests.

Do not add attention heads or rename Transformer parts merely to look ADGI-specific.
ADGI differentiation must be demonstrated by measurable cognitive training objectives,
memory interfaces and task/evidence representations. Dense/MoE decisions require
ablation evidence.


## Selective knowledge assimilation (ADGI model direction)

ADGI must not train by indiscriminately absorbing every available text. Continue the existing Native Transformer implementation and add a selective learning boundary:

- Transferable concepts and procedural skills may become curated parameter-learning candidates only after provenance, independent verification, human review, privacy, generalizability and deduplication gates.
- Version-specific facts/rules belong in versioned external knowledge; time-, place- and environment-dependent state belongs in dynamic stores; task/session facts belong in existing working memory/context.
- Mixed documents must be atomized and each atom routed independently. A deterministic router validates explicit atom metadata; it must not pretend to discover semantic boundaries or truth automatically.
- “Stable” is relative, not eternal. Keep source lineage, validity, supersession, contradiction and rollback history.
- Retrieval/context is not parameter learning. OGM memory reuse is not shared model context and does not remove model input tokens.
- Never update live weights from arbitrary conversation text or unverified model/executor output. Build a frozen, reviewed dataset and train through the existing `native_data` / `native_training` lifecycle with sealed holdouts and regression gates.

The full contract, routing rules, training bridge, evaluation matrix and delivery stages are specified in [ADGI Selective Knowledge Assimilation](ADGI_SELECTIVE_KNOWLEDGE_ASSIMILATION.md). The first deterministic implementation is `adgi/knowledge_assimilation.py`; it creates routing decisions and parameter-candidate manifests only. It does not yet atomize documents, train weights, or prove added language capability.


## Knowledge coverage and the knowledge-coverage paradox

Selective knowledge absorption must not starve the model of the semantic foundations needed to understand externally supplied knowledge. ADGI maintains separate capability-coverage and fact-content ledgers. The Native Transformer must learn language/domain primitives, entity and relation structures, units, temporal/spatial semantics, and evidence reasoning even when specific changing facts remain external.

At inference, the intended loop is: semantic parse → identify unknowns → formulate retrieval → fetch authorized versioned/dynamic evidence → interpret provenance/validity → reason over evidence in Native Transformer context → answer or abstain. External vector similarity only proposes candidate records; it is not semantic understanding or answer generation.

Three coupled channels are required: (1) parameter learning for reusable representations and reasoning operations; (2) contextual evidence use, where retrieved facts are processed by Native Transformer attention and hidden states; (3) continual consolidation, where verified reusable episodes become reviewed training candidates and are promoted only after held-out gains and regression gates.

Coverage must be demonstrated by tests, not by corpus size or successful retrieval alone. Evaluate semantic coverage, query formulation, retrieval recall, evidence-use accuracy, contradiction handling, freshness, compositional transfer, abstention and consolidation benefit. Compare parameter-only, retrieval-only and combined conditions.


## Selective knowledge data and evidence integration status

The selective-knowledge work now has two concrete integration points in the existing Native Transformer path:

- Reviewed parameter candidates can be passed through `adgi.native_data.build_knowledge_candidate_dataloaders`. It requires explicit caller authorization and source-license evidence, applies the deterministic knowledge router, prevents split-family and normalized-content leakage, and returns train/validation/sealed-test loaders compatible with `train_native_transformer`.
- Authorized retrieved evidence can be normalized by `adgi.native_evidence.build_evidence_context` into the existing six-channel cognitive prefix, specifically the `evidence` channel. The resulting token IDs, channel type IDs and attention mask can be passed directly to `ADGINativeTransformer.forward`. Provenance and validity metadata remain in the evidence text and provenance map; freshness windows are caller-defined.

The integration tests exercise a tiny controlled training run from reviewed atoms and a forward pass conditioned on retrieved evidence. They are pipeline integration tests only: they do not establish Chinese dialogue competence, retrieval query planning, answer correctness, or a trained production checkpoint. No existing pretraining corpus or model weights are changed automatically.


## Model-proposed retrieval planning

`adgi.native_retrieval` now defines a strict plan-generation task for the existing decoder-only Native Transformer. The model is prompted to choose `retrieve`, `no_retrieval`, or `clarify`; retrieval proposals are schema-validated and cannot carry authorization claims. A separately supplied trusted scope is passed to the provider, which must enforce current ACLs on every call.

The paired training loader masks prompt tokens from the causal loss and supervises only the JSON plan completion. It creates deterministic, leakage-grouped train/validation/sealed-test splits. This makes retrieval planning trainable through the existing Native Transformer optimizer/checkpoint lifecycle. It does not mean an untrained checkpoint already has this capability. Capability claims require training and held-out comparisons, including query quality, retrieval recall/precision, abstention and downstream evidence-use.


## Approved foundation corpus retrieval baseline

`adgi.foundation_retrieval.FoundationCorpusRetriever` supplies an initial BM25 lexical provider over the foundation corpus validator's `training_eligible.jsonl` output only. It refuses evaluation partitions, validates approved license/review/verification metadata, and requires a caller-owned per-record authorization callback on every retrieval. Hits are normalized to evidence records; if the source observation timestamp is unknown, the model is told it is unknown, and any caller-specified freshness window excludes such records. This is a safe lexical baseline, not a semantic embedding retriever.


The `generate_with_foundation_retrieval` integration connects planning, the ACL-checked foundation retriever, evidence normalization and a second Native Transformer generation call with evidence tokens in the cognitive prefix. Its result explicitly says `pipeline_integrated_not_quality_verified`; task-level accuracy and retrieval quality still require training and held-out evaluation.


The retrieval provider also verifies the validator-produced record schema, empty quarantine list, provenance, approved license, expert review, passed negative-case verification and canonical content hash before indexing. Its cached corpus rows are immutable between retrieval calls; the ACL callback receives a copy and is re-evaluated for every record on every query. Retrieval SFT now requires non-empty split-family lineage and records disjoint family hashes for train, validation and sealed test. A CLI integration test trains one step from a base checkpoint, reloads the resulting checkpoint and evaluates the sealed partition.


## Synthetic context experiment reproducibility adjustment

The five-seed context-conditioning and compositional experiments now use learning rate `0.006`, selected from the disjoint development-seed optimizer sweep (`0.003`, `0.006`, `0.012`). Acceptance seeds and acceptance thresholds are unchanged. This adjustment addresses observed CPU-platform numerical sensitivity: the previous Azure runner accepted all gates, while an AWS runner with the same PyTorch version produced one failed conditioning seed and one failed compositional seed. The next exact-head run must re-establish acceptance; this adjustment is not itself a pass and does not change the experiment's synthetic-only interpretation.
