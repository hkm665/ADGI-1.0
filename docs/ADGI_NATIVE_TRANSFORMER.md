# ADGI Native Transformer — executable architecture baseline

## Status and truth boundary

This change introduces an executable, randomly initialized decoder-only Transformer
architecture and numerical smoke tests. It is **not pretrained, not trained, and not
evidence of useful Chinese understanding**. No checkpoint or language-quality claim
is made. It gives ADGI an owned neural architecture instead of treating an external
chat API as its language engine. The native Transformer and the provider-backed NLP serving path are currently separate: NLPSystem calls the configured LanguageProvider (normally the OpenAI-compatible adapter), and does not load or invoke an ADGI-native Transformer checkpoint.

## Integration status and required bridge

The native Transformer is **not yet the serving model behind NLPSystem**. The current boundary is:

- NLPSystem -> LanguageProvider -> configured OpenAI-compatible serving endpoint.
- Native training -> ADGI checkpoint -> native Transformer generate() API.

Do not describe the native Transformer as the model currently understanding user conversations. A future native provider adapter must not be enabled until all of these are implemented and tested:

1. A checkpoint-backed loader that validates model and tokenizer schema/version and fails closed on incompatible artifacts.
2. A deterministic prompt/response protocol for Chinese multi-turn input, including provenance-labelled context and an explicit semantic-frame output contract.
3. Bounded generation, EOS handling, context-window accounting, timeout/cancellation and malformed-output handling.
4. A parser/validator that treats generated JSON as untrusted candidate data; no capability selection, policy approval or side effects.
5. The live ten-scenario benchmark and held-out Chinese evaluation against the same cases used for external providers, with per-case results and latency.
6. A comparative acceptance gate showing when the native model is usable; until then the external provider remains the serving path and native model status remains research-only.

## Implemented

- Deterministic UTF-8 byte tokenizer (reserved PAD/BOS/EOS/UNK); lossless but
  inefficient bootstrap tokenizer, not the final learned subword tokenizer.
- Multi-layer decoder-only Transformer.
- Grouped-query self-attention (GQA), causal masking and PyTorch SDPA.
- Rotary position embeddings (RoPE).
- Pre-norm residual blocks and RMSNorm.
- SwiGLU feed-forward network.
- Optional tied token embedding/output projection.
- Shifted next-token cross entropy, autograd and greedy generation.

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

    python -m unittest tests.test_native_transformer -v

Tests cover tensor shapes, causal non-leakage, finite loss, gradient flow, bounded
plain and context-conditioned generation, combined context/text window limits, and Chinese UTF-8 round-trip. They do not validate convergence or language
skill.

## Mandatory gates before calling this an LLM

1. Compare attention/loss against independent references; test padding masks, mixed
   precision, deterministic seeds and checkpoint round-trip.
2. Build a learned, versioned subword tokenizer; report vocabulary coverage.
3. Build streaming/sharded corpus ingestion, deduplication, data provenance/licensing,
   train/validation/test isolation, optimizer schedule, gradient clipping, AMP,
   accumulation, checkpoint/resume and metrics.
4. Add parameter/FLOP/memory estimation and scale experiments. Select size only after
   accelerator memory and data volume are measured.
5. Add ADGI task/constraint/evidence/uncertainty objectives after base LM numerical
   stability; expose each loss separately for ablation.
6. Evaluate on human-reviewed held-out Chinese tasks with contamination controls,
   calibration, abstention and multi-turn tests.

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


## Typed-record LCSI pretraining path

Use `python -m adgi.native_lcsi_pretrain --data corpus.jsonl --output checkpoint.pt` for the dedicated typed-state path. Each JSONL row contains a document `id`, target `text`, and a non-empty `cognitive_state` array. Each state record has a bounded integer `type_id` and non-empty `text`. The loader emits separate `cognitive_state_input_ids`, `cognitive_state_type_ids`, and `cognitive_state_attention_mask` tensors with shape `[batch, records, tokens]`; state records are not flattened into generic context prefixes.

Train/validation partitioning groups duplicate target documents after Unicode NFKC, whitespace, and case normalization so the same target cannot appear in both partitions. Repeated state facts may legitimately be shared across distinct target documents; grouping every shared fact would collapse corpora containing common policies into one partition. The BPE tokenizer is fitted only on the training partition's target and state text; validation text and records are excluded from tokenizer training. Its byte budget is allocated per document, preventing documents with many state records from monopolizing the sample. The checkpoint records the exact training document IDs, byte budget, sampling seed, and SHA-256 fingerprint of the tokenizer sample used for tokenizer fitting. Unseen-state generalization must be measured separately with a benchmark that explicitly holds out state concepts.

For a matched teacher-forced ablation on the same model weights and held-out batches, call `adgi.native_lcsi_eval.evaluate_lcsi_ablation(model, batches)`. It reports paired per-example NLL deltas, token accuracy and the exact denominator for LCSI-on versus LCSI-off. This is a diagnostic, not a free-generation reasoning benchmark or a significance test. For a paired free-generation task benchmark, call `adgi.native_lcsi_eval.evaluate_lcsi_generation(model, examples, tokenizer=tokenizer, max_new_tokens=..., cognitive_state_mode=...)` with held-out `{id, prompt, expected, records}` examples. It compares greedy outputs with the same checkpoint/prompt/decoding budget, reporting exact match and character F1 per condition. These are surface metrics for the supplied task set, not semantic judging or broad language-understanding proof. Raw expected/generated text is omitted by default; set `include_text=True` only when the evaluation data policy permits retaining per-case text. Use independently authored, contamination-controlled tasks.

This is an experimental data/optimizer integration path, not evidence that LCSI improves task performance. It does not currently authenticate source licenses, privacy approvals, or provenance claims for JSONL rows. Use only data approved for the intended training purpose, and require matched no-LCSI / pooled / cross-attention ablations on held-out tasks before making capability claims.
