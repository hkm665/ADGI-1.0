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

## Current architecture baseline

- Canonical ADGI research profile: **48 Transformer layers** (`NativeTransformerConfig.adgi_48l_profile()`).
- The 80-layer profile remains an experimental scale-up candidate only; it is not the active baseline. Expansion requires 48-layer training stability, gradient-flow, long-context, memory-fusion, throughput/latency and accelerator-memory evidence, followed by matched 48-vs-80 held-out ablations.
- Lightweight dataclass defaults remain intended for unit-test/smoke configurations; research runs must select the explicit 48-layer profile and record the full config in each checkpoint.

## Recursive adaptive-compute controller — proposed ADGI direction

The 48-layer stack is the stable parameterized base, while a recursive controller decides how much of that capacity a request should consume. "Dynamic depth" must not mean mutating the parameter graph during a live forward pass.

### Two distinct control loops

1. **Runtime compute-depth control (first implementation target):** execute the ordered 48-layer stack in six 8-layer stages. At each stage boundary, evaluate a learned halting controller and either stop with an intermediate exit head or continue. Candidate exit points are 8, 16, 24, 32, 40 and 48 layers. The first release should use conservative minimum depth (at least 16 layers) until early-exit heads are trained and calibrated; do not assume shallow exits are useful merely because they run.
2. **Recursive refinement (optional second mechanism):** if the final-stage controller detects unresolved uncertainty or conflicting evidence and budget remains, run a bounded refinement pass through a shared-weight subset of the existing blocks, then re-evaluate. Cap refinement passes (initial experiment: 1; hard maximum: 2), preserve the original state and provenance, and never permit an unbounded reasoning loop.
3. **Structural layer-count evolution (offline only):** changing the actual number of parameterized blocks is a separate architecture-search/checkpoint migration operation. It must not occur inside a request. Start at 48; only prune/grow after matched training and held-out comparisons demonstrate a quality/cost gain.

### Controller signals and decision rule

Do not let the model's verbal confidence or a single entropy value decide depth. Use a calibrated combination of:
- task-complexity features (reasoning steps, constraints, input length, required precision);
- token-distribution uncertainty and stability of predictions between stage exits;
- hidden-state change / representation convergence across successive stages;
- evidence sufficiency, source reliability, and unresolved contradiction/counterevidence from CMR;
- answerability / abstention likelihood;
- remaining latency, memory and energy budget.

The controller should emit an auditable decision record: chosen exit layer, signals, threshold/model version, estimated and actual compute, whether refinement ran, and reason for stopping. A hard compute budget always overrides a request for more depth.

### Training and safety constraints

- Train intermediate exit heads and the halting policy; distill shallow exits from the full-depth 48-layer path, then calibrate thresholds on a validation split. Do not enable learned early exit before these gates.
- Optimize task loss together with an explicit compute/ponder penalty, e.g. expected executed-layer cost. Report quality-vs-compute curves rather than a single preferred threshold.
- Keep a full-depth 48-layer fallback. If controller output is malformed, out of distribution, or poorly calibrated, continue to the next stage / full depth rather than prematurely stopping.
- CMR evidence conflicts, low confidence, missing evidence or high-stakes precision requirements should raise the minimum depth or trigger abstention/retrieval; they must not be hidden by early exit.
- Compare fixed 48-layer baseline against exits at 16/24/32/40/48, controller-only, refinement-only, and combined controller+refinement. Use identical checkpoints, data splits and decoding settings.
- Evaluate task success and evidence-use accuracy alongside executed layers, tokens/FLOPs, p50/p95 latency, peak VRAM/RAM, energy if measurable, calibration error, premature-halt rate and abstention quality. Publish per-task-family results and denominators.

### Acceptance gates

1. Numerical parity and gradient-flow tests for all stage boundaries and exit heads.
2. Full-depth output unchanged when adaptive compute is disabled.
3. No batch/example cross-contamination; deterministic behavior under fixed seeds and budget.
4. Adversarial tests: unstable predictions, contradictory CMR evidence, empty memory, malformed controller output, exhausted budget and long-context inputs.
5. Held-out calibration: early exit must meet a pre-registered non-inferiority margin on task success and evidence-use accuracy while materially reducing measured compute/latency.
6. Only after runtime adaptive compute passes should offline layer pruning/growth experiments be considered.

### Implemented adaptive-compute research path (opt-in)

The first end-to-end research slice now consists of:
- `adgi/adaptive_compute.py`: typed signal contract and deterministic safety policy.
- `adgi/adaptive_executor.py`: staged inference over the existing blocks via `forward_layer_range`; stage-boundary logits share the existing final norm and LM head, so no duplicate vocabulary-sized exit heads are added.
- `adgi/adaptive_calibration.py`: validation-split utility that selects the shallowest fixed exit meeting declared non-inferiority margins for both task correctness and evidence-use accuracy against the full-depth baseline.
- `adgi/adaptive_controller.py`: learned eleven-signal halting head and supervised BCE + differentiable expected-compute objective. Halt labels must come from training-only teacher/quality data.
- `scripts/train_adaptive_controller.py`: train/validation JSONL CLI, rejects overlapping leakage groups, records SHA-256 fingerprints, and calibrates a halt threshold to a minimum validation precision.
- `adgi/adaptive_generation.py`: autoregressive adaptive generation with a global layer-execution budget. This reference implementation recomputes the full prefix per token and does not yet use KV cache.
- `multi_exit_training_forward`: deep-supervision at every stage boundary, shared output head, optional full-depth teacher distillation, and optional LCSI side-state inputs.
- `max_refinement_passes`: opt-in bounded re-execution of a shared-weight tail block range; hard-capped at two passes and included in actual layer-invocation accounting.
- Native `forward_layer_range(..., apply_final_norm=False)`: allows retaining pre-final-normalization hidden states for refinement without changing the default model forward path.

Safety behavior:
- The default adaptive call treats absent trusted retrieval/evidence metadata as insufficient and out-of-distribution, therefore runs the full configured depth.
- Task complexity defaults to 1.0 (complex); only explicit runtime assessment can lower it.
- Evidence sufficiency, answerability, conflict and OOD must come from trusted runtime/CMR metadata, never model-generated prose.
- Uncertainty, prediction stability and representation convergence are measured from stage logits/hidden states.
- Hard budget exhaustion halts and marks output incomplete; conflict/low evidence/OOD force full depth and qualification/abstention flags.
- Refinement is opt-in, accepts 0–2 passes, reuses existing parameters and does not alter physical layer count; actual repeated layer invocations are included in compute accounting.
- A learned halting head can only veto a policy-approved early exit unless its probability exceeds a configured threshold; malformed/unavailable controller output fails closed to deeper execution.
- A per-request layer cap and a generation-wide layer-invocation cap are enforced at stage boundaries; a budget too small for one complete stage is rejected before computation.
- Default `forward()` and `generate()` remain unchanged; adaptive generation is a separate research reference path and recomputes the prefix rather than using KV cache.

Training/calibration protocol:
1. Train all intermediate exits with `multi_exit_training_forward`; optionally distill shallow exits from the detached full-depth teacher logits.
2. Generate controller halt labels from training-only teacher/quality comparisons; create JSONL rows with 11 normalized signals, a stable `group_id`, and `halt_target`. Keep source/entity/conversation groups disjoint between train and validation.
3. Train `AdaptiveHaltingController` with `python scripts/train_adaptive_controller.py --train-jsonl ... --validation-jsonl ... --output ...`; the CLI rejects group leakage, records dataset digests, and calibrates a threshold against the declared minimum validation halt precision.
3. Use a dedicated calibration split to select minimum exit depth and controller probability threshold under a pre-registered quality-drop margin; do not tune on the final held-out test.
4. Evaluate the signal-conditioned controller on a separate untouched test set, grouped to prevent source/entity/conversation leakage.
5. Compare fixed 48-layer, fixed exits, adaptive controller, and bounded refinement using identical checkpoints and decoding settings.
6. Report per-task-family quality/evidence-use accuracy, exit-depth distribution, premature-halt rate, calibration error, total actual layer invocations, FLOPs/tokens, p50/p95 latency, peak VRAM/RAM and energy when measurable.

Current evidence boundary: code and unit tests establish the execution/training/calibration primitives only. They do not establish trained exit quality, calibrated signal thresholds, end-to-end CMR provenance in a production checkpoint, held-out non-inferiority, or actual compute/latency savings. Keep the path research-only until those results are recorded.

**Decision:** 48 layers remains the canonical base. Adaptive execution depth is the next research direction; physical layer-count changes remain offline and evidence-gated. The first prototype should be stage-boundary early exit, not arbitrary per-layer skipping.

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
