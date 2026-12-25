# CMR → Native Transformer Memory Bridge v1

**Status:** PURE ADAPTER IMPLEMENTED / NOT YET AN END-TO-END SERVING INTEGRATION  
**Target baseline:** PR #96, exact reviewed source baseline `479b6f0880b3782f945141e271387dec1642b9d6`

## 1. Finding: the model-side primitive already exists

The current native Transformer is not limited to concatenating retrieved memory into the prompt. `ADGINativeTransformer` already exposes an optional LCSI path:

- `enable_lcsi=True` creates a typed cognitive-record encoder.
- `encode_cognitive_state_records()` accepts `[batch, records, tokens]`, combines shared token embeddings with channel embeddings, and emits one vector per record.
- Each `TransformerBlock` can apply gated cognitive-state cross-attention, with a mask over record vectors.
- `forward()` accepts token records or pre-encoded vectors and supports `cognitive_state_mode="cross_attention"`.
- `generate()` also accepts cognitive-state inputs.

This is the most compatible first path for CMR: memory records become a bounded side sequence that is read by the model's hidden states at each decoder layer, without consuming ordinary causal-prefix positions. It is materially different from simply adding more prompt text.

**Important boundary:** this primitive is not proof that live CMR retrieval currently reaches the native model. `NLPSystem` still uses its configured `LanguageProvider`; the native Transformer serving bridge is separately gated in `docs/ADGI_NATIVE_TRANSFORMER.md`. Do not describe the end-to-end loop as live until a checkpoint-backed provider and the CMR adapter are connected and tested.

## 2. Chosen integration direction

Implement a dedicated adapter with the conceptual contract:

```python
build_cmr_cognitive_state(
    retrieval_result,
    *,
    tokenizer,
    max_records,
    max_record_tokens,
    max_total_tokens,
    query_intent,
) -> {
    "cognitive_state_input_ids": int_tensor[B, R, T],
    "cognitive_state_type_ids": int_tensor[B, R, T],
    "cognitive_state_attention_mask": bool_tensor[B, R, T],
    "record_mask": bool_tensor[B, R],
    "provenance": [...],
    "budget": {...},
}
```

The adapter must be pure with respect to the memory store: it consumes only an already-authorized, already-materialized retrieval result. It must not search, widen scope, grant access, or trust model-provided tenant/subject/purpose fields.

For a single request, batch dimension is one. Pad records to a common token length and set both token-level and record-level masks. Empty memory is represented by a zero-length/fully masked state sequence according to the model's validated tensor contract; never fabricate a memory record.

## 3. Record mapping and epistemic semantics

One CMR entity version maps to one cognitive record. Keep each record separate so the encoder can preserve record-level distinctions and provenance. The serialized record should include compact structured fields:

- exact `memory_id` and `version` handle;
- entity type and lifecycle status;
- epistemic status / verification state;
- confidence, reliability and valid-time interval;
- source references and content digest;
- content text, preserving negation, units, scope and uncertainty;
- compact causal edge references only when both endpoint records are present in the selected set.

Channel mapping:
- CMR memory entity → channel `memory` (ID 2).
- Evidence record used as evidence for a claim → channel `evidence` (ID 3), only after the current evidence gate.
- A retrieved memory is not automatically `verified`. Map trust conservatively: VERIFIED evidence may be `verified` only if the runtime's current validator has approved it; PENDING/VERIFYING/HYPOTHESIS/OBSERVED/DECLARED remain `candidate` or `untrusted` according to source authority. ACTIVE is a lifecycle state, not a proof label.
- CONTRADICTS edges and CONFLICTED records must not disappear merely because they are inconvenient. For ordinary answer queries, include bounded counterevidence where relevant; for explicit dispute/counterexample queries, raise its retrieval priority. Never silently convert a conflict into consensus.
- Provenance is carried both in the encoded record text and a sidecar manifest keyed by record index and exact version handle. The sidecar is authoritative for audit; model output cannot rewrite it.

## 4. Runtime call path

1. Resolve the authenticated principal and conversation scope in trusted host code.
2. Run CMR retrieval; current tenant/domain, ACL, temporal and evidence checks remain authoritative.
3. Deduplicate exact `(memory_id, version)` handles; preserve lexical/semantic/graph candidate provenance for diagnostics.
4. Select records under independent limits: maximum record count, per-record token cap, total memory token cap, and model compute budget.
5. Encode the records as memory/evidence cognitive channels with token and record masks.
6. Invoke the native model with `enable_lcsi=True` and `cognitive_state_mode="cross_attention"` for both prefill and generation.
7. Keep recent dialogue and task instructions in the normal sequence/context channels. Do not spend the dialogue context window on repeated memory prose when the side-channel path is active.
8. Validate generated output through the existing deterministic ADGI validators. Model attention to a memory is not authorization to act and is not proof that the memory is true.
9. Record handles actually supplied, token/byte counts, record masks, cache state, retrieval latency, model prefill/generation latency and output outcome.

## 5. Critical correctness and compute rules

- The LCSI record encoder currently performs a masked mean plus a learned residual MLP. This is a useful baseline, not a proven optimal record representation. Compare it against a small learned per-record token compressor and a multi-vector-per-record encoder; do not replace it without ablation.
- Cross-attention is currently applied in each Transformer block under the legacy all-layer configuration. At the current 48-layer research baseline this can add material compute. Configurable layer placement (all layers vs selected intervals vs final layers) must remain explicit in the model config and be compared on quality, latency, peak memory and FLOPs. No claim that all-layer LCSI is efficient until measured.
- Keep a hard cap on R and T. Estimate attention work as proportional to `B × L × H × T_text × R`; profile actual kernel/memory behavior on target hardware.
- The memory sequence must not be inserted into the text KV cache by accident. It is a separately masked side input; generation must preserve the same state tensors across decoding steps.

### LCSI layer-placement hypothesis (new, experimental)

The research question is whether repeated memory reads at every decoder block are necessary, or whether a sparse set of read points can preserve evidence use while reducing added attention work and reader parameters. This is a model-core ablation, not a retrieval-policy change.

- `lcsi_layer_indices=None` preserves the legacy all-layer behavior.
- An explicit, strictly increasing list of zero-based physical layer indices creates LCSI readers only at those blocks; unselected blocks have no LCSI reader parameters and receive no side-state tensors.
- The same selection is applied to ordinary forward, staged `forward_layer_range`, activation-checkpoint recomputation, and KV-cache generation.
- The selection is part of `NativeTransformerConfig` and therefore must be pinned in checkpoint/version identity. Existing configs that omit it retain the all-layer default.
- Initial gate values remain zero, preserving exact no-memory baseline logits before learning. This identity property is a compatibility invariant, not a quality result.

The first implementation is deliberately static. It does not claim that the model has learned when to read memory. A later adaptive controller is unjustified until fixed sparse placements are measured.
- Validate finite tensors, device/dtype compatibility, zero-record and all-masked behavior, and no leakage across batch items.
- The CMR token budget and model compute budget are different constraints. Report both; a low token count does not guarantee low cross-attention cost.
- ACL must be rechecked at retrieval/materialization time. The adapter and model must never be treated as an authorization boundary.

### 5.1 Fixed 48-layer placement experiment (protocol; not yet run)

The first capability experiment must distinguish two questions that a single score cannot answer:

1. **Pruning tolerance:** how much capability remains immediately after removing readers from a trained dense checkpoint, without changing any retained weights?
2. **Sparse-topology capacity:** after the topology change and optimizer reset, can each sparse placement recover or retain capability under the same additional training-token budget?

Use one rights-approved, randomly initialized 48-layer dense-LCSI source checkpoint per seed. Freeze the tokenizer, training corpus fingerprint, held-out document split, chunking, memory-write policy, optimizer/precision contract, and evaluation prompts. Derive every sparse variant from that exact dense checkpoint. Never compare variants trained from different data/tokenizer versions.

For the first controlled placement sweep, compare equal-reader-count sparse variants against the 48-reader dense baseline:

| Variant | Physical reader layers (zero-based) | Purpose |
|---|---|---|
| Dense | all 48 layers | reference |
| Early-4 | 0, 1, 2, 3 | test whether early integration is sufficient |
| Mid-4 | 22, 23, 24, 25 | test middle-stage integration |
| Late-4 | 44, 45, 46, 47 | test late integration |
| Distributed-4 | 5, 17, 29, 41 | test coverage across depth |

The four sparse variants have the same reader count; the dense reference quantifies the quality/compute tradeoff. The selected physical layer indices must be stored in each checkpoint identity and report. Do not add an adaptive controller in this phase.

Run two phases per source seed:
- **Phase P (prune-only):** evaluate the derived checkpoint immediately at global_step 0, with no optimizer updates. This measures the direct effect of removing readers and avoids hiding pruning damage through extra training.
- **Phase F (equal-budget adaptation):** continue training each derived variant from its own inherited weights with a newly initialized optimizer, identical additional target-token exposure, document order/seed, and stopping rule. Report this separately from Phase P; do not compare a sparse model with extra training against a dense model that received less training.

Evaluation must include both memory-on and memory-off conditions on the same held-out document streams. Memory-on must use causal write-then-read state and report pure LM loss/perplexity separately from auxiliary memory losses. Also include frozen evidence tasks with answerable evidence, contradictory evidence, counterfactual swaps, and deliberately missing evidence. Score exact evidence-use accuracy, contradiction/counterevidence recall, unsupported-claim rate, and abstention calibration; preserve raw generations for human semantic review. The held-out documents and prompt templates must be disjoint from training by source lineage, not merely by row ID.

For each variant report reader and total parameter counts, actual measured throughput, p50/p95 latency, peak accelerator memory, memory-token/record counts, and FLOPs only when measured or computed from a documented operation count. Do not infer speedups from parameter reduction alone. Report absolute deltas and paired per-document differences against the dense reference. Start with one seed as a pipeline pilot; only make placement claims after repeating the same protocol across at least three independently initialized source seeds and checking that gains are consistent rather than driven by one document family.

A positive result is not defined as lower LM loss alone. A sparse placement is promising only if it preserves evidence-use and contradiction handling within a predeclared tolerance while reducing measured inference cost. If no placement meets that condition, retain dense LCSI as the reference and investigate learned/adaptive read control only after identifying where fixed placement fails.

## 6. Required test matrix

### Adapter contract
- Correct CMR handle/version, source refs, confidence, lifecycle and epistemic labels survive encoding.
- Chinese, mixed-language, code, JSON, punctuation, negation, dates, units and long-record truncation behavior.
- Stable deterministic ordering and exact deduplication.
- Record-count, per-record and total-token caps; no partial provenance truncation.
- Empty result, all records rejected, one record, duplicate handle, and same entity with two versions.
- Contradiction/counterevidence retained for dispute queries and not promoted to verified.
- No tenant/subject/purpose fields can be supplied by memory text or model output.

### Model integration
- Gradients flow through cognitive-state encoder and cross-attention projections.
- Changing a supplied memory record can change hidden states/logits (non-zero learned gate in a trained fixture); an all-masked record cannot.
- Padding and record masks prevent cross-record/batch leakage.
- `forward()` and `generate()` consume identical record semantics.
- KV-cache decoding preserves memory state and matches uncached logits within numerical tolerance.
- LCSI disabled checkpoints remain backward compatible; missing/incompatible config fails closed.
- Checkpoint save/load preserves LCSI parameters and config.

### Quality/efficiency ablations
Use the same frozen held-out tasks and identical model weights/context limits for:
A. no memory; B. ordinary cognitive-prefix memory; C. LCSI pooled; D. LCSI cross-attention all layers; E. LCSI cross-attention selected layers; F. compressed multi-vector records.

Report task success, exact evidence-use accuracy, contradiction recall, unsupported-claim rate, abstention calibration, p50/p95 latency, peak accelerator memory, FLOPs or measured throughput, memory tokens, record count and end-to-end cost. Split by causal/source lineage; no near-duplicate leakage.

## 7. Release gate

This bridge is accepted only when the CMR→adapter→checkpoint-backed native model→validated output path runs end to end on a frozen SHA, with reproducible tests and held-out comparisons. Until then:
- CMR vertical slice = implemented;
- native LCSI primitive = implemented;
- CMR-to-LCSI adapter = implemented in `adgi/cmr_lcsi_adapter.py`;
- native provider bridge = implemented in `adgi/native_language_provider.py` for already-materialized `retrieved_memory` when LCSI is enabled;
- full checkpoint-backed NLPSystem + CMR end-to-end acceptance = pending exact-head execution and held-out evaluation;
- useful language capability / pretraining = not established.

The pure adapter, native provider call-path integration, and their contract tests are now implemented in:
- `adgi/cmr_lcsi_adapter.py`
- `tests/test_cmr_lcsi_adapter.py`

The adapter:
- consumes only an already-materialized `RetrievalResult` (or its `items` mapping); it does not call CMR or resolve ACL/scope;
- deduplicates exact `(memory_id, version)` handles and preserves distinct versions;
- produces batch-size-one `input_ids`, `type_ids`, token masks, record masks, budget accounting and sidecar provenance;
- uses LCSI channels 3 (memory) and 4 (evidence), keeping existing dialogue channels 0–2 disjoint; all records stay on memory channel unless the exact EVIDENCE handle is explicitly supplied by a trusted evidence-validation caller;
- labels `metadata.epistemic_status` as an unverified claim, never as validator output;
- prioritizes counterevidence for explicit dispute/counterexample intents without filtering it from ordinary retrieval;
- packs base records first, then retains a relation only when both exact endpoint versions survived all record and token budgets;
- represents empty retrieval as one fully masked padding slot because the current native encoder rejects zero-sized record/token dimensions.

The native provider now consumes the trusted `retrieved_memory` payload from NLPSystem, calls the adapter, merges the bounded memory records with the existing dialogue-state records, encodes the combined LCSI side sequence, and passes the resulting vectors into `generate()`. Dialogue state and CMR memory have separate 1,024-token sub-budgets (2,048 combined); CMR is capped at 16 records × 128 tokens. Chinese and English dispute/counterexample intent can prioritize contested/counterevidence records. Evidence channel 4 remains opt-in through an explicit trusted exact-handle allowlist; ordinary CMR records use channel 3. Provider tests cover the materialized handle, provenance sidecar, memory channel and generation kwargs. This establishes a code path, not a production acceptance claim: exact-head tests, real checkpoint-backed NLPSystem+CMR execution, and held-out quality/latency/VRAM evaluation remain required.
