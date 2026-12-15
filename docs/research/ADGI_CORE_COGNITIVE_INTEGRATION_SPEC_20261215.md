# ADGI Core Cognitive Integration — Research and Implementation Specification

Status: proposed core-layer experiment. This document does not claim that the mechanism is implemented or that it improves general capability.

## 1. Why this is the next architectural boundary

The current Native Transformer has a conventional decoder-only backbone: token embeddings, RoPE, grouped-query attention, RMSNorm, SwiGLU feed-forward blocks, residual paths, and KV caching. ADGI cognitive context can currently be supplied as a typed prefix. This establishes that context can enter the model computation, but it does not yet establish that ADGI's structured cognitive state participates in the internal computation of each layer.

The next step is not to replace the Transformer wholesale. It is to test whether a small, optional ADGI-native cognitive pathway can make validated state participate in layer-wise representation updates while preserving the standard Transformer as a strict baseline and fallback.

## 2. Proposed mechanism: Layer-wise Cognitive State Interface (LCSI)

LCSI is an experimental interface between the existing cognitive-state contracts and the Native Transformer blocks. It has four conceptual operations:

1. **Encode**: map typed, provenance-bearing state records into a bounded set of state vectors. Candidate channels include dialogue constraints, task objective, entity/reference bindings, knowledge/evidence status, temporal scope, and uncertainty. These are typed records, not arbitrary free-form memory dumps.
2. **Read**: each selected Transformer block may read the state vectors through a small cross-attention or gated state-to-hidden projection.
3. **Modulate**: a learned gate controls how much state-derived information enters the token hidden representation. Initialize the gate so the model initially behaves identically to the unmodified baseline.
4. **Propose update**: a separate state-write head may propose state deltas from hidden representations. It must not directly mutate accepted dialogue state, verified world facts, or business state. Existing validators and authority boundaries remain responsible for acceptance.

The first implementation should be read-only LCSI. Add write proposals only after read-path causality and safety are demonstrated. This avoids mixing two research questions.

## 3. Core-block integration boundary

Keep the existing attention and FFN path intact. Conceptually, a block becomes:

- normalized self-attention + residual;
- normalized FFN + residual;
- optional LCSI state read + gated residual.

The LCSI path must be opt-in and independently configurable by layer. It must not alter attention masks, causal ordering, or KV-cache semantics of the baseline path. State vectors must carry channel/type IDs and explicit validity masks. Missing or invalid state must fail closed to the baseline behavior, not become fabricated context.

LCSI must be explicitly disabled by default; a baseline model must not carry LCSI parameters or optimizer overhead. In an enabled model, zero-initialized modulation gates are required so that, before training, supplying state does not perturb logits beyond a strict numerical tolerance. Keep the read projection normally initialized so the gate can learn on the first step and the projection can learn after the gate opens. The state encoder and LCSI parameters must be separately identifiable in checkpoints and optimizer groups.

## 4. Relationship to existing ADGI architecture

- Native Transformer remains the language-model backbone.
- NLPSystem and existing semantic/discourse contracts remain the interpretation and integration boundary.
- Cognitive state remains the source of versioned conversation state and provenance.
- Validators decide which proposed dialogue updates are admissible.
- Business handlers retain execution authority; LCSI output never authorizes tools or business actions.
- Retrieval and external memory remain sources of evidence and exact facts; LCSI is a learned mechanism for consuming validated, bounded state, not a replacement for retrieval.
- CCL remains the primary product-level integration benchmark. LCSI is a core-model experiment intended to improve the model's ability to use CCL state.

Do not create a parallel memory store, intent parser, semantic-frame schema, or business orchestration layer.

## 5. Experimental arms

Use the same base checkpoint, tokenizer, data, context budget, optimizer budget, and decoding setup.

A. **Vanilla baseline**: existing Native Transformer without cognitive context.

B. **Prefix baseline**: existing typed cognitive-context prefix path.

C. **LCSI read-only**: typed state vectors read inside selected Transformer blocks.

D. **LCSI read-only + prefix**: tests whether internal state access adds value beyond the existing prefix path.

E. **LCSI proposal head** (later phase only): add state-delta proposals, still validated externally.

Report both parameter-matched and compute-matched comparisons where feasible. Include layer-placement and gate-size ablations. Avoid claiming superiority from a single seed or synthetic-only task.

## 6. Required tests and metrics

### Mechanism tests
- zero-state and missing-state outputs match the baseline;
- zero-initialized gates preserve baseline logits;
- changing one state channel causally changes only the intended model computation path;
- masked/padded state vectors cannot influence output;
- invalid channel IDs, malformed shapes, and over-budget state fail closed;
- state read works with full-sequence and cached generation paths;
- no future-token leakage and no causal-mask regression;
- base checkpoint loading remains backward compatible;
- checkpoint save/load preserves LCSI parameters and exact configuration identity.

### Capability tests
- CCL multi-turn constraint retention, local correction, retraction, reference resolution and clarification;
- evidence-conditioned answer support and refutation handling;
- long-range state use under a fixed token budget;
- cross-domain transfer and paraphrase generalization;
- robustness to irrelevant, contradictory, stale and adversarial state;
- calibration and abstention when state is missing or conflicting;
- retention of existing language-model and business-workflow capabilities.

Report task success, state-use accuracy, unsupported assertion rate, wrong-state-use rate, constraint deletion rate, calibration, latency, memory, and training cost. Keep structural mechanism metrics separate from user-facing task outcomes.

## 7. Training objectives: staged, not bundled

Phase 1 should use existing next-token training/evaluation with controlled state interventions. Do not invent a large composite loss before the read path is validated.

Potential later objectives, each requiring separate ablation:
- state-conditioned next-token prediction;
- contrastive discrimination between correct and deliberately mismatched state;
- state consistency across paraphrased turns;
- selective abstention under missing/conflicting state;
- supervised state-delta proposal prediction from reviewed CCL traces.

Gold labels, accepted-state projections, and sealed evaluator annotations must never leak into model-facing inputs unless they are explicitly part of an authorized training example.

## 8. Promotion gates

LCSI remains experimental until all of the following hold:
1. Baseline equivalence at initialization is demonstrated.
2. Exact-head unit and integration CI passes.
3. No causal-mask, KV-cache, checkpoint, or business-authority regression is found.
4. Pre-registered sealed CCL outcomes improve over both vanilla and prefix baselines.
5. The gain transfers to held-out scenario families and is not explained by extra context tokens or parameter count alone.
6. Unsupported state use, false confidence, privacy leakage, and constraint deletion do not regress beyond pre-registered tolerances.
7. Rollback to the unmodified checkpoint/path is verified.

If a gate is not measured, it is unknown, not passed.

## 9. Implementation sequence

1. Audit the current Native block and cognitive-context interfaces against this contract.
2. Implement a standalone LCSI module with no runtime default activation.
3. Add zero-init equivalence, mask, causal, and cache tests.
4. Add optional block integration behind an explicit config flag; disabled models must not instantiate LCSI parameters.
5. Add checkpoint compatibility and optimizer-group tests.
6. Run the five-arm controlled experiment on a small, sealed CCL development benchmark.
7. Only then consider state-write proposals and broader training objectives.

## 10. Decision rule

The goal is not to make ADGI look architecturally novel. The goal is to establish, with controlled evidence, whether ADGI's validated cognitive state should become a first-class signal inside the model's core computation. If LCSI does not outperform the simpler prefix baseline under fair controls, keep the simpler path and do not retain unnecessary complexity.

## 11. Canonical LCSI parameter and batch contract

This implementation line is the canonical in-block Native LCSI contract. Do not combine it mechanically with the separate `model.lcsi` adapter prototype from the other research branch.

### Parameter ownership

- **State encoder:** parameter-free masked pooling over shared Native token embeddings plus shared context-type embeddings. It owns no separate trainable tensors in this version.
- **Shared embedding tables:** `token_embedding` and `context_type_embedding`; these remain base-model parameters and are frozen by adapter-only training unless explicitly opted in.
- **Pooled reader:** per-layer `cognitive_state_proj` and `cognitive_state_gate`.
- **Cross-attention reader:** per-layer `cognitive_state_cross_q/k/v/o` and `cognitive_state_cross_gate`.
- **Base Transformer:** all remaining attention, FFN, normalization, positional and output parameters.

The canonical adapter-only policy is `configure_native_lcsi_trainability(model)`: freeze all parameters except the in-block reader namespace. `train_shared_state_embeddings=True` explicitly allows the shared embeddings to update; `train_base=True` explicitly allows joint fine-tuning. Never call the separate `model.lcsi` adapter policy on this model.

### Canonical batch contract

The standard Native trainer/evaluator accepts typed records as exactly three tensors:

- `cognitive_state_input_ids`: `[batch, records, tokens]`
- `cognitive_state_type_ids`: same shape
- `cognitive_state_attention_mask`: same shape

The model encodes these records internally before the selected pooled or cross-attention reader. This preserves gradient flow where the selected embedding tables are trainable and ensures training/evaluation use the same encoder as prefill and generation. Pre-encoded `cognitive_state_vectors` plus `cognitive_state_mask` remain a lower-level inference/testing interface; do not mix both forms in one call or batch.

The generation API accepts the same token-record triplet and encodes it once before prefill; the resulting vectors and valid-record mask are reused unchanged on every cached decode step. Cognitive state remains outside the token KV cache.

### End-to-end acceptance

Required chain: typed token records → shared embedding encoder → selected reader → standard trainer backward/update → checkpoint save/load → cached generation using the same typed records. Verify reader parameters update, frozen base tensors remain byte-identical, checkpoint parameters round-trip exactly, and cache output matches full-sequence decoding. Encoder-only unit tests do not satisfy this gate.
