# LCSI Read-Path Implementation — Experimental

## Scope

This increment implements the first read-only Layer-wise Cognitive State Interface (LCSI) mechanism described in the core-layer integration specification. It does not replace the Native Transformer, existing cognitive-context prefix, NLPSystem, semantic frames, dialogue-state proposal reducer, or validators.

## Mechanism

Each existing Transformer block receives an optional `cognitive_state_vectors` tensor shaped `[batch, state_sequence, d_model]` and an optional boolean-like mask shaped `[batch, state_sequence]`.

The block:
1. computes a masked mean of the supplied state vectors;
2. projects the pooled vector to the model hidden dimension;
3. adds it as a residual modulation scaled by a learned scalar gate (`tanh(gate)`).

The state projection uses normal trainable initialization while only the scalar residual gate initializes to zero. Therefore, the initial LCSI-enabled forward path is exactly identical to the no-state baseline, and the gate has a nonzero gradient path on the first optimization step. The state path is read-only: it emits no state deltas and has no world/business/tool authority.

The same state can be supplied on each cached decoding step. LCSI does not alter self-attention masks, RoPE positions, or KV-cache tensors. Pre-LCSI checkpoints are accepted only when the complete LCSI parameter set is absent; partial omissions are rejected. Because the added parameters change optimizer parameter-group positions, legacy optimizer state is deliberately not restored, and the loader reports `optimizer_state_restored=false`.

## Validation added

- exact baseline equality with zero-initialized gates;
- nonzero state intervention after controlled gate/projection activation;
- masked-state invariance;
- cached vs full-sequence logit parity with LCSI state;
- malformed dimensions and non-finite state rejection.

## Boundaries / next steps

This first version uses masked mean pooling and a gated projection, not cross-attention. It is intentionally the smallest defensible internal read path. It does not yet include a typed-state encoder, per-channel routing, per-layer configuration, training lifecycle metadata, or capability evidence. Those should be layered on only after this mechanism passes exact-head CI and controlled CCL/evidence interventions.

Required next experiment: compare vanilla, existing typed prefix, LCSI-only, and prefix+LCSI under matched token/compute budgets. Include state swap, state removal, irrelevant state, contradictory state, long-range constraints, correction/retraction, cached generation, and held-out paraphrases. Measure correct state use and wrong-state use separately. Do not infer semantic understanding from a logit change alone.
