# LCSI Read-Path Implementation — Experimental

## Scope

This increment implements the first read-only Layer-wise Cognitive State Interface (LCSI) mechanism described in the core-layer integration specification. It does not replace the Native Transformer, existing cognitive-context prefix, NLPSystem, semantic frames, dialogue-state proposal reducer, or validators.

## Mechanism

LCSI is disabled by default. Set `NativeTransformerConfig(enable_lcsi=True)` to create the LCSI parameters and permit state inputs; a default Native Transformer has no LCSI parameters and rejects cognitive-state vectors. Each enabled Transformer block receives an optional `cognitive_state_vectors` tensor shaped `[batch, state_sequence, d_model]` and an optional boolean-like mask shaped `[batch, state_sequence]`.

The block:
1. computes a masked mean of the supplied state vectors;
2. projects the pooled vector to the model hidden dimension;
3. adds it as a residual modulation scaled by a learned scalar gate (`tanh(gate)`).

The projection uses the normal Linear initializer and the scalar gate initializes to zero. This preserves exact baseline logits while allowing the gate to receive a learning signal on the first step; after the gate moves away from zero, the projection receives gradients. Zeroing both would block this staged gradient path. The state path is read-only: it emits no state deltas and has no world/business/tool authority.

The same state can be supplied on each cached decoding step. LCSI does not alter self-attention masks, RoPE positions, or KV-cache tensors.

## Validation added

- exact baseline equality with zero-initialized gates;
- no LCSI parameters or compute path in the default configuration;
- strict checkpoint identity with explicit LCSI configuration and legacy config inference only when the old state-dict shape makes it unambiguous;
- nonzero state intervention after controlled gate/projection activation;
- masked-state invariance;
- cached vs full-sequence logit parity with LCSI state;
- malformed dimensions and non-finite state rejection.

## Boundaries / next steps

This first version uses masked mean pooling and a gated projection, not cross-attention. It is intentionally the smallest defensible internal read path. It does not yet include a typed-state encoder, per-channel routing, per-layer configuration, training lifecycle metadata, or capability evidence. Those should be layered on only after this mechanism passes exact-head CI and controlled CCL/evidence interventions.

Required next experiment: compare vanilla, existing typed prefix, LCSI-only, and prefix+LCSI under matched token/compute budgets. Include state swap, state removal, irrelevant state, contradictory state, long-range constraints, correction/retraction, cached generation, and held-out paraphrases. Measure correct state use and wrong-state use separately. Do not infer semantic understanding from a logit change alone.
