# LCSI Read-Path Implementation — Experimental

## Scope

This increment implements the first read-only Layer-wise Cognitive State Interface (LCSI) mechanism described in the core-layer integration specification. It does not replace the Native Transformer, existing cognitive-context prefix, NLPSystem, semantic frames, dialogue-state proposal reducer, or validators.

## Mechanism

LCSI is disabled by default. Set `NativeTransformerConfig(enable_lcsi=True)` to create the LCSI parameters and permit state inputs; a default Native Transformer has no LCSI parameters and rejects cognitive-state vectors. Each enabled Transformer block receives an optional `cognitive_state_vectors` tensor shaped `[batch, state_sequence, d_model]` and an optional boolean-like mask shaped `[batch, state_sequence]`.

The model also exposes `encode_cognitive_state_records(input_ids, type_ids, attention_mask)` for typed token records shaped `[batch, records, tokens]`. It uses the Native Transformer's shared token and context-type embeddings, performs a masked mean within each record, and returns one vector per record plus a valid-record mask. Padding cannot contribute to a record representation; all-masked records are explicitly marked invalid.

The block supports two reader modes for controlled ablation:

- `pooled`: masked-mean pool valid record vectors, project once, and broadcast a gated residual to token positions.
- `cross_attention`: each token hidden state queries the typed record vectors through a multi-head cross-attention reader and receives its own gated residual. The state mask is applied to keys; all-masked rows are made numerically safe and produce exactly zero state contribution.

Both modes are read-only and use separate zero-initialized gates. The cross-attention mode is an alternative, not yet a proven improvement over pooled reading.

The projection uses the normal Linear initializer and the scalar gate initializes to zero. This preserves exact baseline logits while allowing the gate to receive a learning signal on the first step; after the gate moves away from zero, the projection receives gradients. Zeroing both would block this staged gradient path. The state path is read-only: it emits no state deltas and has no world/business/tool authority.

The same state can be supplied on each cached decoding step. LCSI does not alter self-attention masks, RoPE positions, or KV-cache tensors.

The standard Native training and evaluation batch contract accepts either the complete typed-record triplet `cognitive_state_input_ids`, `cognitive_state_type_ids`, `cognitive_state_attention_mask`, or lower-level pre-encoded `cognitive_state_vectors` with an optional `cognitive_state_mask`; the two forms cannot be mixed. `cognitive_state_mode` selects `pooled` or `cross_attention`. Typed records are encoded inside the model during training/evaluation and once before generation prefill; cached decoding reuses the same encoded vectors and mask. `configure_native_lcsi_trainability` freezes the base Transformer by default and exposes the in-block reader namespace, while shared embeddings remain frozen unless explicitly enabled. The mechanism can therefore be isolated without silently changing base parameters.

## Validation added

- exact baseline equality with zero-initialized gates;
- no LCSI parameters or compute path in the default configuration;
- typed record encoding uses shared Native embeddings, honors channel IDs and excludes padded tokens;
- gradients flow through the shared token/type embeddings when the encoder output is supervised;
- standard Native trainer/evaluator accept typed-record and pre-encoded LCSI inputs, both reader modes, and update reader parameters in controlled adapter-only tests;
- typed records → standard trainer update → checkpoint reload → cached generation end-to-end path, with byte-identical frozen base parameters;
- strict checkpoint identity with explicit LCSI configuration and legacy config inference only when the old state-dict shape makes it unambiguous;
- nonzero state intervention after controlled gate/projection activation;
- masked-state invariance;
- cached vs full-sequence logit parity with pooled and cross-attention LCSI state;
- cross-attention sensitivity to valid records and invariance to masked records/all-masked state;
- malformed dimensions and non-finite state rejection.

## Boundaries / next steps

The pooled arm uses masked mean pooling across records and a gated projection. The cross-attention arm retains per-record distinctions at token read time. Neither has yet been shown to improve held-out CCL or general language capability.

## Native NLPSystem provider bridge

When a checkpoint explicitly enables LCSI, `NativeTransformerLanguageProvider` now builds typed state records from the final context that survived the prompt-token budget:

- channel 0: prior user-input turns only (explicitly marked as unverified user statements);
- channel 1: prior semantic-frame candidates whose epistemic status is `candidate_not_verified_fact`;
- channel 2: unapplied discourse-update proposals whose target was validated as a prior user turn, still explicitly marked as unverified proposals.

Assistant turns, verified-fact labels, unresolved update targets and applied/world-state claims are not promoted into these records. The provider encodes at most 32 records, at most 128 tokens per record and at most 2,048 state tokens per request. It first completes prompt fitting, then builds LCSI records from the surviving context so the separate state path cannot silently reintroduce history dropped by the prompt budget. Within the state-token budget, records are scheduled newest-first with a deterministic 2:1:1 allocation across user statements, unverified model interpretations, and unapplied update proposals. This prevents a full set of long user turns from starving the two epistemically distinct model-generated channels; unused channel capacity is naturally reassigned when a channel has fewer eligible records. The generation report records mode and counts, not raw private state content.

This is a typed bridge, not an authority validator or truth verifier. It does not convert user claims into facts, accept dialogue updates, or grant tool/business execution authority. It is intentionally the smallest defensible internal read path. It does not yet include per-channel routing, per-layer configuration, a dedicated adapter optimizer-state artifact, or capability evidence. Those should be layered on only after this mechanism passes exact-head CI and controlled CCL/evidence interventions.

Required next experiment: compare vanilla, existing typed prefix, LCSI-only, and prefix+LCSI under matched token/compute budgets. Include state swap, state removal, irrelevant state, contradictory state, long-range constraints, correction/retraction, cached generation, and held-out paraphrases. Measure correct state use and wrong-state use separately. Do not infer semantic understanding from a logit change alone.


## Training-mode reproducibility

The Native training configuration now records `cognitive_state_mode` (`pooled` or `cross_attention`). A training run rejects batches that silently switch reader mode, validation uses the declared mode, and resume rejects a checkpoint whose recorded reader mode differs from the requested run. This keeps pooled and cross-attention results as separate, reproducible experimental arms.
