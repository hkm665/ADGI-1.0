# ADGI Native LCSI — Read-Only Implementation Baseline

Status: experimental implementation on top of the LCSI research specification. This is a mechanism milestone, not a capability-gain claim.

## What is implemented

- `LCSIStateEncoder` maps bounded typed state records into one vector per record. It uses the Native Transformer's shared token embedding, learned within-record positional embeddings, learned attention pooling, and a learned state-type embedding.
- State type IDs are stable within this experimental schema:
  - 0 `task_objective`
  - 1 `dialogue_constraint`
  - 2 `entity_reference`
  - 3 `evidence_status`
  - 4 `temporal_scope`
  - 5 `uncertainty`
  - 6 `user_preference`
  - 7 `other_validated_state`
- `LayerWiseCognitiveStateInterface` performs cross-attention from token hidden states to the encoded state vectors.
- Each selected Transformer block has its own read module. The scalar residual gate is initialized to zero, so adding LCSI does not change baseline logits before training.
- The first implementation is read-only. There is no state-write head, no automatic state acceptance, and no business/tool authority.
- State record count and tokens-per-record are bounded (defaults: 32 records, 256 tokens each). Padded/inactive records are masked; a batch row with no active state returns the baseline hidden state.
- LCSI can be passed during both full-sequence forward and cached generation. The same state tensors are supplied on prefill and each decode step.

## Loading and checkpoint boundary

1. Load the ordinary Native base checkpoint into an unmodified Native Transformer.
2. Call `inject_lcsi(model, ...)` to install the optional modules.
3. Load or train the separate LCSI adapter artifact.
4. Save LCSI tensors with `save_lcsi_adapter`; the artifact is bound to the caller-supplied base checkpoint SHA-256, model config, tokenizer metadata, selected layers, head count and state budgets.

Do not inject LCSI before loading an ordinary base checkpoint: its added state-dict keys are intentionally absent from legacy checkpoints. LCSI is stored separately so the base checkpoint remains unchanged and rollback is simply to the original unmodified model.

## What the tests establish

- exact baseline equivalence at zero gate, with and without state;
- active state can change logits after the gate is opened;
- token order contributes to the state representation;
- masked/padded state cannot influence the output;
- empty rows in mixed batches and fully empty state batches remain finite and fail closed to baseline;
- malformed type IDs, incomplete argument sets and over-budget state are rejected;
- full-sequence and KV-cache decode paths accept the same state;
- adapter round-trip and wrong-base rejection;
- LCSI-only optimizer steps can update the adapter while base parameters remain unchanged.
- `configure_lcsi_trainability(model)` explicitly freezes all shared base parameters by default and leaves only the separately versioned adapter trainable; joint fine-tuning requires `train_base=True`.
- Adapter-only training tests verify that base parameters receive no gradients, remain byte-identical, and that LCSI parameters receive finite gradients and update.

These are mechanism and integration tests. They do not prove that the state encoder learned the correct representation, that the model follows state correctly, or that natural-language dialogue quality improved.

## Training boundary

Use `configure_lcsi_trainability(model)` after `inject_lcsi` when running an adapter-only experiment. Build the optimizer from parameters whose `requires_grad` flag remains true. This prevents gradients from accumulating on the shared token embedding and prevents accidental base-checkpoint updates. Joint base+adapter fine-tuning is an explicit opt-in via `train_base=True` and must be reported as a different experiment arm.

## Required next experiments

Compare vanilla, existing typed-prefix, LCSI-only, and prefix+LCSI under matched base checkpoint, training examples, token budget, optimizer steps, and seeds. Use adjudicated CCL cases with adversarial wrong-target, over-broad-scope, negation, contradiction, stale-state, and missing-state interventions. Report user-facing task success and wrong-state-use/constraint-deletion rates separately from logits and mechanism checks. Keep a sealed scenario-family split. If LCSI does not outperform prefix-only under fair controls, do not promote the extra complexity.
