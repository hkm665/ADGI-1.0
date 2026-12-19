# Actual LCSI record encoder: legacy baseline vs shared Transformer

## Research question

The Q/K factorial experiments established a synthetic address-encoding result, but they did not call the actual LCSI typed-record encoder or pass cognitive-state vectors through the Transformer block's cross-attention path. This experiment closes that gap.

It compares:
1. **Legacy LCSI baseline:** `ADGINativeTransformer.encode_cognitive_state_records()` — shared token/context-type embeddings, masked mean, and the existing learned residual record MLP.
2. **Shared Transformer record encoder:** the same typed tokens and residual record MLP, but each memory record is first encoded by the same physical Transformer block that encodes the query; the record tokens are then masked-mean pooled.

Both arms use the real `forward_layer_range(..., cognitive_state_vectors=..., cognitive_state_mask=..., cognitive_state_mode="cross_attention")` path. The model-side LCSI cross-attention gate and Q/K/V/O projections are trained and audited. The old encoder remains an explicit baseline; this experiment does not replace it.

## Frozen synthetic contract

- Reuse the frozen 44-symbol / 3-slot inventory: 32 train symbols, 12 held-out symbols, 96 train records, 36 held-out records, 132 candidates.
- Query and record factor/slot token namespaces remain independently randomized and disjoint.
- Every memory record is encoded as a typed record with LCSI memory channel ID 3; RHS values never enter address tokens or record vectors.
- The pointer-copy reader uses one shared learnable projection and globally unique RHS sidecar values.
- Five new seeds: 120011, 130003, 140009, 150001, 160001; 600 optimizer steps per arm.
- For every step, query keys, memory record keys and target keys are audited as train-only. The artifact persists all query/candidate orders, schedule hashes and train-only audit hashes.
- The shared Transformer arm and legacy arm use identical initial model/reader weights and the same per-seed schedule.
- A train-key derangement negative control is run on the shared Transformer arm; held-out gold remains unchanged.

## Actual LCSI call path

The baseline calls `encode_cognitive_state_records(input_ids, type_ids, attention_mask)` directly.

The shared Transformer arm:
1. Adds the model's shared token and context-type embeddings to each memory record.
2. Runs each record through the same physical Transformer layer used by the query.
3. Applies the existing LCSI record residual norm/MLP and masked-mean pools each record.
4. Supplies the resulting per-record vectors and mask to query `forward_layer_range` with `cognitive_state_mode="cross_attention"`.

The query is therefore processed by the same Transformer block and can read the typed memory record sequence through the actual LCSI cross-attention residual. The record sequence is a side channel, not a causal prompt prefix. The experiment is a model-mechanism test, not a live CMR retrieval/provider serving test.

## Controls and acceptance

Both arms report held-out address/copy accuracy, global and same-LHS slot margins, minimum margins and failed query keys. Controls include:
- candidate-row permutation (move address and RHS sidecar together);
- record-key permutation (move addresses while keeping RHS sidecar rows fixed);
- record-value derangement (change only RHS sidecar values);
- per-step train-only audits;
- cross-attention gate activation and Q/K/V/O parameter deltas;
- record-encoder MLP and Transformer-block parameter deltas;
- paired initial model/reader hashes and identical schedules;
- label-shuffle negative control with 132-way and same-LHS chance thresholds.

Performance comparison is exploratory: report per-seed shared-minus-legacy accuracy, positive-margin count and minimum-margin deltas. Do not claim statistical significance from five seeds. The CI acceptance gates validate data integrity, LCSI path activation, control behavior and negative-control behavior; performance may fail to improve, which is a valid research outcome.

## Boundaries

This is a one-layer, 32-dimensional synthetic mechanism experiment using the actual LCSI model APIs. It does not demonstrate natural-language generalization, live ACL-checked CMR retrieval, checkpoint-backed production serving, or canonical 48-layer ADGI capability. No production default is changed.
