# Real LCSI cross-attention pointer-copy integration experiment

## Purpose

Prior 44-symbol experiments found that matched query/key address encoders are more stable than asymmetric paths. The current native ADGI implementation has a separate LCSI path:

1. `ADGINativeTransformer.encode_cognitive_state_records` maps typed memory records to vectors using token/context-type embeddings, a position-conditioned residual MLP, and masked-mean pooling.
2. `TransformerBlock` can inject those vectors into query hidden states through `cognitive_state_mode="cross_attention"`.
3. The cross-attention gate is zero-initialized, so the experiment must verify that the gate opens and that Q/K/V/O projections receive optimizer updates.

This experiment uses the real record encoder and the real TransformerBlock cross-attention implementation. It does not change production defaults.

## Frozen protocol

- 6 × 8 factor space, with the four owner-frozen excluded pairs.
- 32 train pairs / 12 held-out pairs; three slots per pair.
- 96 training records, 36 held-out records, 132 total candidates.
- Per-seed query/record factor namespaces are independently permuted.
- 132 unique RHS values per seed; held-out RHS values remain absent from training and all address encoders.
- RHS values are sidecar-only and are copied from the selected record after pointer prediction.

## Factorial design

Twelve arms cross:

- Record encoder:
  - `legacy_lcsi`: calls `model.encode_cognitive_state_records` with typed field channels 0–5.
  - `shared_transformer`: encodes record address prompts through the same Transformer layer range used for query prompts.
- LCSI cross-attention:
  - `bypass`: no cognitive-state vectors are passed to the query Transformer.
  - `active`: record vectors and masks are passed to `model.forward_layer_range(..., cognitive_state_mode="cross_attention")`.
- Pointer-reader projection:
  - fixed identity;
  - shared learnable;
  - independent orthogonal.

The pointer-copy reader always scores record addresses and reads the RHS from a separate sidecar. The cross-attention path receives address vectors only, never RHS values.

## Training and audit

- Five new seeds: 110017, 120011, 130003, 140009, 150001.
- 600 optimizer steps per arm and seed.
- All arms share per-seed model initialization and optimizer-step query/candidate schedule.
- Every optimizer step reconstructs query, candidate, and target key sets and checks train-only membership.
- Active cross-attention arms must produce nonzero gradients and parameter updates for the scalar gate and all Q/K/V/O projection matrices.
- Bypass arms must leave all cross-attention parameters bitwise unchanged.
- Before active cross-attention, memory rows are sorted by canonical semantic record key to make set-order invariance numerically deterministic; the pointer reader retains the original candidate order.
- Legacy LCSI arms must update the typed record encoder; shared Transformer arms must not update the legacy record MLP or context-type embedding.

## Controls

- Candidate-row permutation positive control.
- Record-value derangement: address scores remain invariant, copied values follow the altered sidecar, and copy/end-to-end accuracy is measured against original gold.
- Record-key derangement: address retrieval remains invariant while the address/value binding is broken.
- Query-to-record supervision derangement is trained for both active legacy-LCSI and active shared-Transformer arms.
- Ten planned seed-by-arm negative-control tests use Bonferroni alpha 0.005. At least 3/36 global 132-way hits or 20/36 same-LHS 3-way hits rejects chance.

## Acceptance contract

Top-1 pointer and same-LHS slot ties are resolved by canonical record key, so exact score ties do not depend on candidate row order.

The workflow checks:

1. Exact frozen split, inventory, disjoint factor namespaces, and RHS sidecar isolation.
2. Shared-Transformer/bypass positive-control arms achieve 36/36 held-out accuracy and strictly positive global and same-LHS margins for every seed.
3. All arms pass per-step leakage, candidate-row permutation, record-value derangement, record-key derangement, and pointer/copy mass invariants.
4. Active cross-attention gates and Q/K/V/O weights update; bypass modules remain bitwise unchanged.
5. The legacy LCSI record encoder updates only in legacy arms; it remains untouched in shared-Transformer arms.
6. Both label-shuffle negative controls pass for every seed.

The active-versus-bypass accuracy and margin outcomes are reported per seed and projection. The experiment is not forced to produce a desired improvement.

## Interpretation boundary

This is a one-layer, 32-dimensional synthetic mechanism experiment using the actual LCSI record encoder and cross-attention modules. It is not natural-language generalization or canonical 48-layer capability evidence. Any production integration requires a separate checkpoint-backed serving and regression review.
