# LCSI legacy record encoder vs shared Transformer address encoder

## Question

The native ADGI model currently has two distinct representation paths:

- Query tokens pass through the Transformer blocks.
- Cognitive-state records pass through `ADGINativeTransformer.encode_cognitive_state_records`, which adds context-type embeddings, a position-conditioned residual MLP, and masked-mean pooling.

Earlier 44-symbol experiments found that query/key paths that use the same encoder family are much more stable than asymmetric paths. This experiment asks whether the production LCSI record encoder is the source of the address-space mismatch, and whether encoding record addresses through the same Transformer layers as query addresses removes it.

This is a mechanism experiment. It does not change the default runtime encoder.

## Frozen protocol

- Factor space: 6 × 8.
- Excluded pairs: (0,0), (1,1), (2,2), (3,3).
- Held-out pairs: (0,4), (0,5), (1,5), (1,6), (2,6), (2,7), (3,0), (3,7), (4,0), (4,1), (5,1), (5,2).
- Train/held-out: 32/12 pairs.
- Three slots per pair: 96 train records, 36 held-out records, 132 total candidates.
- Query and record factor-token namespaces are independently permuted per seed.
- Each seed receives 132 unique RHS sidecar IDs. The 36 held-out RHS IDs never occur in training.
- RHS IDs are not supplied to any address encoder or LM vocabulary readout.

## Encoder and projection arms

Four paired encoder paths, each crossed with three projection modes:

| Query | Record key | Meaning |
|---|---|---|
| contextual Transformer | contextual Transformer | matched contextual baseline |
| raw factor embeddings | raw factor embeddings | matched raw baseline |
| contextual Transformer | legacy LCSI record encoder | production-path comparison |
| raw factor embeddings | legacy LCSI record encoder | second LCSI comparison |

Projection modes are fixed identity, shared learnable, and independent orthogonal.

The legacy LCSI key arm calls the actual `model.encode_cognitive_state_records` method. It uses positional field type IDs 0–5, the configured LCSI record MLP, and masked-mean pooling. It receives only the address prompt; RHS values remain in the separate sidecar.

The shared Transformer key arm applies the same Transformer layer range used by the query contextual arm to the record address prompt. It does not use the LCSI record MLP.

## Training and controls

- Five new seeds: 10007, 20011, 30013, 40009, 50021.
- 600 optimizer steps per arm and seed.
- Same per-seed initialization and training schedule across all 12 arms.
- Every optimizer step reconstructs query, candidate, and target key sets and asserts train-only membership.
- Candidate-row permutation is a positive control.
- Record-value derangement keeps original gold labels fixed, must preserve address scores, makes copy follow the altered sidecar, and reports copy/end-to-end accuracy against the original gold.
- Record-key derangement permutes address keys independently of sidecar values; address retrieval must remain invariant while address-to-value binding is broken.
- Query-to-record supervision derangement is trained separately for both the matched contextual baseline and the legacy LCSI key arm.
- For the 10 planned seed-by-negative-control-arm tests, Bonferroni alpha is 0.005 per test. The fixed rejection thresholds remain at least 3/36 hits for 132-way chance and at least 20/36 hits for same-LHS 3-way chance.

## Acceptance contract

The run is scientifically valid only if:

1. The frozen split, inventory, disjoint namespaces, and sidecar isolation pass for every seed.
2. All matched encoder positive-control arms (contextual/contextual and raw/raw, all three projections) achieve 36/36 held-out accuracy and strictly positive global and same-LHS slot margins for every seed.
3. All 12 arms pass per-step leakage audit, candidate-row permutation, record-value derangement, record-key permutation, and pointer/copy mass invariants.
4. Both label-shuffle negative controls pass for every seed.

The legacy LCSI arms are the object of investigation. Their success or failure is reported per seed and projection; they are not required to fail for the experiment to be valid. This avoids encoding the desired scientific outcome into the workflow exit code.

## Interpretation boundary

A positive result for the shared Transformer key path would support changing the address representation used by LCSI in a later, separately reviewed integration. It would not by itself establish natural-language generalization, arbitrary relational reasoning, or canonical 48-layer model capability. No production default is changed by this experiment.
