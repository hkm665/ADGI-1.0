# Frozen 44-Symbol / 3-Slot Pointer-Copy Q/K Factorial

## Scope

This is a synthetic mechanism experiment for compositional address retrieval and explicit pointer-copy. It is not a natural-language benchmark, not a trained language-model claim, and not a canonical 48-layer capability test. The model uses a one-layer, 32-dimensional mechanism configuration so the experiment isolates the address and reader contract.

## Frozen inventory

- Factor A: 6 values; factor B: 8 values.
- Excluded pairs: (0,0), (1,1), (2,2), (3,3).
- Remaining inventory: exactly 44 pairs.
- Held-out pairs (fixed): (0,4), (0,5), (1,5), (1,6), (2,6), (2,7), (3,0), (3,7), (4,0), (4,1), (5,1), (5,2).
- Train pairs: exact complement, 32 pairs.
- Every pair has three slots. Key is (A, B, slot).
- Train: 96 records. Held-out: 36 records. Global candidate inventory: 132 records.
- Every A value, every B value, and every slot value occurs in training.
- Each pair's three slots share the same A/B LHS and have different RHS values.
- All 132 RHS value IDs are globally unique and do not occur in address prompts.

Query A/B/slot tokens and record A/B/slot tokens use disjoint token namespaces. Semantic symbol IDs never enter prompts. Each seed independently randomizes query-side factor maps, record-side factor maps, and the 132-key-to-RHS bijection.

## 12-arm factorial

Cross four encoder paths with three reader projections:

| Query encoder | Record encoder | Reader projection |
|---|---|---|
| contextual | contextual | fixed identity |
| contextual | contextual | shared learnable |
| contextual | contextual | independent learnable |
| raw factor-embedding mean | raw factor-embedding mean | all three projections |
| contextual | raw factor-embedding mean | all three projections |
| raw factor-embedding mean | contextual | all three projections |

The table denotes the full 4 × 3 factorial (12 arms). All arms for a seed use the same initial Transformer state, optimizer schedule, query order, candidate order, and training steps. Only the declared encoder path and projection factor changes. Five seeds and 600 optimizer steps per arm are the canonical run.

## Training and leakage audit

Each optimizer step trains only on the 96 train keys. Query keys, record-address keys, and target keys are explicitly checked against the train inventory before the forward pass. The artifact persists each step's full query-order and candidate-order index arrays, the schedule hash covering those orders and train inventory, and a separate train-only audit hash. Held-out keys appear only in evaluation candidate inventory and evaluation queries.

The label/query-record shuffle negative control uses an independently seeded complete derangement of the 96 training targets. Evaluation gold remains the original held-out (A,B,slot) mapping.

## Pointer and copy semantics

The Transformer encodes only address fields (A,B,slot). The reader emits a distribution over the 132 candidate record pointers. Copy probabilities are the pointer probabilities aggregated by each record's RHS field.

Because RHS values are globally unique, the pointer distribution and soft-copy distribution are a bijective re-indexing. Consequently:
- pointer top-1 and copy top-1 are algebraically equivalent, not independent capability gates;
- soft-copy gold mass equals pointer gold-record mass as an implementation invariant;
- the artifact reports pointer top-1 record index, pointer top-1 RHS ID, soft-copy distribution sum, soft-copy gold mass, and soft-copy top-1 RHS ID;
- copy-mapping bijectivity is a data audit.

Address accuracy, copy accuracy, and end-to-end accuracy are all reported, but are not counted as three independent sources of evidence.

## Margins and positive control

For each of 36 held-out queries:
- Global margin is the score of the correct (A,B,slot) record minus the maximum score of the other 131 records.
- Same-LHS slot margin is the correct slot score minus the maximum of the other two slots sharing the same (A,B).
- The strict acceptance rule is 36/36 positive margins and minimum margin > 0. If a future protocol relaxes the positive count to 35/36, it must not simultaneously require minimum margin > 0.

Candidate-row permutation is a positive control: record address, RHS, and row index move together. Predictions and canonicalized address score distributions must remain invariant.

## Negative controls

1. **Record-value derangement:** apply a true derangement to the 132 RHS values while leaving all address prompts unchanged. Pointer scores and global/same-LHS margins must remain exactly invariant (within numeric tolerance); copied values follow the permuted RHS mapping. Do not assume value accuracy must always be zero, because a model's incorrect pointer can coincide with a deranged gold value.
2. **Record-key permutation:** permute the 132 record addresses among rows while keeping RHS values attached to their original rows. Query gold remains the original key. The address set remains complete; a correct address pointer should still find the query key, while its copied RHS is now detached from that key.
3. **Label/query-record shuffle training:** train the designated primary arm on a seeded derangement of train query-to-record targets; held-out gold remains original. Report per-seed hits and exact one-sided binomial tail probabilities for global 132-way chance 1/132 and same-LHS 3-way chance 1/3. For the ten-seed confirmatory run there are two negative-control families per seed (20 tests total). With family-wise alpha 0.05, Bonferroni alpha is 0.0025 per test: at least 4/36 global 132-way hits or at least 21/36 same-LHS 3-way hits reject chance. The acceptance limits are therefore at most 3/36 and 20/36, respectively.

## Confirmatory paired Q/K symmetry test

The earlier PR227 and PR228 runs are exploratory evidence. This confirmatory run uses ten new seeds, disjoint from both exploratory seed sets:
10007, 20011, 30013, 40009, 50021, 60013, 70001, 80021, 90001, and 100003.
The earlier exploratory artifacts are not included in the confirmatory p-value.

Within each seed, pair the matched and asymmetric record-encoder path for the same query encoder and projection:
- Qctx/Kctx versus Qctx/Kraw;
- Qraw/Kraw versus Qraw/Kctx.

This yields six paired comparisons per seed (two query encoders × three projections). A matched win means the matched arm passes the strict 36/36 held-out global-positive-margin gate while its paired asymmetric arm does not. An asymmetric win is the reverse; both pass or both fail is a tie.

To avoid treating six correlated arm comparisons from one initialization as independent observations:
- A **positive seed** requires at least 4 of 6 matched wins and zero asymmetric wins.
- A **negative seed** requires at least 4 of 6 asymmetric wins and zero matched wins.
- All other seeds are ties.
- The confirmatory primary gate requires at least 7 positive seeds out of 10, zero negative seeds, and a one-sided exact sign-test p-value <= 0.01, with independent seed as the inference unit.

This comparison gate replaces the inappropriate requirement that all twelve factorial arms pass. The asymmetric arms are deliberate comparison conditions; their failure is informative and must not automatically fail the experiment. However, all twelve arms must still pass integrity controls: train-only audit, same-LHS slot margins, candidate-row permutation, record-key/value controls, pointer/soft-copy algebraic invariants, paired initialization/schedule, and all inventory/split checks. The label-shuffle negative control must pass for every seed.

## Acceptance and interpretation

Report every seed and arm independently, including address/copy accuracy, global and same-LHS margins, minimum margins, failed query keys, all six within-seed paired outcomes, candidate-order checks, record-key/value controls, and schedule/audit hashes. Do not replace per-seed outcomes with pooled accuracy.

A successful result supports only the stated synthetic factorized address/pointer-copy mechanism under this exact inventory and model configuration. It does not demonstrate natural-language compositional generalization, production retrieval reliability, or trained 48-layer ADGI language capability.
