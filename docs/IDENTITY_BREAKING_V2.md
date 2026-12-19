# Identity-Breaking Factorized Address Retrieval v2

## Purpose

This experiment tests whether the native Transformer can align query-side and
record-side address representations when semantic IDs, token identities,
candidate positions, and record-to-value assignments cannot provide shortcuts.

It is a synthetic address-retrieval experiment. A passing result is not evidence
of unconstrained compositional reasoning or natural-language understanding.

## Data construction

- Entity address factors: A,B in {0,...,5}.
- Relations: r in {0,1,2}.
- The 6x6 pair grid is split by (A+B) mod 3 = 0: 12 held-out pairs and
  24 training pairs. Every individual A and B value occurs in training.
- Each entity pair has three relation rows. These share the same entity LHS but
  carry three distinct RHS values, so ignoring relation creates distractors.
- Each seed independently permutes query-side A/B/relation token mappings and
  record-side A/B/relation token mappings. Query and record role/factor token
  namespaces are disjoint; BOS and SEP are intentionally shared delimiters.
- A per-seed random bijection maps the 108 semantic (A,B,relation) keys to
  opaque RHS value IDs. Those IDs are copy targets, not model input tokens.
- Training candidates contain only the 72 training keys. Held-out keys do not
  occur in training queries or training candidate records. Evaluation uses the
  full 108-key candidate inventory.
- Candidate rows and query order are independently shuffled on every training
  step. Evaluation also repeats with a fresh candidate permutation.

## Model and objective

The native Transformer encodes query prompts and record prompts separately.
The final separator-token hidden state is projected by one of three readers:

1. fixed_identity: no learned query/key projection;
2. shared_learnable: one shared learned projection;
3. independent_learnable: independent learned query and record projections.

For each query, the reader scores every candidate record. Cross-entropy trains
the correct record index; the returned value is copied from that record's RHS.
The primary acceptance mode is shared_learnable; other modes are diagnostic
comparators.

## Global margin

For query q_i, with its true record at candidate index t_i, compute cosine
scores over the complete evaluation candidate inventory:

    m_i = s(q_i,k_t_i) - max_{j != t_i} s(q_i,k_j)

Report each query's diagonal cosine, maximum off-diagonal cosine, margin,
positive-margin indicator, and copied RHS correctness. Aggregate mean and
minimum margin and positive-margin rate per seed. Accuracy alone is not a
sufficient acceptance measure.

## Negative controls

- Label shuffle: train on a per-seed random permutation of target candidate
  rows; evaluate against the original semantic mapping.
- Record-factor shift: alter the record-side B-factor mapping at evaluation
  while leaving query mapping and RHS assignments unchanged.
- Candidate permutation: reorder all candidates and verify predictions by
  RHS value remain invariant.
- Degenerate model test: zero all model and reader parameters; the resulting
  zero margins and poor accuracy must fail the acceptance conditions.

## Leakage and shortcut audits

The report records per-seed hashes for query factor mappings, record factor
mappings, RHS mapping, training keys, and held-out keys. Runtime gates verify:

- training and held-out keys are disjoint and exactly match declared splits;
- all factor values are present in training;
- query and record token namespaces are disjoint;
- semantic entity IDs are absent from actual prompts;
- every entity has same-LHS/different-RHS relation distractors;
- the RHS mapping is bijective;
- the candidate inventory covers exactly the seen and held-out keys.

## Acceptance

The primary shared_learnable arm must achieve, for every seed:

- training and seen accuracy >= 0.95;
- held-out accuracy >= 0.95;
- held-out positive global-margin rate >= 0.95 and minimum margin > 0;
- exact candidate-order invariance.

Both negative controls must have held-out accuracy <= 0.50 for every seed.
All leakage/split audits must pass. Thresholds are not lowered after observing
results. A failure is reported as a failed experiment, not silently converted
to a test-only success.

## Interpretation boundary

A pass would show that this specific native Transformer plus reader learned a
cross-namespace factorized address alignment under this data construction.
It would not show general identity transfer outside the factor grammar, nor
language understanding. A next stage must vary the factor grammar, add
unseen relation compositions, alter prompt syntax, and evaluate on natural
language with independently authored held-out tasks.
