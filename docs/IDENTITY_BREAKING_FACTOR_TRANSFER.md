# Identity-breaking factor-address transfer

## Question

Can independently parameterized query and record encoders align factor-address
representations when query-side and record-side symbol namespaces are disjoint,
and when a subset of factor combinations is withheld from training?

This is a synthetic mechanism study. It is not a natural-language benchmark
and does not establish general language understanding.

## Pair experiment protocol

- Six values are used for each of two ordered factors, producing 36 pairs.
- Held-out pairs satisfy `(factor_a + factor_b) % 3 == 0` (12 pairs); the
  remaining 24 pairs are used for training.
- Every factor value occurs in each factor position in the training split.
- Query and record symbols receive disjoint opaque bookkeeping namespaces.
  The actual encoder methods reject values outside the factor-index domain;
  tests explicitly pass namespace IDs and verify that both encoders reject
  them.
- Query and record encoders have independent factor embeddings and projections.
  Their hypothesis class is additive:
  `P(E_a[a] + E_b[b])`.
- The native Transformer experiment uses distinct role tokens and factor
  attribute tokens. Opaque symbol namespace IDs are not prompt tokens and are
  rejected by the prompt-construction guard.
- Five fixed seeds are evaluated separately. Training fit and held-out
  accuracy each require at least 0.95 for every seed.

## Controls

### Ordered-factor sensitivity

The held-out set contains five swapped ordered pairs, such as `(1,2)` and
`(2,1)`. The evaluator reports whether both queries retrieve their own
distinct ordered records. This directly checks that the two factor positions
are not collapsed into an unordered set.

### Candidate relabeling invariance

The candidate record rows are permuted by a bijection on one factor, and
targets are remapped to the rows now carrying the same factor pair. The
resulting accuracy is a protocol sanity check for candidate reindexing. Since
opaque symbol IDs are excluded from model inputs by construction, this is not
independent evidence of semantic identity or a discovery that the model
learned to ignore symbol IDs.

### Shuffled training labels

A fixed seed-dependent permutation is applied to the training target indices.
The shuffled model must still fit its shuffled training targets (at least
0.95), while held-out queries are evaluated against the original identity
mapping. This checks whether the held-out result depends on the systematic
training correspondence rather than a fixed answer shortcut.

### Sample-efficiency curve

Nested training subsets of 6, 8, 12, 16, and 24 pairs are evaluated. The
six-pair anchor covers every factor value once in each position but contains
few cross-factor observations. The curve reports per-seed train and held-out
accuracy. The strict gates require the six-pair model to fit its training
subset but remain below 0.50 held-out accuracy, and the twelve-pair model to
fit and reach at least 0.95 held-out accuracy for every seed.

## Interpretation boundaries

The model class explicitly assumes additive factor composition. The modular
held-out split is compatible with that inductive bias. A pass therefore means
that this additive factor-address mechanism extrapolates deterministically
from the specified training subset to the specified held-out subset. It does
**not** establish unconstrained compositional generalization, arbitrary
relational reasoning, natural-language understanding, or native Transformer
generalization. Those require separate tasks whose target mappings are not
already determined by the model's additive hypothesis class.

A failed shuffled-label or sample-efficiency control is useful evidence that
the model or training protocol is not behaving as intended. All seed-level
values and the complete split are stored in the JSON artifact; do not replace
per-seed gates with a mean.

## Reproduction

Run:

```bash
python -m scripts.context_identity_breaking_factor_transfer \
  --steps 600 \
  --output artifacts/identity_breaking_factor_transfer.json
```

The script exits non-zero if any acceptance gate fails.
