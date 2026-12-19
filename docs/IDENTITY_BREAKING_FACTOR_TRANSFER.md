# Identity-breaking factor compositional transfer

## Question

Can a query encoder and a record-key encoder learn to align a symbol from its
attributes when the query-side and record-side symbol identities are disjoint,
and when a subset of attribute combinations is withheld from training?

This experiment isolates compositional address transfer. It is not a natural
language benchmark and does not establish general language understanding.

## Protocol

- Each symbol is described by two categorical factors.
- The four diagonal combinations are sealed for evaluation.
- The remaining twelve combinations are used for training; every individual
  factor value appears in the training split.
- Query and record symbols receive disjoint opaque ID namespaces. These IDs
  are bookkeeping only and are not passed to the model.
- Query and record encoders have separate factor embedding tables and separate
  projections. Alignment must be learned from the observed cross-side lookup
  task rather than copied from a shared token embedding row.
- Evaluation retrieves each held-out query from a candidate set containing all
  sixteen factor combinations.
- A negative control permutes one factor on the record side at evaluation.

## Acceptance

The existing strict threshold is preserved: held-out accuracy must be at least
0.95 for every fixed seed. The attribute-permutation control must fall below
0.50 for every seed, confirming that the evaluator depends on the factor
evidence rather than an accidental fixed answer. Report all seed-level values;
do not replace the per-seed gate with a mean.

## Interpretation boundaries

A pass would show that this small additive factor-address mechanism can transfer
to unseen factor combinations under disjoint symbol namespaces. It would not
prove that a pretrained Transformer or ADGI understands natural-language
entities, relations, or arbitrary unseen compositions. A failure is useful
evidence that even this restricted alignment mechanism is not yet robust.

## Reproduction

Run:

```bash
python -m scripts.context_identity_breaking_factor_transfer \
  --steps 600 \
  --output artifacts/identity_breaking_factor_transfer.json
```

The script exits non-zero if any strict gate fails.
