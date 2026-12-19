# Identity-breaking factor compositional transfer

## Question and claim boundary

These experiments test a narrow mechanism: whether independently parameterized
query and record encoders can align independently named entities from factor
attributes when the same factor values appear in both roles.

They are synthetic factor-address experiments, **not natural-language
understanding benchmarks**. The two-factor additive model uses the inductive
bias `P(E_a[a] + E_b[b])`. The held-out set is a modular subset `(a+b) % 3 == 0`,
not a random sample of arbitrary compositions. A successful result therefore
supports deterministic structural extrapolation under this additive hypothesis
class; it does not by itself establish general-purpose compositional or semantic
generalization.

## Protocol

- Six factor values are used in each position.
- Two-factor experiments: 36 pairs, 24 train and 12 held out via `(a+b) % 3 == 0`.
- Three-factor experiment: 216 tuples, 144 train and 72 held out via
  `(a+b+c) % 3 == 0`.
- Every factor value remains represented at every factor position in training.
- Query and record entities receive disjoint opaque namespace IDs, but those
  IDs are bookkeeping only. Actual model-input functions validate factor-index
  or prompt-token domains and reject namespace IDs.
- Query and record encoders have separate factor embedding tables and separate
  projections. No shared entity-ID embedding is provided.
- Evaluation retrieves held-out queries from the full candidate set.

## Controls and diagnostics

- **Factor-order control:** swap the two query factors and require retrieval of
  the correspondingly swapped ordered pair; this checks distinction between
  `(a,b)` and `(b,a)`.
- **Record relabeling equivariance:** shift a record-side attribute bijectively
  and remap the target to the row now carrying the same transformed attributes.
  This is a positive control for content-based addressing.
- The old original-row corruption score is retained as diagnostic only. It is
  not a separate acceptance gate: a high relabeling-equivalence score already
  constrains the old-row identity score to be low.
- The two-factor experiment reports a fixed-seed, coverage-preserving sample-size
  curve (6, 8, 12, 18, 24 pairs) and a random-label control. The latter is
  interpretable only if its own training split is fitted to the same threshold.
- Artifacts retain per-seed train fit, held-out accuracy, control targets, and
  diagnostic data.

## Acceptance and interpretation

The strict 0.95 per-seed training-fit and held-out thresholds remain unchanged.
The order-sensitivity and record-relabeling positive-control thresholds are
also 0.95 per seed. Random-label and sample-size results are reported as
diagnostics and do not silently substitute for primary acceptance gates.

A pass means this particular factor-address mechanism extrapolated the
specified modular holdout under the stated inductive bias and disjoint entity
namespaces. It does not prove that a pretrained Transformer or ADGI understands
natural-language entities, relations, or arbitrary unseen compositions.

## Reproduction

```bash
python -m scripts.context_identity_breaking_factor_transfer \
  --steps 600 \
  --output artifacts/identity_breaking_factor_transfer.json
```

The script exits non-zero if any primary acceptance gate fails.