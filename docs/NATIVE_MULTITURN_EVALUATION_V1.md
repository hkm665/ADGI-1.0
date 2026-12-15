# Native multi-turn Chinese dialogue evaluation

## Purpose

This benchmark runs an actual native checkpoint through `NativeTransformerLanguageProvider`
and the production `NLPSystem.process()` conversation path. It is not a mock-provider
integration test and does not infer comprehension from JSON validity.

## Dataset contract

The input is one UTF-8 JSON document. The evaluator accepts three versioned contracts:
- V1: legacy ten-field semantic frames.
- V2: eleven-field frames including `discourse_updates`.
- V3: V2 frames plus human-adjudicated dialogue-state transition expectations.

New heldout releases intended to measure correction/retraction/conflict handling
should use V3. V1 and V2 remain readable for historical comparisons.

- `metadata.annotation_status` must be `human_adjudicated`.
- `metadata.annotator_count` must be at least 2; disagreements must be adjudicated.
- `metadata.split` must be `heldout`.
- `dataset_version`, `license`, and `source_manifest` are required provenance.
- Each case has a unique `id`, a `phenomena` list, and ordered `turns`.
- Every turn has `text` and an `expected_semantic_frame` containing exactly the
  exact fields for the selected schema. V1 uses
  `SEMANTIC_FRAME_FIELDS`; V2 uses `SEMANTIC_FRAME_FIELDS_V2`, which adds
  `discourse_updates` for explicit cross-turn supplements, corrections,
  retractions, and clarifications.

Every heldout release must cover all ten phenomena:

1. coreference
2. ellipsis
3. correction
4. negation
5. persistent_constraints
6. temporal_reference
7. ambiguity
8. multi_intent
9. false_premise
10. topic_shift

V2 correction labels should identify the target prior turn when possible, the
affected field or scope, and old/new values when known. An update is a proposed
discourse interpretation; it does not mutate prior turns or world state.

The validator rejects synthetic/unreviewed labels, non-heldout splits, missing provenance,
incomplete semantic frames, and incomplete phenomenon coverage. The metadata is a
declared provenance contract, not cryptographic proof that annotation work occurred;
reviewers must inspect the cited source and adjudication records.

## Run

```bash
python scripts/evaluate_native_multiturn_dialogue.py \
  --dataset path/to/adjudicated-heldout.json \
  --checkpoint path/to/native-checkpoint.pt \
  --output artifacts/native-multiturn-evaluation.json \
  --device cpu
```

Each case is replayed as a fresh conversation, with all turns in order. V1/V2 datasets emit report schema `adgi-native-multiturn-eval-report-v1`; V3
emits `adgi-native-multiturn-eval-report-v2`. The report includes checkpoint
digest, prompt contract version, dataset digest,
per-field exact match, per-turn exact match, per-case exact match, context-truncation
flags, and mismatches. V3 additionally reports dialogue proposal item precision/recall,
reducer-status accuracy, target-validation accuracy, conflict-latch blocking accuracy,
proposal-status accuracy, context-completeness accuracy, and exact transition-turn rate. These are scored
against the human-adjudicated V3 labels, not inferred from proposal availability.

## Interpretation boundary

Exact-match and transition scores are diagnostics, not a universal comprehension score.
A V3 score measures whether the candidate dialogue-state proposal matches adjudicated
transition labels; it still does not establish that the proposed state is true or should
be automatically applied. A passing run does not establish general language understanding,
truth grounding, causal reasoning, safety, or deployment readiness. No acceptance threshold is embedded in this harness;
the threshold must be specified and frozen before looking at heldout results.
