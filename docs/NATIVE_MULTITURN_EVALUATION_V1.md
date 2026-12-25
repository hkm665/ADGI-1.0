# Native multi-turn Chinese dialogue evaluation

> **Acceptance status:** benchmark implementation is separate from test mocks. It has not yet established that the current 12-layer bootstrap checkpoint passes multi-turn Chinese capability acceptance; run it only against an exact checkpoint SHA and retain per-case output.

## Purpose

This benchmark runs an actual native checkpoint through `NativeTransformerLanguageProvider`
and the production `NLPSystem.process()` conversation path. It is not a mock-provider
integration test and does not infer comprehension from JSON validity.

## Dataset contract

The input is one UTF-8 JSON document. The evaluator accepts both
`adgi-native-multiturn-eval-v1` (legacy ten-field frames) and
`adgi-native-multiturn-eval-v2` (eleven-field V2 frames). New heldout releases
should use V2.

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

Each case is replayed as a fresh conversation, with all turns in order. The report includes
checkpoint digest, prompt contract version, dataset digest, per-field exact match,
per-turn exact match, per-case exact match, context-truncation flags, and mismatches.

## Interpretation boundary

Exact-match scores are diagnostics, not a universal comprehension score. A passing run
does not establish general language understanding, truth grounding, causal reasoning,
safety, or deployment readiness. No acceptance threshold is embedded in this harness;
the threshold must be specified and frozen before looking at heldout results.
