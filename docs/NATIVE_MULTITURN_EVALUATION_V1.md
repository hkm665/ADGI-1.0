# Native multi-turn Chinese dialogue evaluation

## Purpose

This benchmark runs an actual native checkpoint through `NativeTransformerLanguageProvider`
and the production `NLPSystem.process()` conversation path. It is not a mock-provider
integration test and does not infer comprehension from JSON validity.

## Dataset contract

The input is one UTF-8 JSON document with schema
`adgi-native-multiturn-eval-v1`:

- `metadata.annotation_status` must be `human_adjudicated`.
- `metadata.annotator_count` must be at least 2; disagreements must be adjudicated.
- `metadata.split` must be `heldout`.
- `dataset_version`, `license`, and `source_manifest` are required provenance.
- Each case has a unique `id`, a `phenomena` list, and ordered `turns`.
- Every turn has `text` and an `expected_semantic_frame` containing exactly the
  ten fields in `adgi.native_semantic_prompt.SEMANTIC_FRAME_FIELDS`.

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
