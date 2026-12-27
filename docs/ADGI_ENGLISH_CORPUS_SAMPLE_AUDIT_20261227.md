# ADGI English-only corpus sample audit — 2026-12-27

## Decision

**Result: sample discovery succeeded; corpus is NOT approved for training.**

The first bounded audit of PleIAs/Common Corpus found English records and produced a 20-record review sample. This is sufficient to expose schema and source-mix issues, but it is not a representative corpus census, legal review, or training-quality acceptance.

## Reproducibility

- Dataset: `PleIAs/common_corpus`
- Requested revision: `main`
- Immutable revision resolved by the audit: `41a168bb09f9f77ab1161c1ad2dd6c82b0172d0b`
- Workflow run: `52080062992`
- Workflow job: `161034433946`
- Repository branch: `adgi/12-layer-attention-diagnostics-20261226`
- Script: `scripts/audit_common_corpus_sample.py`
- Selected parquet files: 8 deterministic spread files
- Scan cap: 50,000 records
- Sample quota: 20 English records
- Seed: 1729
- Sample SHA-256: `e54602fd4959319e8e2766d48f31c195c87326fa288dea28beb5d70ba7a60a6c`
- Workflow artifact: `adgi-common-corpus-english-review-sample` (7-day retention; review-only)

## Observed sample statistics

Within the selected parquet files and bounded 50,000-record scan:

- English-labelled candidates: 13,217
- Selected English records: 20
- Candidate records missing a license value: 0
- Candidate records missing an identifier: 1
- Selected records missing a license value: 0
- Selected records missing an identifier: 0
- Selected records with token counts: 20
- Sum of selected records' published token_count values: 100,345
- Selected collections represented: 13

Selected-record license labels:

| License label | Records |
|---|---:|
| Public Domain | 11 |
| CC-By-SA | 3 |
| Open Parliament Licence v3.0 | 3 |
| CC-By | 2 |
| Various open science | 1 |

These are source metadata labels, not independent evidence that ADGI has permission to train on each document. The exact license text, source terms, attribution/share-alike requirements, jurisdiction, and intended use still need review.

## Important findings

1. The dataset's `language` field contains display names such as `English` and `Chinese`, not ISO codes such as `en` and `zh`. The sampler now normalizes the English and Chinese display names explicitly. The earlier zero-English result was a sampler normalization defect, not evidence that the dataset lacked English.
2. The selected sample spans heterogeneous collections: public-domain books and newspapers, USPTO records, parliamentary answers, StackExchange, Wikipedia, OpenAlex, legal dockets, and other collections.
3. The 20 records are not uniformly suitable for general dialogue pretraining. The sample includes OCR-like historical text, highly specialized patent/legal material, short Q&A, and web-derived material. Some source families require additional PII, source-rights, content-quality, and opt-out checks.
4. A small sample can identify hazards but cannot establish the quality or rights profile of the full corpus. The scan covers only the selected shards and bounded prefix; it is not a random sample of the entire hosted dataset.

## Next acceptance work

- Inspect all 20 review records and their original source references without copying copyrighted text into the repository.
- Exclude or separately quarantine source families with unclear rights, PII exposure, noisy OCR, low-value boilerplate, or unsuitable content.
- Expand the English sample across additional shards and measure collection/domain/length distribution.
- Verify each retained record's exact source license and obligations; record explicit reviewer approval against the frozen corpus fingerprint.
- Perform deduplication, near-duplicate/source-lineage grouping, quality filtering, and train/validation/test split checks.
- Only after explicit rights approval and corpus freeze may the 12-layer from-scratch pretraining run begin.

## Training gate

The generated manifest remains `training_eligibility: NOT_APPROVED` and `training_status: NOT_TRAINED`. No pretraining was started from this sample.
