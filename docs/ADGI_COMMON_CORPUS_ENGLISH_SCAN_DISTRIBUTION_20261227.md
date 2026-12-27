# Common Corpus bounded English scan — source/token distribution

**Date:** 2026-12-27
**Dataset revision:** `41a168bb09f9f77ab1161c1ad2dd6c82b0172d0b`
**Workflow run:** [52089782820](https://github.com/hkm665/ADGI-1.0/actions/runs/52089782820)
**Artifact:** `adgi-common-corpus-english-review-sample`

## Scope and reproducibility

- Scanned at most 50,000 records from 8 deterministically selected Parquet files.
- Found 13,217 non-empty records labelled English, distributed across 65 collection labels.
- All 13,217 English-labelled candidate records had a numeric `token_count`; the sum was 68,484,632.
- The workflow selected 20 English records for human review using deterministic reservoir sampling (seed 1729).
- Dataset revision is pinned in the manifest; the artifact is review-only.

**Important limitation:** this is a bounded scan of selected files, not a full-dataset census or a representative random sample of all Common Corpus records. The collection and token proportions below apply only to this scan window. The language label is metadata, not a guarantee that every text is monolingual or clean English.

## Highest-volume collections in this scan

| Collection | Records | Tokens | Share of scanned English-labelled tokens |
|---|---:|---:|---:|
| USPTO | 2,089 | 13,542,482 | 19.77% |
| English-PD | 1,210 | 12,480,396 | 18.22% |
| OpenAlex | 678 | 12,226,353 | 17.85% |
| US-PD-Newspapers | 1,507 | 8,998,638 | 13.14% |
| US-PD-Books | 362 | 3,684,970 | 5.38% |
| Court Listener | 1,151 | 2,295,488 | 3.35% |
| StackExchange | 2,046 | 1,703,025 | 2.49% |
| dotgov | 219 | 1,463,042 | 2.14% |
| French-Science-Pile | 122 | 1,147,017 | 1.67% |
| Creative Commons Common Crawl (CCC) | 467 | 1,098,525 | 1.60% |

The five largest collections contribute **74.37%** of the scanned token total; the top three contribute **55.85%**. StackExchange has 2,046 records but contributes only 2.49% of tokens, while OpenAlex has 678 records and contributes 17.85%. Document-count weighting would therefore badly misstate the actual training mixture.

## Engineering implications

1. Do not train on the raw concatenated stream as-is. Introduce source-family allowlists and explicit per-source token budgets.
2. Keep general prose, reference/encyclopedic text, technical Q&A, scholarly writing, patents, legal records, government material, and historical OCR as separate strata.
3. Do not infer that high-volume sources are high-quality or legally cleared. In particular, patents and legal/court collections need dedicated suitability, privacy, and license review.
4. Treat StackExchange and other question/answer-like sources as a distinct potential dialogue-support stratum, not as a substitute for a curated conversational dataset.
5. Add text-language verification, boilerplate/OCR quality checks, near-duplicate detection, and per-source attribution/share-alike review before any training eligibility decision.
6. Build the bilingual mixture from independently audited language strata and token budgets; do not infer Chinese/English ratios from this English-only scan.

## Decision

Common Corpus remains a **candidate source**, not an approved training corpus. This scan provides enough evidence to reject naive document-count mixing and to justify source-stratified token budgeting, but it does not justify selecting final weights or starting training. Next audit should be stratified by collection (not only evenly selected Parquet files), with a larger review sample for the largest source families and separate Chinese coverage.

Manifest fields remain `training_eligibility=NOT_APPROVED` and `training_status=NOT_TRAINED`. No model training was started.