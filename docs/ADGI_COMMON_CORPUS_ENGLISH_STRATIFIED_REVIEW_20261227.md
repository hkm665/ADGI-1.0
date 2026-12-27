# Common Corpus English-label stratified review — findings

**Date:** 2026-12-27
**Dataset revision:** `41a168bb09f9f77ab1161c1ad2dd6c82b0172d0b`
**Workflow run:** [52091381987](https://github.com/hkm665/ADGI-1.0/actions/runs/52091381987)
**Artifact:** `adgi-common-corpus-english-review-sample`

## Sampling design and result

- Scan cap: 50,000 records across 8 deterministically selected Parquet files.
- English metadata-label candidates: 13,217 records, 68,484,632 known tokens.
- Source labels observed among those candidates: 65.
- Review selection: the existing global English reservoir target of 20, plus an additional reservoir quota of up to 5 records per collection.
- Final sample: 302 unique text hashes across all 65 observed collection labels. Fourteen collections had fewer than 5 candidates in the bounded scan and therefore could not meet the per-collection target.
- The sample is for manual review only; no sample text was used for training.

## What manual spot checks show

Spot checks across selected collections found that the metadata value `language=en` is not a sufficient quality gate for English pretraining. Examples include:

- `German-PD` produced an English historical passage in one inspected row and a mixed German/English glossary-like passage in another.
- `Open Korean Historical Corpus - Naver News Library` produced a very short `VILAC / VILAC` text fragment rather than useful English prose.
- `French-Science-Pile` samples were English-language research metadata/abstract text despite the collection label; collection names identify source families, not necessarily the language of every extracted text.
- `USPTO` samples were patent abstracts/claims and OCR-like patent-page text, not ordinary conversational prose.
- `US-PD-Newspapers` samples included historical newspaper prose mixed with market tables and OCR artefacts.
- `StackExchange` samples were genuine technical question/answer text, but the inspected examples were short and code-centric.
- `dockets` samples were legal filing title sequences and docket boilerplate, not natural conversational language.
- `VoxPopuli` samples were parliamentary speech fragments, a potentially useful spoken-language domain but not automatically clean dialogue.

These are qualitative spot checks, not a measured language-identification error rate or a statistically representative quality estimate. The sample deliberately gives small collections a review floor, so it must not be used to infer corpus-wide source proportions.

## Consequences for ADGI corpus preparation

1. Treat source `collection` and metadata `language` as separate dimensions. Do not assume collection name proves text language, or that `language=en` proves the body is English.
2. Add independent text-level language identification and a minimum-confidence gate before source budgeting. Route uncertain, mixed, and non-English records to a reject/review bucket rather than silently training them as English.
3. Add quality classes for prose, academic metadata/abstracts, patent claims, legal boilerplate, OCR/table fragments, code-heavy Q&A, and speech transcripts. These should not share one undifferentiated sampling pool.
4. Retain a dedicated technical Q&A stratum only after rights review and quality filtering; it may support technical instruction but cannot stand in for broad conversational data.
5. Keep source-specific rights review independent from language and quality checks. A useful English text is not necessarily approved for training.

## Decision and next gate

Common Corpus remains `NOT_APPROVED` and `NOT_TRAINED`. The next required audit should run a text-level language detector on a larger, source-stratified sample, report per-collection English precision and uncertainty, and manually review borderline cases. Only after that should source-family token budgets be proposed. No formal pretraining is authorized by this report.

## Implementation and test status

The audit script now supports `--per-collection` deterministic reservoir quotas in addition to the global per-language sample. The workflow uses `--per-collection 5`. The stratified sampling workflow completed successfully; the follow-up regression test initially exposed an assertion that conflated the global sample with the additional per-collection quota. That assertion has been corrected in commit `d8fdf731808eb765289d53713b6348adca85c055`; its CI result is pending at the time this report was written.