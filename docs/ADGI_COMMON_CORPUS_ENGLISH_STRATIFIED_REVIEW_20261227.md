# Common Corpus English-label stratified review — findings

**Date:** 2026-12-27
**Dataset revision:** `41a168bb09f9f77ab1161c1ad2dd6c82b0172d0b`
**Stratified sampling run:** [52091381987](https://github.com/hkm665/ADGI-1.0/actions/runs/52091381987)  
**Language-identification run:** [52091654018](https://github.com/hkm665/ADGI-1.0/actions/runs/52091654018)
**Artifact:** `adgi-common-corpus-english-review-sample`

## Sampling design and result

- Scan cap: 50,000 records across 8 deterministically selected Parquet files.
- English metadata-label candidates: 13,217 records, 68,484,632 known tokens.
- Source labels observed among those candidates: 65.
- Review selection: the existing global English reservoir target of 20, plus an additional reservoir quota of up to 5 records per collection.
- Final sample: 302 unique text hashes across all 65 observed collection labels. Fourteen collections had fewer than 5 candidates in the bounded scan and therefore could not meet the per-collection target.
- The sample is for manual review only; no sample text was used for training. The language detector inspected each selected row's first 1,200 characters (the review preview), not the complete document.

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

## Text-level language identification result

The subsequent language-ID workflow completed successfully. Across the 302 selected rows:

| Detector result | Rows | Share of all selected rows |
|---|---:|---:|
| Detected English (`en`) | 278 | 92.05% |
| Detected non-English | 20 | 6.62% |
| Too short to classify (<80 characters) | 4 | 1.32% |
| **Total** | **302** | **100%** |

Among the 298 rows for which the detector returned a language, 278 were labelled English and 20 were labelled otherwise (6.71%). Non-English detector labels were: German 6, French 5, Latin 2, and one each for Spanish, Portuguese, Italian, Greek, Swedish, Hebrew, and Welsh.

Examples of clear metadata/body mismatches include Spanish text in a `dotgov` row, Portuguese in `Creative Commons Common Crawl`, French in `French-Science-Pile`, German in `Eurlex`, and Italian/Greek in `Eurlex`. Some other non-English predictions were on OCR-heavy or highly corrupted text (for example, UN document fragments and historical archive captures), where the detector may itself be wrong.

**Interpretation limits:** 92.05% is not a measured corpus-wide English precision or accuracy. This is a deliberately source-stratified review sample, not a probability sample of all candidate tokens; the language-ID model is an automated heuristic; the first 1,200 characters may not represent mixed-language documents; and its raw score is not a calibrated probability. A detector mismatch is a review signal, not automatic proof that the entire document is non-English. Conversely, a detector result of English does not prove text quality, usefulness, rights clearance, or absence of mixed-language sections.

The output manifest records `metadata_language_mismatch_count=20`, `too_short_count=4`, and explicitly marks detector scores as uncalibrated. The language-ID run and its uploaded artifact completed successfully.

## Source-level findings from the completed per-collection artifact

The follow-up artifact ([run 52093795726](https://github.com/hkm665/ADGI-1.0/actions/runs/52093795726)) contains the new per-collection breakdown. Examples with non-English predictions:

| Collection | Selected rows | Detected English | Detected non-English | Too short |
|---|---:|---:|---:|---:|
| TEDEUTenders | 3 | 1 | 2 | 0 |
| Eurlex | 5 | 2 | 3 | 0 |
| French-PD-diverse | 5 | 3 | 2 | 0 |
| German-PD | 5 | 3 | 2 | 0 |
| German-Science-Pile | 5 | 3 | 2 | 0 |
| French-Science-Pile | 6 | 4 | 2 | 0 |
| dotgov | 6 | 5 | 1 | 0 |
| Creative Commons Common Crawl (CCC) | 6 | 5 | 1 | 0 |

These are source-stratified review counts, not reliable estimates of each source's true English share: most collections have only 5 or 6 reviewed rows, and the source quota intentionally oversamples smaller collections. The results are useful for prioritizing deeper checks, not for deciding that an entire collection should be kept or discarded. `UN-Digital-Library` had two non-English detector labels on OCR/noisy fragments; manual review is needed because those may be detector errors.

## Consequences for ADGI corpus preparation

1. Treat source `collection` and metadata `language` as separate dimensions. Do not assume collection name proves text language, or that `language=en` proves the body is English.
2. Add independent text-level language identification and a minimum-confidence gate before source budgeting. Route uncertain, mixed, and non-English records to a reject/review bucket rather than silently training them as English.
3. Add quality classes for prose, academic metadata/abstracts, patent claims, legal boilerplate, OCR/table fragments, code-heavy Q&A, and speech transcripts. These should not share one undifferentiated sampling pool.
4. Retain a dedicated technical Q&A stratum only after rights review and quality filtering; it may support technical instruction but cannot stand in for broad conversational data.
5. Keep source-specific rights review independent from language and quality checks. A useful English text is not necessarily approved for training.

## Decision and next gate

Common Corpus remains `NOT_APPROVED` and `NOT_TRAINED`. The next required audit is to validate language identification against a manually labelled set (including mixed-language and OCR cases), add per-collection language-ID summaries and uncertainty handling, then run text-quality and rights reviews. Only after these independent gates should source-family token budgets be proposed. No formal pretraining is authorized by this report.

## Implementation and test status

The audit script now supports `--per-collection` deterministic reservoir quotas in addition to the global per-language sample. The workflow uses `--per-collection 5`. The stratified sampling workflow completed successfully. The follow-up regression test initially exposed an assertion that conflated the global sample with the additional per-collection quota; it was corrected, and the regression workflow passed. The language-ID implementation and workflow also completed successfully; the dialogue-metric regression workflow passed on the corresponding code revision.

## Review-only text-quality triage

The latest bounded audit artifact ([run 52094003879](https://github.com/hkm665/ADGI-1.0/actions/runs/52094003879)) includes conservative preview-level quality signals. In the 302 selected rows:

| Signal | Rows flagged |
|---|---:|
| Replacement characters (`U+FFFD`) | 4 |
| Too short (<80 characters) | 4 |
| Low alphabetic density | 0 |
| High numeric density | 0 |
| Excess control characters | 0 |

The four replacement-character flags appeared in French-Science-Pile (three rows) and German-Science-Pile (one row). The too-short rows included a short court disposition, an error-page fragment, a Hansard amendment fragment, and a short Korean-archive fragment.

These are deliberately simple heuristics over the first 1,200 characters only. Zero flags for numeric density or alphabetic density do not mean the corpus has no tables, code, boilerplate, OCR problems, or low-value text. The flags are review aids only and do not automatically reject or approve documents. A source-level human quality rubric and broader duplicate/boilerplate/OCR checks remain necessary.

## Per-collection reporting follow-up

The audit script has now been extended to report the detected-language breakdown separately for each collection, including selected row count, detected-English count, detected-non-English count, too-short count, and language labels. A regression test checks that these source-level counts agree with the row annotations. This avoids hiding source-specific failures behind the aggregate 278/302 figure.

Implementation commits: `b36b73bc4e5d5bfd76417b2530a12cd8fd45bcfa` (source-level summary) and `4d6f36143ad79457af2c42a17a0512c1406c17e7` (regression test). Cloud validation runs [52093795726](https://github.com/hkm665/ADGI-1.0/actions/runs/52093795726) and [52093795724](https://github.com/hkm665/ADGI-1.0/actions/runs/52093795724) both completed successfully. The resulting artifact was downloaded and checked; its per-collection totals reconcile exactly to 302 rows, 278 detected English, 20 detected non-English, and 4 too-short.

## Quality-triage implementation validation

The quality-signal implementation is in commit `bb7236448f20feafed1a4a068986a2053fd45edc`; the regression test is in `fb71c5d210074a0960a25f706f2aeebfc7f8a6f4`. The bounded audit run [52094003879](https://github.com/hkm665/ADGI-1.0/actions/runs/52094003879) completed successfully and its artifact was inspected. The metric/test workflow [52094039583](https://github.com/hkm665/ADGI-1.0/actions/runs/52094039583) passed on the test commit. An intermediate test run failed because the fixture encoded the literal characters `\\ufffd` rather than the Unicode replacement character; the fixture was corrected to use the actual character and the subsequent regression run passed.
