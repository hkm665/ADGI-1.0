# Common Corpus English sample — content suitability triage

**Date:** 2026-12-27  
**Dataset revision:** `41a168bb09f9f77ab1161c1ad2dd6c82b0172d0b`  
**Workflow run:** [52080062992](https://github.com/hkm665/ADGI-1.0/actions/runs/52080062992)  
**Sample artifact:** `adgi-common-corpus-english-review-sample`  
**Sample SHA-256:** `e54602fd4959319e8e2766d48f31c195c87326fa288dea28beb5d70ba7a60a6c`

## Scope

This triage inspected the 20 English text previews and their metadata from the bounded cloud sample. The run streamed at most 50,000 records from 8 deterministically selected Parquet files and found 13,217 English-labelled candidates in that bounded scan. This is not a random sample of the complete dataset, and none of the following proportions should be extrapolated to the full Common Corpus.

## Observed source mix

| Collection | Selected records |
|---|---:|
| USPTO | 4 |
| UK Hansard — Written Answers | 3 |
| English-PD | 2 |
| US-PD-Newspapers | 2 |
| French-Science-Pile | 1 |
| StackExchange | 1 |
| OpenAlex | 1 |
| LoC-PD-Books | 1 |
| Creative Commons Common Crawl | 1 |
| LibriLight | 1 |
| Wikipedia | 1 |
| Dockets | 1 |
| Caselaw Access Project | 1 |
| **Total** | **20** |

The sample contains very different text genres: patent claims and abstracts, parliamentary questions, encyclopedic text, academic writing, books, newspaper OCR, a technical Q&A, fiction, and legal docket/case material. Sampled record lengths range from 30 to 12,089 published tokens. The token-count sum is 100,345 across the 20 selected records.



## Token-weighted view of the 20 selected records

| Collection | Sample tokens | Share of sampled tokens |
|---|---:|---:|
| USPTO | 29,458 | 29.4% |
| English-PD | 21,275 | 21.2% |
| OpenAlex | 11,778 | 11.7% |
| French-Science-Pile | 10,892 | 10.9% |
| LoC-PD-Books | 10,235 | 10.2% |
| US-PD-Newspapers | 9,426 | 9.4% |
| Creative Commons Common Crawl | 5,390 | 5.4% |
| Dockets | 1,094 | 1.1% |
| StackExchange | 310 | 0.3% |
| Wikipedia | 200 | 0.2% |
| UK Hansard — Written Answers | 154 | 0.2% |
| LibriLight | 88 | 0.1% |
| Caselaw Access Project | 45 | less than 0.1% |

This makes the key issue concrete: three parliamentary-answer records contribute only 154 tokens, while four patent records contribute 29,458 tokens. Training mixtures must therefore be measured and controlled by tokens as well as document counts. These percentages describe only the 20 selected records and must not be interpreted as the dataset's true collection distribution.

## Suitability assessment

1. **General-language pretraining:** potentially useful only after source-family filtering and weighting. The observed mixture is broad but highly heterogeneous; patent/legal records and historical OCR can dominate token volume despite low document counts. A document-count-balanced sample is not a token-balanced corpus.
2. **Conversational ability:** this sample does not establish adequate conversational coverage. Only a small fraction of the inspected records resemble question/answer material, and the sample is not a dialogue dataset. Do not use it as the sole dialogue fine-tuning source.
3. **Text quality:** historical book/newspaper OCR, boilerplate, legal docket entries, patent language, and short administrative questions need separate quality policies. Do not treat every English-labelled row as clean general prose.
4. **Privacy:** the docket sample contains named parties and case-related filing details. This is a concrete reason to add source-specific personal-data screening and exclusion rules before any larger acquisition; this small review did not run a comprehensive PII detector.
5. **Rights:** all 20 selected rows have a non-empty license label, but labels include Public Domain, CC-By-SA, Open Parliament Licence v3.0, CC-By, and “Various open science.” A populated label is not legal clearance. Each retained source family needs exact license text, provenance, attribution/share-alike analysis, and permitted-use review.

## Decision

**Keep Common Corpus as a research candidate; do not approve it as the first ADGI training corpus yet.**

The sample is enough to identify source-mix, text-quality, and privacy risks, but not enough to reject or accept the full dataset. Before acquisition or training, expand the audit with a per-collection stratified sample and token-weighted distribution; separately quarantine source families with unclear rights, privacy concerns, or unsuitable quality. For dialogue fine-tuning, require a distinct, explicitly approved dialogue dataset and evaluation split.

The generated sample remains review-only: `training_eligibility=NOT_APPROVED`, `training_status=NOT_TRAINED`. No model training was started.
