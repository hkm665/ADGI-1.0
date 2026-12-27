# Communication Corpus Audit Decision — 2026-12-27

## Decision

No audited corpus is approved for ADGI formal pretraining or dialogue SFT at this time. The CI audit jobs passed, but their reports explicitly set `training_eligibility=NOT_APPROVED` and `training_status=NOT_TRAINED`. Passing an audit script means the bounded structural audit ran successfully; it is not legal approval, complete privacy clearance, or evidence of model training suitability.

## Pinned audit results

### OpenAssistant OASST1

- Source: `OpenAssistant/oasst1`
- Revision: `a2c461b87baf5f2c581c20ca75d13d4e7b21c5cb`
- File: `2023-04-12_oasst_ready.trees.jsonl.gz`
- SHA-256: `2a9a8fd343e9b28e04a895a669d3253f82d93e9c174d440199ae19d5fafbdff7`
- Dataset-card license declaration: Apache-2.0 (not a substitute for review of upstream contributor terms and intended-use obligations).
- 10,364 trees; 88,838 messages; 55,668 assistant messages; 33,170 prompter messages.
- 263 messages carry positive PII labels; 1,334 review-rejected messages; 1,553 deleted messages.
- Eligible assistant targets counted by language: English 24,076; Chinese 1,832. Eligible tree counts: English 3,660; Chinese 373.
- This is useful as a small dialogue pilot/evaluation source after review, but its audited bilingual target volume is not a sufficient general bilingual pretraining corpus. Existing internal pilot use remains `INTERNAL_RESEARCH_PILOT_ONLY`.

### CEDD / Claire Dialogue English CC-BY-SA

- Source: `OpenLLM-France/Claire-Dialogue-English-CC-BY-SA`
- Revision: `3704bf27bb314a8f89f3c476246f0bc8a0e79922`
- License metadata: CC-BY-SA-4.0.
- Audited aggregate: 466,391 conversations; 6,399,027 turns; 110,983,279 whitespace words.
- Pattern counters: 10,555 email-shaped, 93 US-SSN-shaped, and 3,365 US-phone-shaped matches; these are not confirmed PII and may include false positives.
- The collection aggregates multiple source corpora. Each source's original license, attribution, share-alike implications, privacy, and downstream model/weight/output questions require separate review. Not approved.

### Topical-Chat

- Source: `alexa/Topical-Chat`
- Revision: `7c939229cbcf6f55f6977b341a5a2f2fe982d53f`
- License file: Community Data License Agreement — Sharing 1.0.
- Aggregate: 10,784 conversations; 235,281 utterances; 4,607,800 whitespace words across audited splits.
- Training split alone: 8,628 conversations; 188,378 utterances; 3,687,360 whitespace words.
- One US-phone-shaped pattern match was found across the audited splits; not a confirmed PII instance.
- English dialogue-only data at this scale cannot serve as the sole bilingual general-language pretraining source. License and downstream model questions require review. Not approved.

## Audit limitations

- These are metadata/structure and regex-pattern audits, not semantic quality reviews or legal determinations.
- Regex matches may be false positives. Names, addresses, contextual identifiers, indirect identification, and all sensitive content are not comprehensively detected.
- The reports do not establish cross-corpus near-duplicate rates, tokenizer-specific token counts, or full train/validation/test leakage safety across different corpora.
- OASST1's dataset-card license declaration does not resolve contributor-level rights. CEDD's aggregate license metadata does not replace per-source license review. Topical-Chat's CDLA Sharing terms require separate review of the intended use and downstream model artifacts.

## Required next gates

1. Obtain explicit rights/use review for each source and each component dataset; document attribution and model/weight/output obligations.
2. Perform privacy review and removal/redaction on flagged or otherwise sensitive content; rerun the audit on the exact final prepared files.
3. Deduplicate within and across sources, then establish conversation-tree-level split isolation.
4. Measure the prepared corpus with the actual ADGI tokenizer and report effective assistant-target tokens separately from context/input tokens.
5. Confirm sufficient Chinese and English coverage and semantic quality for the intended training stage.
6. Only then record an explicit approval decision and permit a formal training run.

Until all gates are satisfied, do not use these audited sources for formal pretraining. Existing bounded pilot experiments do not constitute approval.
