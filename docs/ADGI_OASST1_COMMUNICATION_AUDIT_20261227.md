# OASST1 communication corpus audit — 2026-12-27

## Execution evidence

- Repository: `hkm665/ADGI-1.0`
- Branch: `adgi/12-layer-attention-diagnostics-20261226`
- Audit workflow: `ADGI OASST1 communication corpus audit`
- Successful run: `52097427987`
- Audited commit: `89d4c9d41b7644ea85ef9a2f4dca0b4a1c7d648f`
- Artifact: `17971157254` (`adgi-oasst1-communication-audit`)
- Pinned source: `OpenAssistant/oasst1`
- Revision: `a2c461b87baf5f2c581c20ca75d13d4e7b21c5cb`
- Archive: `2023-04-12_oasst_ready.trees.jsonl.gz`
- Source archive SHA-256: `2a9a8fd343e9b28e04a895a669d3253f82d93e9c174d440199ae19d5fafbdff7`
- Dataset card license declaration: Apache-2.0 (declaration only; not legal approval).

## Main findings

| Metric | Observed |
|---|---:|
| Conversation trees | 10,364 |
| Messages | 88,838 |
| English messages | 41,305 |
| English trees with at least one eligible assistant target | 3,660 |
| Eligible English assistant targets | 24,076 |
| English message text characters | 22,112,512 |
| English message whitespace-word estimate | 3,605,050 |
| Eligible English assistant-target characters | 19,450,355 |
| Eligible English assistant-target whitespace-word estimate | 3,147,972 |
| All-language whitespace-word estimate | 6,940,726 |

The English assistant-target count averages about 6.58 eligible assistant targets per eligible English tree. These are target nodes in branching message trees, not 24,076 independent conversations. Branches share prefixes, so the number must not be interpreted as an equal number of unique dialogues.

The source is genuinely multilingual: English 41,305 messages, Spanish 23,975, Russian 7,611, Chinese 3,448, German 3,195, and other languages. The first ADGI milestone remains English-only; do not silently mix other languages into the first training split.

## Quality and privacy signals

- Deleted messages: 1,553.
- Rejected review messages: 1,334.
- Messages with a positive PII label: 263.
- Duplicate message IDs within a tree: 0.
- Missing message IDs: 0.
- Invalid tree records: 0.
- Regex pattern matches across all messages: 111 email-shaped, 40 US-phone-shaped, 0 US-SSN-shaped.
- English-only pattern matches: 46 email-shaped and 31 US-phone-shaped.

The quality/PII counters can overlap; they are not mutually exclusive exclusion buckets. Regex matches are pattern counts, not confirmed personal data; public contact information and other false positives are possible. The audit exported no conversation text or matched strings. It did not redact source data, manually inspect flagged examples, inspect names/addresses/contextual identifiers, or certify full-document privacy.

## Suitability decision

**OASST1 is a strong first dialogue-SFT candidate, but it is not a sufficient standalone from-scratch pretraining corpus.**

The eligible English assistant-target text is about 3.15 million whitespace-separated words. That is useful for a first supervised dialogue stage and for pipeline validation, but it is far too small to treat as the complete language foundation for a 12-layer model trained from random initialization. Whitespace words are only a rough count; exact ADGI tokenizer tokens must be measured after a tokenizer is fit exclusively on the training split.

Keep the two stages separate:

1. Obtain a substantially larger, rights-cleared continuous English text corpus for from-scratch language-model pretraining.
2. Use OASST1 as a dialogue SFT candidate after conversation-tree splitting, manual review, PII handling, and rights approval.

OASST1 has 3,660 eligible English trees, so tree-level split isolation must be preserved. Do not split assistant target nodes independently; that would leak shared parent/user context between train and validation.

## Remaining blockers

1. Review the upstream Apache-2.0 declaration, contributor terms, and dataset-specific intended-use conditions; record a human approval for the exact source revision.
2. Inspect a bounded, redacted sample of the English flagged rows to distinguish real personal contact details from public or false-positive patterns.
3. Verify that all source filtering semantics in the audit match the actual SFT preparation path, including list-form PII labels and synthetic-message handling.
4. Produce a tree-grouped English train/validation/test manifest and run duplicate/near-duplicate leakage checks across source lineage.
5. Measure exact ADGI tokenizer token counts and context-length distributions on the frozen English training split only.
6. Find and audit a larger continuous English pretraining corpus separately; do not use OASST1's dialogue volume as a substitute.

## Gate status

- `training_eligibility: NOT_APPROVED`
- `training_status: NOT_TRAINED`
- No formal pretraining was launched.
- No production corpus was frozen.
