# ADGI Tokenizer Corpus Coverage Audit — Repository Inventory and Execution Plan

Date: 2026-12-31  
Status: repository inventory and measured OASST1 corpus audit complete; corrected sampler and cloud regression workflow passed.

## 1. Purpose and boundary

This work investigates whether the text corpus and tokenizer evidence are broad enough to support an objective natural-language learning experiment. It does not train model parameters, approve production data, or claim that a vocabulary size is optimal.

The audit runs against a pinned OASST1 research-pilot extraction in GitHub Actions. It uploads only manifests and aggregate reports, not raw dialogue text.

## 2. Repository inventory findings

### 2.1 Available natural-language corpus

The current reproducible native-pretraining corpus path is the pinned OpenAssistant OASST1 tree archive, prepared by `scripts/prepare_oasst1_causal_corpus.py`.

The preparation contract:
- selects complete conversation-tree units and emits one retained root-to-leaf dialogue path per tree;
- keeps supported prompter/assistant messages in English and Chinese;
- filters deleted, synthetic, negative-review and positive-PII-labelled messages;
- pins the source revision and archive SHA-256;
- records selected tree/message counts and document SHA-256;
- explicitly sets `training_eligibility=INTERNAL_RESEARCH_PILOT_ONLY` and `production_training_eligibility=NOT_APPROVED`.

This is a bounded bilingual dialogue pilot, not a representative general-purpose language corpus. Its language mix does not establish coverage of other scripts, languages, genres, registers, technical text, long-form prose, code, tables, or structured documents.

### 2.2 The 3-million-record MTC plan is not a pretraining corpus

`knowledge/foundation/ADGI_MTC_3M_DATASET_MANIFEST.json` and `docs/ADGI_MULTI_TECHNICAL_CORPUS_3M_PLAN.md` explicitly define a future technical task/capability-evaluation target. The manifest says the 3-million count is a target, not an existing dataset; its current verified capability-evaluation record count is zero and parameter training is NOT_TRAINED. The plan explicitly separates this task/evaluation corpus from the independently licensed base-language-pretraining corpus.

Therefore MTC must not be counted as available general pretraining text.

### 2.3 Foundation corpus pipeline is a candidate validator, not a corpus acquisition system

The foundation pipeline can generate task candidates from the existing curriculum and quarantine records that lack rights, provenance, expert review, independent verification, or split-family integrity. Its own documentation states that it does not crawl sources, grant rights, train model parameters, or establish domain mastery. It also documents that the first implementation is not a production-scale multi-million-row streaming service.

It is useful governance infrastructure, but it does not currently supply a broad approved text-pretraining corpus.

## 3. Tokenizer implementation findings

The inspected native tokenizer is deterministic UTF-8 byte-level BPE:
- four special IDs and 256 byte IDs form a 260-ID base;
- learned units are produced by merging adjacent token pairs;
- pair selection is frequency-driven with deterministic tie-breaking;
- unseen text remains representable through byte fallback;
- exact decode round-trip is supported for valid text.

The current algorithm does not directly optimize information density, phrase composition, multilingual balance, or transfer of learned subunits to novel combinations. The first audit exposed a serious sampling distortion in the old sample builder: equal byte quotas across the three coarse buckets (`zh`, `en`, `other`) changed the source distribution. On the measured 3,000-tree pilot, the training partition was approximately 70.1% English, 8.0% Chinese and 21.9% other by this coarse byte proxy, while the 200KB sample was 40.5% English, 41.2% Chinese and 18.3% other. This happened because the sampler imposed near-equal bucket quotas; it was not a property of the raw corpus.

A branch-local correction now allocates sample bytes proportionally across all source text records and selects deterministic UTF-8-safe spans. It no longer uses fixed language buckets to determine tokenizer exposure. This is a first-order correction, not proof of representativeness: the updated exact-HEAD cloud audit must verify the realized distribution and script/length coverage.

## 4. Branch-local safeguards already added

On this research branch:
- `--tokenizer-vocab-size` no longer silently defaults to 512 for new training runs;
- `--tokenizer-sample-bytes` no longer silently defaults to 200,000;
- new runs fail early unless both values are explicit;
- checkpoint resumes reuse the tokenizer embedded in the checkpoint;
- a regression test checks the missing-configuration failure;
- the native pretraining documentation now requires explicit values selected after corpus review.

This is branch-local work. It has not changed `main`, altered existing checkpoints, or modified the separate bilingual exposure PR.

The BPE implementation was also optimized on this branch:
- training maintains adjacent-pair counts and occurrence lists, updating only local edges after each merge rather than recounting the full corpus;
- encoding uses a rank-priority heap rather than replaying every merge over the entire token sequence;
- randomized reference-equivalence tests compare merge tables and encoded outputs against the prior implementation, including overlapping pairs and mixed Unicode;
- the audit workflow now runs the tokenizer API, sampling, corpus-audit and CLI regression suites.


## 5. Audit implementation and scope

Added `scripts/audit_native_tokenizer_corpus.py`, its unit test, and the dedicated workflow `.github/workflows/native-tokenizer-corpus-audit.yml`.

The workflow:
1. downloads the pinned OASST1 archive and checks its SHA-256;
2. prepares the same deterministic, tree-isolated 3,000-tree research-pilot corpus;
3. verifies that production eligibility remains NOT_APPROVED;
4. runs the corpus audit only—no model training;
5. uses a zero sample-byte budget to audit the entire training partition (the CLI now also supports positive byte-proportional samples); and
6. uploads source manifest and aggregate JSON/Markdown reports, not the raw corpus.

The report measures:
- document count and source extension;
- train/validation split counts;
- UTF-8 bytes and Unicode codepoints;
- Unicode script and general-category distributions;
- unique and hapax codepoints;
- document byte-length percentiles;
- coarse character-bucket byte shares in the full training partition versus the tokenizer sample;
- sample byte coverage and deviation from source distribution;
- a small deterministic 512-vocabulary legacy BPE diagnostic on hash-selected train/validation documents, explicitly labelled as a historical diagnostic rather than a capability baseline.

The legacy token metric is computed on at most 32 deterministic hash-selected documents per split because the current encoder applies every merge pass to each document. This avoids making the audit an unbounded full-corpus tokenization job. These sample metrics are diagnostics, not exact full-corpus token totals.

## 6. What this audit cannot yet answer

This first audit does not prove the ideal vocabulary capacity. It does not compare 8K/16K/32K/64K or larger vocabularies, and it does not compare alternative tokenizer algorithms. It also cannot establish multilingual or genre representativeness from OASST1 alone.

The prior BPE implementation repeatedly rescanned full token sequences for each merge. This branch replaces that path with incremental pair-count/occurrence updates and rank-heap encoding. The next capacity sweep must measure actual runtime and memory at progressively larger vocabulary budgets; do not assume the optimization is sufficient until those cloud measurements complete.

## 7. Next evidence gates

1. **Completed:** final cloud run `52934324583` passed compile, tokenizer audit contracts, tokenizer quality/sampling tests, tokenizer API tests, pretraining CLI tests, pinned OASST1 source verification, corpus preparation and audit-only reporting.
2. **Measured:** the 200KB sample tracks major script/character proportions closely, but several very rare scripts present in the full corpus were absent from the sample. See `docs/research/oasst1_tokenizer_coverage_results_20261231.md`.
3. Decide what additional rights-cleared corpora are needed before claiming general language coverage.
4. **Completed implementation and equivalence tests:** incremental BPE training/encoding has been added; the full tokenizer and pretraining regression suites passed in cloud run `52936388249`.
5. **Not accepted; rerun required:** the first capacity sweep loaded the generated corpus-coverage Markdown report as an extra training document (3,001 instead of 3,000). The workflow now uses separate corpus/report directories and will assert the corpus directory contains only the source JSONL and manifest before running.
6. Rerun one complete 1K–128K capacity sweep with the corrected data isolation and exact 3,000-document corpus; assert that the raw corpus directory contains only `documents.jsonl` and `source-manifest.json`, then add richer script/genre breakdowns before selecting any tokenizer for model training.
6. Only after tokenizer-only evidence is sound, select a few candidates for equal-compute model training and independent generation review.

No production pretraining is authorized by this audit. OASST1 remains internal-research-pilot-only.
