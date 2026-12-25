# ADGI Multi-Technology Capability Corpus (MTC) — 3 Million Record Coverage Plan

> **Scope clarification (2026-12-25):** 3 million records is a long-term task/capability-evaluation coverage target, not a minimum or immediate corpus-size requirement for Native Transformer pretraining. Base language pretraining uses a separately licensed and quality-audited corpus.

**Target:** 3,000,000 records  
**Current verified capability-evaluation records:** 0  
**Internal general neural parameter rule synthesis:** NOT_TRAINED  
**Model rule artifact:** null  
**Current authored scenario inventory:** 74 records (Batch 01)  
**Status:** target and pipeline contract; not a claim that the target corpus exists.

## Decision: scale to millions, but do not put millions of unreviewed files in Git

The repository should contain schemas, source catalogs, quality gates, small reviewable batches, pipeline code, corpus manifests and capability-evaluation definitions. This is a task/evaluation corpus and source material for bounded symbolic rule synthesis, not a neural prerule synthesis dataset. Large data shards belong in versioned object storage or a dataset registry. Every shard must be immutable and checksum-addressed. A Git commit containing millions of generated rows is difficult to review, clone, diff, license-audit and reproduce.

## Target composition (3,000,000 records)

| Source family | Target | Share | Purpose |
|---|---:|---:|---|
| License-cleared code and tests | 900,000 | 30% | Real idioms, APIs, edge cases, test behavior |
| Official docs, standards and API references | 450,000 | 15% | Normative/versioned knowledge; prefer original paraphrase and section anchors |
| Original expert scenarios | 300,000 | 10% | Root causes, engineering trade-offs, production operations |
| Verified synthetic multi-task records | 1,050,000 | 35% | Broad coverage of explanation, code reading, generation, debugging, repair, testing and transfer |
| Executable conformance/property tests | 300,000 | 10% | Ground truth from interpreters, compilers, databases and independent validators |
| **Total** | **3,000,000** | **100%** | |

These are target quotas, not collected counts. Source data must never be treated as reusable merely because it is publicly downloadable.

## Technical coverage

The corpus must cover language semantics and tooling (Python, JS/TS, C/C++, Java, Go, Rust), SQL and data systems, algorithms, operating systems, filesystems, networking, protocols, security, privacy, Git, Shell, CI/CD, build systems, testing, debugging, observability, distributed systems, APIs, compatibility, data formats, office/document processing, ML/AI, RAG and neural model evaluation.

Each major domain must contain beginner, intermediate, advanced and expert cases. Include normal cases, boundary cases, malformed inputs, concurrency races, failure recovery, migration and cross-domain tasks.

## Task diversity

For each concept family, create multiple genuinely different tasks:
- explain a concept and state its assumptions;
- distinguish close concepts and counterexamples;
- read code and predict behavior;
- write a minimal correct implementation;
- diagnose a real failure from symptoms/logs;
- repair code and explain the root cause;
- design tests that would catch the defect;
- reason about complexity, resource usage and failure modes;
- assess security and trust boundaries;
- migrate across versions or technologies;
- combine multiple domains in one scenario.

Do not create fake diversity by renaming variables, swapping table names, changing numbers, or paraphrasing the same prompt. Group all descendants of one source/scenario/template into one split family.

## Mandatory provenance and license discipline

Every raw or derived record must preserve:
- original URL and repository identifier;
- exact commit, release, document edition or standard revision;
- file/page/section/line anchor where applicable;
- original license identifier and license text reference;
- copyright/attribution obligations;
- transformation type and generator version;
- source and derived content hashes.

A license-incompatible or unclear item is quarantined. Do not copy commercial standards or documentation merely because they are viewable online. For mixed-license code archives, inspect the license at file level. ShareAlike, NonCommercial, attribution and database rights need explicit compatibility review.

## Data quality pipeline

1. **Acquire:** fetch only from allowlisted sources under recorded license conditions.
2. **Normalize:** preserve code exactly where required; normalize metadata separately; never destroy meaningful whitespace or Unicode.
3. **Parse:** identify language, version, API, symbols, dependencies and task type.
4. **Deduplicate:** exact hashes plus near-duplicate clustering; retain lineage and quarantine ambiguous clusters.
5. **Generate:** derive multiple task forms from an approved concept graph, with generation recipe/version recorded.
6. **Validate:** compile, lint, execute in a sandbox, run unit/property/metamorphic tests, compare SQL against independent expected results, and check security boundaries.
7. **Review:** human review for normative, security-critical, high-impact and disputed answers; stratified audits for lower-risk records.
8. **Split:** partition by source, concept, repository, template lineage and scenario family before generation; holdout is write-protected.
9. **Train:** only feed rule synthesis-eligible records to a suitable learner; record data manifest hash, tokenizer/neural model version, hyperparameters and rule artifact.
10. **Evaluate:** reload the rule artifact in a clean process and evaluate unseen tasks; report per-domain and per-task results, calibration and regressions.
11. **Improve:** use rule synthesis-only errors for remediation; never use holdout examples for prompt tuning or rule synthesis.
12. **Release:** promote only when all gates pass; retain rollback rule artifact and full lineage.

## Do not confuse these states

- **Collected:** source data acquired under documented rights.
- **Curated:** normalized, deduplicated and reviewed.
- **Executable-verified:** reference behavior checked by independent tools.
- **Training-eligible:** passes schema, provenance, quality and split gates.
- **Trained:** actually consumed by a specified rule synthesis process.
- **Learned:** measurable improvement on unseen tasks after rule artifact reload.
- **Mastered:** robust multi-domain performance across novel compositions, edge cases and adversarial safety tests.

A parser accepting code, a retriever finding a document, or a rules engine validating JSON is not evidence that neural model parameters learned the domain.

## Release milestones

| Milestone | Target | Exit evidence |
|---|---:|---|
| M0 | 10,000 | Curated scenario/task records, dedup and source audits |
| M1 | 100,000 | Multi-domain balanced corpus, executable checks and holdout firewall |
| M2 | 1,000,000 | Versioned shards, license audit, quality sampling, domain scorecards |
| M3 | 3,000,000 | Stable data pipeline, clean rule artifact reload, unseen-task gains and regression report |

Do not jump directly from a small seed corpus to a million-row synthetic dump. The pipeline and quality gates must work at 10k and 100k before scaling.

## First execution priorities for the implementation agent

1. Implement JSONL schema validation, content hashing, exact/near dedup and lineage tracking.
2. Build license-aware source ingestion adapters; start with permissively licensed, file-level verifiable sources.
3. Build executable validators for Python, SQL/SQLite, JSON, YAML, XML and shell-safe static analysis.
4. Produce the first 10k records and publish a quality report before scaling.
5. Keep raw source corpus, generated task corpus, rule synthesis splits and evaluation sets physically/logically separate.
6. Add a rule synthesis adapter only after identifying a neural model that can genuinely learn the target tasks. A character-span tagger is not a programming knowledge neural model.
7. Report verified counts, rejected counts, review coverage, executable pass rate, near-duplicate rate, license-cleared share and per-domain holdout performance.
