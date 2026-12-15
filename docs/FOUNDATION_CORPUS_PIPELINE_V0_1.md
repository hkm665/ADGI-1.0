# Foundation Corpus Pipeline v0.1

## Implemented surface\n\n- Editorial quality audit: `scripts/audit_foundation_curriculum_quality.py` (detects duplicated explanations, repeated pitfall templates, missing expected answers and narrow task/domain diversity).

- Task candidate generator: `adgi.foundation_task_generation`\n- Module: `adgi.foundation_corpus`
- Runtime capabilities: `foundation_tasks_generate`, `foundation_corpus_validate`, `foundation_corpus_manifest`
- Unit tests: `tests/test_foundation_corpus.py`
- Runtime integration test: `tests/test_capability_registry.py::test_foundation_corpus_validation_is_registered_and_runtime_callable`

## CLI

Generate task candidates from the existing 54-unit expanded curriculum:

```bash
python -m adgi.foundation_task_generation knowledge/foundation/technical_foundations_expanded_v2.json \
  --source-url https://github.com/hkm665/ADGI-1.0/blob/<commit>/knowledge/foundation/technical_foundations_expanded_v2.json \
  --source-version technical-foundations-expanded-v2.0.0 \
  --output build/foundation-candidates.jsonl \
  --report build/foundation-task-generation-report.json
```

The current seed marks every lesson as `train`; when all lessons have that single split, the generator assigns deterministic train/validation/sealed-test partitions by lesson-family SHA-256 **before** expanding practice tasks. All descendants of one lesson stay in one partition. If the source already declares multiple partitions, those assignments are respected. This does not make the small seed a sufficient final holdout; it only prevents its current 54 lesson families from all leaking into training.

Then validate and quarantine candidates:

```bash
python -m adgi.foundation_corpus build/foundation-candidates.jsonl \
  --output-dir build/foundation-corpus
```

Input to the second command is JSONL, one record per line:

```bash
python -m adgi.foundation_corpus candidates.jsonl --output-dir build/foundation-corpus
```

Outputs:
- `training_eligible.jsonl`: records that pass every current gate;
- `quarantined.jsonl`: records with explicit rejection/quarantine reasons;
- `manifest.json`: deterministic content and ID hashes, counts and `training_status=NOT_TRAINED`;
- `quality_report.json`: counts and gate status without embedding the record payloads.

## Required record contract

Every record must have:
- `id, domain, topic, task_type, difficulty`;
- `scenario, prompt, reference_answer`;
- `verification.status=passed` with method/evidence;
- `provenance.source_id, source_url, source_version, content_hash`;
- `license.status=approved_reuse, license.reuse_allowed=true, license.spdx, license.evidence_url`;
- `review.status=approved`;
- `split=train|validation|sealed_test`;
- `split_family` shared by all descendants of the same source/concept/template family.

Unknown license status, `reuse_allowed` absent/false, missing license evidence, pending review, missing verification, incomplete provenance, invalid schema, duplicate IDs, exact/near duplicates and split-family leakage are quarantined. A report with zero eligible records is `no_eligible_records`, never `passed`; a manifest with no validation or sealed-test partition is not training-ready. The tool does not grant rights or independently validate a reviewer claim; those remain upstream governance obligations.

## Runtime

A declarative workflow can call `foundation_corpus_validate` with `input.records`. The output separates `training_eligible` and `quarantined` records. `foundation_corpus_manifest` returns the content manifest for the eligible subset.

The Runtime handler is pure with respect to the filesystem: `foundation_tasks_generate` extracts candidate tasks from supplied lesson objects; `foundation_corpus_validate` audits supplied records; `foundation_corpus_manifest` returns the eligible-record manifest. Use the CLI for file-based preparation. Do not pass untrusted executable code to this pipeline. Candidate generation deliberately leaves expert review pending and verification not run; generated candidates must pass separate review and domain-specific validators.

## Deduplication scope and scaling boundary

Exact duplicate detection uses SHA-256 over the scenario, prompt and reference answer. Near-duplicate screening uses SimHash locality-sensitive buckets followed by a trigram Jaccard check; bucket overflow is quarantined rather than silently accepted. This is a conservative candidate detector, not semantic proof of uniqueness.

The current implementation is a first auditable pipeline, not yet a production 3-million-row streaming service. It loads a JSONL file into memory and retains in-memory candidate indexes. Before million-scale ingestion, replace this with bounded shard processing and a persistent SQLite/LSH index, add resumable ingestion, resource limits, source adapters, license policy tests and cross-shard deduplication. Never claim that this implementation is already ready to process three million records in one pass.

## Explicit non-goals

This version does not:
- crawl or bulk-copy the official source registry;
- determine whether a license is legally compatible by itself;
- generate synthetic tasks automatically;
- execute arbitrary code or SQL;
- train neural/model parameters;
- save or reload a model checkpoint;
- establish that a domain has been learned or mastered.

The next stage is to add source-specific acquisition adapters and independent executable validators, then connect a suitable general technical-task learner. The existing bounded Chinese grounding learner is not that learner.
