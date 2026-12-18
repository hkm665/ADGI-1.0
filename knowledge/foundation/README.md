# ADGI Foundation Knowledge & Capability Evaluation

Start here:
- [Technical foundation curriculum](technical_foundations_seed_v1.json)
- [Expanded technical knowledge units](technical_foundations_expanded_v2.json)
- [Full technical coverage matrix](../../../docs/TECHNICAL_FOUNDATION_COVERAGE_MATRIX.md)
- [Authoritative source registry and licensing policy](technical_foundation_sources_v1.json)
- [MTC-3M target manifest](ADGI_MTC_3M_DATASET_MANIFEST.json)
- [Official technical source registry (41 entries)](ADGI_MTC_OFFICIAL_SOURCE_REGISTRY_20261214.json)
- [24-track technical capability coverage syllabus](../../../docs/ADGI_TECHNICAL_FOUNDATION_TRAINING_SYLLABUS.md)
- [A+P1 capability implementation brief](../../../docs/FOUNDATION_TECHNICAL_LEARNING_EXECUTION.md)
- [Mandatory coverage and evidence addendum](../../../docs/FOUNDATION_TECHNICAL_LEARNING_EXECUTION_ADDENDUM.md)
- [Corpus validator](../../../scripts/validate_technical_foundation_curriculum.py)\n- [Curriculum quality/repetition audit](../../../scripts/audit_foundation_curriculum_quality.py)
- [Auditable corpus preparation pipeline](../../adgi/foundation_corpus.py)\n- [Lesson-to-task candidate generator](../../adgi/foundation_task_generation.py)\n- [Pipeline implementation notes](../../../docs/FOUNDATION_CORPUS_PIPELINE_V0_1.md)

## Current implementation boundary

The foundation task generator converts authored lesson exercises into explicit candidate records without promoting review or verification status. The Runtime exposes `foundation_tasks_generate`. The corpus pipeline now performs schema checks, explicit license-evidence gating, expert-review and independent-verification gating, exact/near-duplicate quarantine, split-family leakage checks, content hashing, and reproducible manifests. It is available as:
- CLI: `python -m adgi.foundation_corpus input.jsonl --output-dir build/foundation-corpus`
- Runtime capability: `foundation_corpus_validate`
- Runtime capability: `foundation_corpus_manifest`

A record is eligible only when its license status is explicitly `approved_reuse`, an SPDX identifier and license evidence URL exist, review is approved, verification is passed, provenance is complete, and split-family rules pass. Unclear rights and incomplete evidence are quarantined. This gate does not itself grant rights or certify answer truth.

The current pipeline prepares auditable data candidates. It does **not** train general neural model parameters. The existing narrow character BIO span tagger must not be presented as a general technical foundation model. The curriculum and source catalogs are not a trained model or proof of mastery.

Next integration gates remain: large-scale source ingestion, authoritative/executable answer validation per domain, a suitable general technical-task learner, checkpoint persistence/reload, and sealed holdout evaluation. Do not mark a domain trained or mastered until those gates produce evidence.
