# ADGI Broad-Domain Training Corpus Governance

**Status:** data engineering contract  
**Scope:** native Transformer pretraining, semantic-frame supervision, dialogue evaluation and future capability learning.  
**Current status:** specification only. No corpus volume, licensing review, training run or semantic performance is claimed by this document.

## 1. Why raw corpus size is not the objective

A corpus containing hundreds of millions of duplicated or weakly labeled rows can be less useful than a smaller, diverse, well-governed corpus. ADGI should track:

- unique concepts and entities;
- linguistic and structural diversity;
- domain and task coverage;
- difficulty and compositional depth;
- source independence and provenance;
- language balance;
- annotation agreement and correction rate;
- deduplication and contamination;
- held-out transfer performance.

Raw tokens and document count remain useful throughput metrics, but are not quality metrics.

## 2. Distinct data tracks

Do not mix incompatible objectives into one undifferentiated text file.

| Track | Objective | Target representation | Evaluation |
|---|---|---|---|
| general text pretraining | broad language modeling | clean documents / next-token sequences | held-out perplexity plus downstream tasks |
| semantic-frame SFT | user-turn interpretation | input/context → versioned semantic frame | field-level exact/F1 and critical semantic errors |
| dialogue-state supervision | multi-turn continuity and corrections | conversation prefix → state-update proposal | target/scope accuracy and stale-state errors |
| reasoning traces | evidence-bound proposal generation | premises + constraints → typed proposal | premise validity, verifier outcomes, unsupported inference |
| tool-boundary examples | safe advisory/confirmation distinction | request/context → non-executable proposal or clarification | zero dispatch-authority leakage |
| benchmark-only data | unbiased evaluation | frozen conversation episodes | human-reviewed blind evaluation |

Benchmark-only data must never be copied into training or prompt examples.

## 3. Domain coverage

Maintain an open taxonomy rather than hardcoding one business domain. Initial coverage families:

- everyday life and practical communication;
- language, writing, literature and culture;
- mathematics, statistics and formal logic;
- physics, chemistry, biology and earth science;
- computing, software engineering and databases;
- engineering, manufacturing and operations;
- education and learning;
- business, finance and economics;
- public services, law and governance;
- health information and safety;
- agriculture, food systems and environment;
- transport, logistics and scheduling;
- arts, media, history and social sciences.

Each document/example may have multiple domain tags. Unknown or emerging domains must be representable without schema migration.

## 4. Record-level provenance schema

Each source document should have a manifest record similar to:

```json
{
  "schema_version": "adgi-corpus-document-v1",
  "document_id": "doc_000001",
  "source": {
    "source_id": "source_catalog_0001",
    "uri": "https://example.org/resource",
    "publisher": "Example Publisher",
    "author": "Known author or null",
    "published_at": "2025-01-01",
    "retrieved_at": "2026-12-15T00:00:00Z",
    "license_id": "license_identifier",
    "license_evidence_uri": "https://example.org/license",
    "permitted_uses": ["pretraining"],
    "attribution_required": true
  },
  "content": {
    "format": "text/plain",
    "language": "zh",
    "sha256": "64-lowercase-hex-digest",
    "byte_length": 12345,
    "normalization_version": "unicode-nfc-v1"
  },
  "classification": {
    "domains": ["computing"],
    "topics": ["database"],
    "quality_tier": "reviewed",
    "sensitivity": "public"
  },
  "deduplication": {
    "exact_fingerprint": "sha256",
    "near_duplicate_cluster": "cluster_001"
  },
  "split": {
    "role": "train",
    "group_id": "source_family_001",
    "manifest_version": "2026-12-v1"
  },
  "review": {
    "status": "approved",
    "reviewer_ids": ["reviewer_a"],
    "reviewed_at": "2026-12-15T00:00:00Z",
    "notes": []
  }
}
```

The example values are placeholders. A record is not eligible for ingestion merely because it matches the JSON shape. The license, source identity, content digest and permitted purpose must be checked.

## 5. Semantic supervision record

A supervised example should include:

- stable example ID;
- conversation/case grouping ID;
- language and domain/task tags;
- exact input text and relevant prior turns;
- expected semantic frame under a pinned schema/prompt version;
- source spans for each supported field when applicable;
- ambiguity and abstention labels;
- provenance and annotator/reviewer metadata;
- synthetic/human/retrieved origin;
- deduplication cluster;
- split role and leakage group;
- schema validation and adjudication status.

Do not label world truth from an utterance alone. If the task is to interpret “用户说 X”, the target is that the user asserted X, not that X is true.

## 6. Synthetic data policy

Synthetic data is valuable for:
- controlled minimal pairs;
- rare negation/condition/modality combinations;
- adversarial distractors;
- systematic coverage of semantic schema fields;
- augmentation of low-resource languages after review.

Synthetic data is risky when:
- the same model writes and grades its own examples;
- templates leak from train into blind test;
- generated explanations introduce unsupported facts;
- paraphrases are counted as independent concepts;
- large synthetic volume hides weak human agreement.

Controls:
1. tag every synthetic record and record generator model/version/prompt/seed;
2. separate generator and reviewer roles;
3. sample for human review with risk-weighted oversampling;
4. deduplicate by exact and near-duplicate clusters before split;
5. group all variants of a base example into the same split;
6. keep blind evaluation cases inaccessible to generators and prompt authors;
7. report synthetic-only and human-authored results separately.

## 7. Deduplication and split protocol

1. Normalize Unicode under a pinned version; preserve the original bytes and text.
2. Compute exact content hashes.
3. Detect near duplicates and translated/paraphrased variants using a versioned similarity method.
4. Build leakage groups by source document, source family, template family, conversation scenario and derived-question lineage.
5. Assign groups—not individual rows—to train, validation, public test and blind test.
6. Freeze and hash the split manifest before training.
7. Reject training runs whose manifest includes blind-test group IDs.
8. Record contamination checks against evaluation prompts and expected outputs.

Random row-level splitting is not acceptable for multi-turn or templated semantic tasks because near-identical turns can cross the split boundary.

## 8. Quality and annotation review

For human semantic labels:
- use explicit annotation guidelines and schema examples;
- double-annotate critical fields;
- adjudicate disagreement rather than averaging incompatible meanings;
- record agreement by field and phenomenon;
- allow “unknown”, “ambiguous” and “not enough context” labels;
- keep source spans and rationale;
- audit a sample after every guideline revision.

For retrieved public documents:
- review license and permitted purpose;
- check publisher/source reliability appropriate to the domain;
- retain publication/retrieval timestamps;
- identify stale or superseded content;
- exclude secrets, private data and content lacking a valid ingestion basis.

Sensitive/high-stakes domain text requires additional governance and must not be used to imply the model can provide professional decisions.

## 9. Training and evaluation linkage

Each model run must bind to immutable digests of:

- corpus manifest;
- train/validation split manifests;
- tokenizer training sample manifest;
- tokenizer metadata and vocabulary;
- semantic prompt contract;
- model configuration;
- optimizer/training configuration;
- code commit;
- hardware/software environment.

A checkpoint must not be resumed against a different corpus, split, tokenizer or model configuration unless an explicit migration path is implemented and tested.

For next-token pretraining, report loss/perplexity by domain and split. For semantic SFT, report per-field and per-phenomenon metrics. Do not treat lower pretraining loss as evidence of better dialogue understanding.

## 10. Data quality gates

Before a corpus batch is eligible:

- every document has a stable ID and content digest;
- source and license evidence are present;
- permitted use includes the intended training/evaluation use;
- no unresolved sensitive/private data classification;
- exact and near-duplicate checks completed;
- split assignment is group-safe and frozen;
- semantic labels pass schema validation;
- human review is complete for required risk tiers;
- blind test records are isolated from all training/selection inputs.

A failed gate rejects or quarantines the record; do not silently drop provenance fields to make ingestion pass.

## 11. Scale-up strategy

Scale in evidence-driven stages:

1. small manually curated seed set to validate schemas and pipeline;
2. broader licensed text corpus to validate tokenizer and pretraining throughput;
3. diverse semantic/dialogue supervision with reviewed labels;
4. adversarial and compositional examples for known failure modes;
5. blind cross-domain evaluation;
6. expand only where held-out results identify coverage gaps.

Choose the next data batch based on error analysis, not a predetermined “hundreds of millions” target. Increase scale only when data quality, compute budget, licensing and measurable downstream benefit are established.

## 12. Immediate implementation tasks

1. Extend the existing JSONL document loader with an optional strict manifest sidecar; keep legacy plain text support explicit and separately labeled.
2. Bind tokenizer-training samples to the training split manifest, not an implicit traversal order alone.
3. Add a dataset validator for source/license fields, content digest, duplicate groups, split leakage and prompt/schema version.
4. Add a semantic SFT JSONL reader that uses the exact `native_semantic_prompt.py` builder contract.
5. Add a benchmark-only ingestion path that cannot be passed to training CLI.
6. Emit a reproducibility manifest with every checkpoint and benchmark run.
7. Add negative tests proving blind-test records and unlicensed records are rejected.

No corpus has been ingested, licensed, trained or evaluated by this specification itself.
