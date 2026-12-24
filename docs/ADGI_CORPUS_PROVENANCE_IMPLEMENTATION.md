# Native pretraining corpus provenance — implemented contract

## JSONL record fields

The native text loader accepts the following optional fields in addition to
`id`, `text`, and `context`:

| Field | Type | Meaning |
|---|---|---|
| `acquisition_ref` | non-empty string | Source URI, dataset record, acquisition ticket, or internal source identifier |
| `license_status` | enum | `unknown`, `public_domain`, `cc0`, `cc_by`, `cc_by_sa`, `cc_by_nc`, `cc_by_nc_sa`, `cc_by_nd`, `cc_by_nc_nd`, `licensed`, `permission_granted`, `internal_owned`, `other` |
| `license_ref` | non-empty string | Exact license text/URL, permission record, contract ID, or policy record |
| `collected_at` | ISO-8601 string | Acquisition timestamp |
| `language` | non-empty string | Language label, e.g. `zh`, `en`, `multilingual` |
| `domain` | non-empty string | Domain/task label, e.g. `software`, `law`, `general` |
| `quality_score` | number in [0,1] | Upstream quality assessment; not an automatic training weight |
| `split_family_id` | non-empty string | Shared origin/derivation family that must stay in one split |
| `source_id` | non-empty string | Stable source-catalog identity |
| `source_version` | non-empty string | Exact release/tag/commit used for acquisition |
| `source_document_path` | safe relative path | Original path within the pinned source snapshot |
| `source_content_sha256` | 64-character SHA-256 | Hash of the original acquired document bytes |
| `source_archive_sha256` | 64-character SHA-256 | Hash of the complete original source archive |
| `source_corpus_id` | non-empty string | Stable corpus snapshot identity |

The loader rejects malformed timestamps, unsupported license classes, invalid
quality scores, and empty metadata strings. Missing license metadata remains
explicitly marked as `unknown`; it is never silently upgraded to an approved
license.

## Split and fingerprint behavior

The document split now uses connected groups formed from both normalized exact
content and declared `split_family_id`. If either relation links two records,
they remain in the same partition. This prevents a source family from leaking
across train and validation even when the records have different text.

The corpus fingerprint includes the provenance fields, not just document text
and source path. When source identity metadata is present, the loader requires
the complete source ID/version/path, raw document and archive hashes, and an
acquisition reference; unsafe paths or malformed hashes fail closed. These
source identity fields are also included in the MRKE source-corpus fingerprint.
The manifest schema is now
`adgi-text-corpus-manifest-v2` and includes per-document content SHA-256,
acquisition/license evidence, collection time, language/domain, quality score,
split family, and a list of documents missing license evidence.

## Fail-closed training mode

Use:

```bash
python -m adgi.native_pretrain \
  --data /path/to/corpus.jsonl \
  --output /path/to/model.pt \
  --profile adgi_48l \
  --require-provenance
```

With `--require-provenance`, training stops before model construction if any
document lacks an explicit supported `license_status` or a non-empty
`license_ref`. This is a metadata-presence check, not a rights adjudication.

Production training must additionally use both `--require-rights-approval` and
`--approved-corpus-manifest`. The approval manifest must:
- Bind to the exact loaded corpus fingerprint.
- State the approving authority, approval reference/time, jurisdictions and
  `permitted_uses` including `model_training`.
- Include exactly one `document_approvals` row for every loaded document, with
  no missing, duplicate or unknown document IDs.
- Explicitly approve model-training rights for each document and include a
  named reviewer, timezone-aware review timestamp and evidence reference.
- Match each document's exact `license_status`, `license_ref`, SHA-256 of
  its normalized text, and (when source identity is present) source ID, version,
  original document path, raw document hash and original archive hash.

A corpus-level approval cannot replace the per-document decisions. Changing a
document, its source, or its license metadata invalidates the corpus fingerprint;
changing its normalized text also invalidates the per-document content hash.
The full approval manifest is hashed into the checkpoint metadata, while the
document text remains outside that approval metadata.

Example invocation:

```bash
python -m adgi.native_pretrain \
  --data /path/to/approved-corpus.jsonl \
  --output /path/to/model.pt \
  --profile adgi_48l \
  --require-provenance \
  --require-rights-approval \
  --approved-corpus-manifest /path/to/rights-approval.json
```

## Current limitations

- The metadata is an auditable declaration supplied by the corpus owner; ADGI
  does not independently adjudicate the legal validity of a license URL or
  permission record.
- Plain `.txt`/`.md` sources do not carry per-document license metadata yet;
  use JSONL records for strict provenance-gated training.
- Train/validation splitting now groups conservative near-duplicates using
  character-shingle Jaccard similarity (default threshold 0.92; documents shorter
  than 80 normalized characters are excluded from this heuristic). Shingles present
  in more than one third of distinct documents are excluded from similarity scoring
  so repeated templates/boilerplate do not collapse unrelated records; a posting
  occurring in more than 256 documents still fails closed to bound candidate growth.
  Split large corpora into provenance/domain shards before partitioning. This is a
  lexical leakage guard, not a semantic duplicate detector; embedding/AST clustering
  and human adjudication remain separate work.
- Quality scores are recorded and fingerprinted but do not yet drive sampling.
- The current packer still chunks each document independently; boundary-safe
  multi-document packing is a separate implementation task.

These limitations are deliberate and visible; the new manifest does not claim
that full corpus governance or near-duplicate leakage detection is complete.
