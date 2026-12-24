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
and source path. The manifest schema is now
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
`license_ref`. The option is explicit to preserve backward-compatible smoke
fixtures; production corpus training should use it.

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
