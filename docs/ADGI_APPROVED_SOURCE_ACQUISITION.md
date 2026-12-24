# ADGI approved technical source acquisition — first pinned batch

## Purpose and boundary

The acquisition workflow stages source material from the two entries that are explicitly marked `approved_reuse` and `reuse_allowed=true` in `knowledge/foundation/technical_foundation_source_catalog_v2.json`.

This is **raw-source acquisition**, not a training corpus. Acquisition does not itself establish legal eligibility for every embedded third-party item, normalize source documents into ADGI records, approve answers, assign data splits, or train model parameters. The generated manifest deliberately reports:

- `status=acquired_pending_normalization_review`
- `training_eligibility=NOT_APPROVED`
- `training_status=NOT_TRAINED`
- `model_checkpoint=null`

Do not pass this artifact directly to `native_pretrain.py`.

## Pinned sources and observed acquisition

GitHub Actions run: `51477787301`  
Branch commit: `bc0388e2be4b76f598c0630dff2644cd107d9de1`  
Artifact: `17724495208` — `adgi-approved-technical-source-snapshot-632ece48030c7c0d6008c669dd72bac5fe53bd2e`  
Artifact size: 49,073,245 bytes  
Artifact digest: `sha256:835831fd07dc6e7bfc6d948db27b098a7bef39221458aef16724dfe2d101a31f`  
Retention expiry: 2027-03-24

| Source | Pinned identity | License scope recorded | Extracted files | Extracted bytes | Archive SHA-256 |
|---|---|---|---:|---:|---|
| SQLite documentation | 3.50.4; mirror tag commit `8ed5e7365e6f12f427910188bbf6b254daad2ef6` | SQLite Public Domain; source catalog evidence at [sqlite.org/copyright.html](https://www.sqlite.org/copyright.html) | 813 | 23,326,207 | `f8a03cf461500310c7a785c9d6f86121ac9465601982cdcac6de0c5987dbfc2f` |
| PostgreSQL documentation sources | `REL_18_1`; commit `4b324845ba5d24682b9b3708a769f00d160afbd7` | PostgreSQL License; source catalog evidence at [postgresql.org/about/licence](https://www.postgresql.org/about/licence/) | 407 | 12,244,332 | `1be31c580805f39427b10ecfa79380af6da9ed003e4987f7a2b1e6168556ffc4` |

Total: **1,220 files / 35,570,539 extracted bytes**. The uploaded artifact also contains both original source archives and per-source/per-file manifests.

SQLite's official release documentation archive is version-pinned to 3.50.4. The SQLite Git mirror tag is retained as a version identity reference; it is not misrepresented as the Fossil repository hash. PostgreSQL is downloaded from a commit-addressed source archive, not the moving `current` documentation URL.

## Implementation and safety controls

- Normalizer v1.0.1 parses only HTML/SGML/XML markup; block elements become real newline boundaries. Plain-text and SQL files are preserved as text with line-ending normalization, so comparison operators and markup-looking SQL literals are not stripped.

- Only the two exact catalog IDs above are accepted.
- Catalog status, explicit reuse permission, source URL domain and exact license evidence URL are checked before download.
- SQLite selects HTML, TXT and SQL documentation files; PostgreSQL selects SGML/XML/TXT/SQL under `doc/src/sgml` plus the root `COPYRIGHT` notice.
- Every original archive and every extracted file has a SHA-256 recorded.
- Archive member paths are checked against traversal; symlinks and non-regular tar entries are not extracted.
- Archive, per-file and total extracted-size limits are enforced.
- Unit tests cover extraction, path traversal, corrupt archives, license mismatch, duplicate catalog identity and non-training status.

## Next gates before any training use

1. Inspect source-level and file-level rights, including third-party content embedded in documentation.
2. Normalize documents into source-linked records without fabricating examples or answers.
3. Preserve original document hashes and lineage through every transformation.
4. Deduplicate across both sources and against existing ADGI data; split by source/document/concept family before generating derivatives.
5. Generate candidate tasks only as pending; require domain-expert review and independent executable or authoritative verification.
6. Run the existing fail-closed `adgi.foundation_corpus` gate. Only its separately emitted TRAIN partition may be considered for training after all rights, review, verification and split gates pass.

No production training is authorized or evidenced by this acquisition artifact.
