# ADGI Native Corpus v5 Real-Corpus Pilot Runbook

Status: operational procedure; no real user corpus is included in this repository.
Target: Draft PR #273 branch `chatgpt/natural-language-fixed-code-main-20261220`.
Purpose: evaluate the opt-in v5 group-aware splitter on a private, immutable corpus snapshot before considering any default change.

## 1. Safety and data handling

- Keep the original corpus, prepared shard generations, `source_provenance.jsonl`, and all identity-bearing sidecars in an access-controlled local or approved private environment. Do not commit or upload them to this repository, GitHub Issues, or public CI artifacts.
- Treat `source_document_id`, `document_family_id`, and especially `canonical_url` as potentially sensitive. Pseudonymize identifiers consistently before the pilot where that preserves the relationships being audited. Do not publish raw identity values in reports.
- Record the source snapshot SHA-256, byte length, acquisition date, and transformation steps in a private run record. Do not mutate the source file during either preparation or replay.
- This is a data-partitioning pilot, not model training. Do not start expensive training or alter the v4 default based only on a successful split.

## 2. Input contract

The source is UTF-8 JSONL: one JSON object per line. Each row must contain:
- `document_id`: unique, non-empty string;
- `text`: string containing the natural-language document text.

Optional provenance fields:
- `source_document_id`;
- `document_family_id`;
- `canonical_url`.

Optional provenance values must be strings or JSON null and are limited to 4096 characters. Duplicate `document_id` values are rejected. The parser accepts other JSON fields but validates and skips them.

The v5 group graph joins documents transitively when they share any of the three namespaced provenance identities, or when their NFC- and whitespace-normalized text bytes are exactly equal. Hash and byte length are only candidate indexes: exact normalized bytes are compared before a content edge is added. This is exact-content grouping, not semantic or embedding-based near-duplicate detection.

## 3. Freeze and validate the source snapshot

Use a private working directory and an immutable copy of the complete candidate corpus. Do not create a random row sample before grouping: doing so can remove family members and understate connected components.

Example environment variables (replace paths locally; never commit the corpus):
```bash
export CORPUS=/secure/private/adgi-pilot/corpus.jsonl
export OUT=/secure/private/adgi-pilot/v5-output
sha256sum "$CORPUS"
wc -c "$CORPUS"
```

Record the exact hash and byte length in the private run record. Confirm the file is UTF-8 JSONL and that each row meets the input contract. If the corpus is a transformed export, preserve the mapping from original records to stable pseudonymous IDs outside the repository.

## 4. Prepare v5 shards

Run the opt-in group-aware strategy explicitly:
```bash
python experiments/adgi_model_output/prepare_native_corpus_shards.py \
  --corpus "$CORPUS" \
  --output-dir "$OUT" \
  --train-fraction 0.8 \
  --validation-fraction 0.1 \
  --split-strategy group_aware
```

Save the JSON summary privately. Record the generated `generation_id`; the immutable generation lives under `$OUT/generations/<generation_id>/`. The output directory also maintains the `CURRENT` pointer and compatibility mirrors.

Preparation must fail closed if any partition is empty. Do not manually move documents between partitions or split a connected component to force target ratios. If it fails, inspect component-size distribution and corpus scale; change fractions only as a separately documented design decision and rerun from the unchanged source snapshot.

## 5. Independently replay the complete source-to-shard mapping

Run the independent verifier against the same immutable source and output:
```bash
python experiments/adgi_model_output/verify_native_corpus_shards.py \
  --corpus "$CORPUS" \
  --shard-dir "$OUT"
```

Acceptance gate:
- verifier returns `valid: true`;
- source SHA-256 and byte length match the frozen source snapshot;
- all source records are represented exactly once;
- raw source record bytes are reproduced in the correct shard;
- all shard SHA-256 values and document counts match the manifest;
- for v5, independently reconstructed connected components and component-level split assignments match the generation;
- source-derived provenance sidecar verification is true when the generation contains provenance metadata.

Any mismatch is a hard failure. Do not hand-edit a shard or manifest to make verification pass.

## 6. Audit provenance identity leakage

The provenance audit is a separate check:
```bash
python experiments/adgi_model_output/audit_native_corpus_source_provenance.py \
  --shard-dir "$OUT" \
  --output /secure/private/adgi-pilot/provenance-audit.json
```

The current audit requires exactly one provenance row per shard document and at least one non-empty identity among the three supported fields for every document. If identity coverage is incomplete, the audit fails closed; report coverage as incomplete and do not claim that cross-split source leakage has been ruled out. Do not fabricate identity values merely to satisfy the audit.

Acceptance gate when coverage is complete:
- audit completes against the manifest-bound generation sidecar;
- zero shared provenance identity groups cross train/validation/test;
- no unknown, duplicate, or missing sidecar document IDs.

The v5 grouping algorithm itself uses whichever supported identities are present, but a successful source-to-shard replay is not equivalent to a complete provenance leakage audit.

## 7. Required pilot report

Produce a sanitized report containing:
- repository commit SHA and tool versions;
- source snapshot SHA-256 and byte length (hash may be retained privately if policy requires);
- document count and text-byte distribution;
- provenance coverage per identity field, including rows with at least one identity;
- generation ID and manifest schema;
- connected-component count, largest component size/fraction, and component-size quantiles;
- train/validation/test document counts and fractions;
- shard byte sizes and SHA-256 values;
- preparation and independent replay wall time;
- process RSS high-water and SQLite temporary-file peak, with measurement method;
- independent replay result and provenance audit result;
- any failed-closed condition, excluded records, normalization assumptions, and known blind spots.

Do not include raw document text, URLs, source IDs, or the private provenance sidecar in the sanitized report.

## 8. Decision rules

A pilot is technically valid only if preparation succeeds, independent replay passes, all partitions are non-empty, and the provenance audit passes with complete identity coverage. A successful pilot does not by itself prove semantic duplicate separation, model-quality improvement, training speedup, or production resource suitability.

Review component skew before accepting partition ratios: connected groups are indivisible, so document-level fractions can deviate from requested fractions. If one component dominates, stop and investigate rather than breaking it apart.

Keep v4 as the default. Consider a separate, explicitly reviewed migration proposal only after:
1. at least one representative real-corpus pilot passes all gates;
2. provenance coverage and known leakage blind spots are documented;
3. component-size and partition-skew results are acceptable to the data owner;
4. runtime and storage are characterized on the intended production environment;
5. the downstream training/evaluation pipeline has been verified against the v5 manifest.

## 9. Known limitations

- Supported identity fields are fixed to the three listed namespaced fields; missing upstream provenance cannot be inferred.
- Canonical URLs are compared after trimming outer whitespace only; there is no URL canonicalization, redirect resolution, or host alias mapping.
- Text grouping is exact after NFC plus whitespace normalization; paraphrases and semantic near-duplicates are not grouped.
- Synthetic 100k CI runs are engineering stress tests, not evidence about the user's real corpus or production capacity.
- The algorithm is deterministic for a fixed source snapshot, split fractions, and implementation version; changing any of those requires a new generation and new replay evidence.
