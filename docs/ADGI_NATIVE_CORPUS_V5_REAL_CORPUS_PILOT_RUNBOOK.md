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


## 10. Synthetic CI engineering evidence (2026-12-20)

The following exact-head Actions runs exercised the synthetic scale benchmark on commit `06da6ec4b7bbb81dd9e0d883d3468fc709f9b9ff` (PR #273 head). Both the push and pull-request `native-code-model` jobs and their `windows-generation-lock` jobs completed successfully.

| Scenario | Push prep / replay (s) | PR prep / replay (s) | Largest component | Independent replay |
|---|---:|---:|---:|---|
| 10k documents | 5.13 / 5.09 | 7.60 / 7.50 | 2 | passed |
| 50k documents | 26.28 / 25.37 | 38.21 / 37.82 | 2 | passed |
| 100k documents | 52.66 / 51.17 | 78.19 / 76.74 | 2 | passed |
| 100k, 5% in one giant component | 52.57 / 51.27 | 77.97 / 75.94 | 5,000 (5%) | passed |
| 1k documents, all in one component | 0.28 s / not run | 0.42 s / not run | 1,000 (100%) | correctly failed closed |

For the 100k normal and 5%-giant scenarios, process RSS high-water was approximately 32.6–32.9 MiB on the push run and 32.7–32.8 MiB on the PR run. Sampled SQLite file peaks were approximately 73.8–73.9 MiB. The 1k all-giant scenario correctly returned `FAILED_CLOSED_EMPTY_PARTITION`; replay was intentionally not attempted because preparation did not produce a valid partition set.

Push artifact: `adgi-v5-corpus-scale-benchmark`, artifact ID `17369861934`, ZIP SHA-256 `2674463d57d83fcb7ea2c73e3f2620d23849dffd0cdcae65d7a86133f35627fe`. PR artifact ID: `17370055873`.

The different wall times between push and PR runs are measurements from separate hosted runners; they are not evidence of a code regression. Both runs independently validated the same commit and all synthetic scenarios. These results validate engineering behavior only. They do not establish performance, leakage absence, or suitability for any real corpus. The v4 default remains unchanged, and the real-corpus pilot gates in Sections 1–9 remain mandatory.


## 11. Experimental residual-aware component allocation (not yet a v5 strategy)

An isolated experimental planner is available in `adgi/native_corpus_residual_split.py` as `assign_components_residual_aware`. It does not change `prepare_shards`, the v5 hash assignment, or the v4 default.

Current algorithm, `smallest-seed-largest-first-multidimensional-residual-v3`:
1. Treat each connected component as indivisible.
2. Sort components by descending document count, then UTF-8 component ID for deterministic tie-breaking.
3. Seed each partition with one of the three smallest components; evaluate all six deterministic seed-to-partition permutations and choose the one minimizing the same normalized squared-residual objective.
4. When complete byte counts are supplied, evaluate destinations using a weighted sum of normalized squared document and byte residuals: `(1-w) * document_loss + w * byte_loss`. With no byte metadata, only document loss is used.
5. Select the destination with the smallest projected loss. Deterministic ties use the weighted normalized remaining target deficit (the same document/byte weights as the objective), then stable split name; when byte balancing is disabled, the tie-break is document-only.
6. Report document and byte targets, actuals, signed residuals, and maximum normalized residuals separately when available.

Important scope:
- The default weight remains document-only for backward compatibility. Byte balancing is opt-in and requires a positive byte count for every component; partial byte metadata fails closed.
- It is a deterministic greedy heuristic, not a globally optimal bin-packing solution and not a statistical guarantee. The objective weight does not guarantee per-partition maximum residual limits.
- Seeding ensures all three partitions are populated when at least three components exist; the best of six seed permutations is selected under the active objective.
- It never splits a connected component. Residuals are reported rather than hidden or "corrected" by breaking leakage groups.
- Existing v5 SHA-256 component assignment remains unchanged and is the baseline. The planner is not wired into shard preparation until a controlled comparison demonstrates a repeatable improvement and the independent source-to-shard verifier can independently reproduce the chosen algorithm.

Required next experiment before integration:
- The synthetic hash-baseline comparison and five-weight document/byte sweep are now implemented in Section 13; their CI execution and report artifacts are the next evidence gate.
- Before real-corpus adoption, report document-count and measured byte-count deviations separately using trusted per-component byte totals rather than treating document count as a proxy.
- Include per-language/domain/source-family stratification only when those labels are present and validated; never infer or fabricate missing strata.
- Test deterministic replay, component indivisibility, all-partition population, giant-component fail-closed behavior, and worst-case residual bounds.
- Keep v4 default and current v5 assignment unchanged until these gates pass.


## 12. Hash-baseline versus residual-aware synthetic comparison

A reproducible comparison runner is available at `experiments/adgi_model_output/benchmark_native_corpus_residual_split.py`. It evaluates identical indivisible component sets under:
- the existing v5 component-digest SHA-256 modulo-10,000 assignment; and
- the experimental largest-first normalized-residual allocator.

The synthetic fixtures cover:
- balanced components (1,000 components of 10 documents);
- a long-tail distribution (a small number of large components plus singleton components);
- a 100,000-document distribution with one 5,000-document component (5%) and 47,500 two-document components.

The comparison records document-count residuals and byte residuals separately. Each component receives a deterministic but heterogeneous byte estimate so the report can expose when document-count balance does not imply byte balance. Byte values in this experiment are synthetic estimates, not measured production corpus sizes.

The residual allocator now seeds the three partitions using the three smallest components, choosing the best of all six deterministic seed-to-partition permutations under the same normalized squared-residual objective, before processing remaining components largest-first. This avoids assigning the second- and third-largest components to validation/test merely to populate those partitions; with exactly three components, it assigns the largest component to the partition with the largest target capacity. The seeding policy is deterministic and does not split components.

Adoption remains blocked until the same component sets demonstrate a repeatable improvement over the hash baseline, including both count and byte metrics, without unacceptable worst-partition regressions. The first experiment is still count-optimized only; byte residuals are measured, not optimized. No production shard-preparation or independent replay behavior is changed.


## 13. Multidimensional residual objective: document and byte trade-off

The experimental allocator now accepts a complete per-component `byte_count` and a `byte_balance_weight` in [0, 1]. Its normalized squared-residual objective is:

`(1 - w) * sum(document_relative_residual^2) + w * sum(byte_relative_residual^2)`

where `w=0` is document-only and `w=1` is byte-only. Intermediate weights expose the trade-off rather than silently treating document count as a proxy for bytes. Every component must provide a positive byte count when byte balancing is enabled; partial byte provenance fails closed. The default weight remains zero for backward-compatible document-only experiments.

The CI comparison runner sweeps weights 0, 0.25, 0.5, 0.75, and 1.0 across balanced, long-tail, and 5%-giant synthetic component distributions. It reports maximum normalized document and byte residuals separately. This does not establish that one weight is universally best: the greedy objective is not globally optimal, and weighted aggregate loss can conceal a bad individual partition. Any future candidate must also pass explicit per-partition maximum-residual limits and use measured byte counts from a private, provenance-audited corpus.

The implementation materializes all components and assignments in memory (O(K) memory), so it remains a prototype and is not suitable for large production corpora without a disk-backed planner. v5's SHA-256 assignment remains unchanged, v4 remains the default, and adoption remains NOT_ADOPTED.


## 14. Objective-consistent tie-breaking and retained CI report

The greedy allocator's tie-break now follows the active objective. After equal projected loss, it prefers the partition with the largest weighted normalized remaining deficit: document deficit when w=0, byte deficit when w=1, and the same weighted combination for intermediate values. This avoids letting document counts override a byte-only objective in exact-loss ties. Determinism is preserved by the final stable split-name ordering.

The allocator tests cover both objective endpoints, deterministic byte-only assignment, conservation of document and byte totals, and rejection of boolean, non-finite, out-of-range, and non-numeric weights. The CI workflow now uploads the synthetic comparison JSON as a separate adgi-residual-split-comparison artifact even when a later step fails. This artifact contains synthetic estimates only; it is not a private-corpus result or an adoption decision. v4 remains default, v5 hash assignment remains unchanged, and the residual planner remains NOT_ADOPTED.


## 15. Optional disk-backed multidimensional residual allocator (experimental)

The shard preparer now exposes an opt-in group_aware_residual strategy. It reuses the exact v5 connected-component graph (exact normalized-content duplicates plus namespaced source-document, family, and URL identities); it never splits a connected component. The existing group_aware SHA-256 assignment remains unchanged and is still the default group-aware strategy.

The residual planner stores per-document raw JSONL byte lengths and aggregated component document/byte totals in SQLite. Component statistics and assignments remain disk-backed; only the three seed components and fixed-size split counters are held in Python. It seeds the three smallest weighted components, then places remaining components largest-first by weighted normalized share, minimizing the weighted sum of squared relative document-count and raw-byte residuals. The byte weight is configurable with --byte-balance-weight (default 0.5). The source-to-shard verifier independently rebuilds the identity graph, recomputes component byte/document totals, reruns the allocation, checks the complete residual report, and then byte-replays every shard record.

Example (private corpus only):

    python experiments/adgi_model_output/prepare_native_corpus_shards.py --corpus /path/to/private-corpus.jsonl --output-dir /path/to/shards-residual --split-strategy group_aware_residual --byte-balance-weight 0.5
    python experiments/adgi_model_output/verify_native_corpus_shards.py --corpus /path/to/private-corpus.jsonl --shard-dir /path/to/shards-residual

This is a deterministic greedy heuristic, not a global optimum or statistical guarantee. It balances document count and raw JSONL bytes, not language/domain/source-family strata. A giant connected component remains indivisible and can dominate residuals; empty partitions fail closed. It remains experimental and is not the default, not wired into model training automatically, and not a reason to upload private source data to GitHub or CI. Promotion requires real private-corpus pilot evidence, independent replay, and comparison against the unchanged v5 hash baseline.


## 16. Integrated SQLite residual-strategy scale validation (experimental)

A dedicated runner, `experiments/adgi_model_output/benchmark_native_corpus_residual_sharding.py`, now exercises the actual `prepare_shards(..., split_strategy="group_aware_residual")` path rather than benchmarking the in-memory prototype or inferring behavior from the v5 hash benchmark. Each synthetic record has a measured raw JSONL byte length, and identity-family components remain indivisible.

For each run, the report records:
- preparation and independent replay wall time;
- process RSS high-water and sampled SQLite temporary-file peak;
- document and byte targets, actual totals, signed residuals, and maximum normalized residual fractions;
- component count, largest component, per-partition counts, and exact shard byte sizes;
- source SHA-256, independent replay result, and whether the residual allocator report was independently reproduced.

The runner fails if document totals, byte totals, or measured shard sizes do not reconcile exactly. The independent verifier reconstructs connected components from the source and recomputes the residual allocation; it does not trust the preparer's component report.

CI now runs this integrated strategy at 10k, 50k, and 100k documents, plus a 100k-document 5%-giant-component skew case and a one-component fail-closed case. These are synthetic engineering stress tests only. They do not establish private-corpus performance or an optimal byte weight. The strategy remains opt-in, v5 hash assignment is unchanged, and v4 remains the default. Real private-corpus pilot gates in Sections 1–9 remain mandatory.


## 17. Residual allocator refinement and measurement correction

The first integrated 10k/50k/100k reports exposed two issues that are now treated as blocking rather than hidden by a passing replay: the greedy weighted allocator could leave substantial avoidable byte imbalance, and the SQLite peak sampler searched only the output directory's top level while the database lives under `residual-shards/`. Consequently the earlier `peak_sqlite_file_bytes_sampled=0` values are invalid measurements and must not be used.

The allocator now adds a deterministic, disk-backed single-component local-refinement phase after its largest-first greedy seed. In stable component-ID order, it tests moving each intact component to either other split and applies only strictly objective-reducing moves. It repeats until a no-move pass, with a bounded 16-pass fail-closed limit. This remains a heuristic, not a global optimum. The new algorithm identity is `smallest-seed-largest-first-multidimensional-residual-v4-local-refinement`; the independent verifier implements the refinement separately and checks the exact report and assignments. Existing v3 manifests remain verifiable.

The benchmark sampler now searches recursively for the SQLite database below the shard root. Its focused test verifies nested database detection, and the integrated benchmark test requires a nonzero sampled database peak plus low document/byte residuals on the balanced synthetic fixture. Previous v3 scale reports are retained as historical evidence only; their zero SQLite peak field is explicitly invalid, and their large byte residuals demonstrate why the v3 greedy result is not suitable for promotion. CI must rerun the v4 strategy at 10k/50k/100k and the 5%-giant case before any further conclusion.
