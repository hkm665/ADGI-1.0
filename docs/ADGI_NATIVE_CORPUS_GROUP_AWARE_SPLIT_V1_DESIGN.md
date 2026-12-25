# ADGI Native Corpus Group-Aware Split — V1 Design

Status: implemented as opt-in v5; deterministic preparation, independent source-to-shard replay, provenance binding, group-aware leakage prevention, and synthetic scale gates are implemented and CI-verified. A real-corpus pilot remains pending. v4 remains the default.
Target: the open Draft PR #273 branch `chatgpt/natural-language-fixed-code-main-20261220`.
This document does not change existing v4 shard behavior.

## 1. Problem being closed

The current v4 preparer assigns each exact normalized-content group independently from its content SHA-256. The generation-preserved provenance sidecar is audited after splitting, but `source_document_id`, `document_family_id`, and `canonical_url` do not currently influence partition assignment. Therefore a family or source identity can be split across train, validation, and test even though the audit detects that leakage.

The next format must assign indivisible connected groups before writing any shard. A post-hoc audit alone is insufficient.

## 2. Group graph semantics

Each source document is one graph vertex. The following relations create undirected edges:

1. **Exact normalized-content relation:** documents whose NFC + whitespace-normalized UTF-8 content is byte-identical are connected. Digest and byte length may index candidates, but exact bytes must still be compared before treating two documents as identical.
2. **Provenance identity relation:** documents sharing the same non-empty value for the same namespaced field are connected:
   - `source_document_id`
   - `document_family_id`
   - `canonical_url`

Identity fields are namespaced. For example, a URL string equal to a family-ID string does not connect documents unless the values match within the same field.

All edges are combined using **transitive closure / connected components**. If document A shares a family ID with B, and B shares a canonical URL with C, A, B, and C form one indivisible component even if A and C share no direct key. If one document carries multiple identity keys, it joins those identity groups. Do not select one “primary” identity or silently discard conflicting links.

Null and empty optional values create no edge. Whitespace-only values are invalid. Identity values are compared exactly after the same explicit trimming rule used by the provenance audit; URL canonicalization, case folding, fuzzy matching, and semantic inference are out of scope. Missing provenance is not inferred from text. Exact-content grouping still applies to documents without provenance.

## 3. Deterministic assignment

For each connected component:

1. Sort its distinct `document_id` strings by their UTF-8 byte representation.
2. Build a length-prefixed byte stream (8-byte unsigned big-endian byte length followed by each UTF-8 ID).
3. Compute SHA-256 over the stream.
4. Interpret the first 8 digest bytes as an unsigned big-endian integer and take modulo 10,000.
5. Apply the declared train and validation thresholds; the remainder is test.

The component digest, not a row-level content digest, is the split key. This makes assignment independent of source row order while binding it to the component membership. The manifest must record the component-hash algorithm version, identity-field policy, split fractions, component count, and actual document counts per partition.

Components are indivisible. Do not rebalance by moving individual documents to hit exact percentage targets. Report actual component/document proportions; fail closed if any required partition is empty. A very large connected component may materially skew proportions; report the largest component size and warn rather than breaking the component.

## 4. Bounded-memory implementation

The preparer must remain disk-backed:

- SQLite stores document IDs, content-group representatives, identity-key representatives, union-find parent pointers, and final document-to-split assignments.
- Normalized document text remains in disk spools; it must not be accumulated in RAM.
- Use path compression and union-by-size/rank in the disk-backed disjoint-set structure.
- Stream component members in deterministic order to calculate component hashes; do not materialize a component's full member list.
- Preserve the existing source-file before/after identity and SHA-256 checks.
- Keep original source JSONL record bytes unchanged in the output shards.
- Preserve the provenance sidecar in the immutable generation and bind it in the manifest.

## 5. Manifest and compatibility

Introduce `adgi-native-corpus-shards-v5` for group-aware generations. The split metadata must identify:

- `algorithm: connected-components-v1`
- exact normalized-content edge policy;
- namespaced provenance fields and exact-value comparison policy;
- component digest encoding and modulo-10000 thresholds;
- component count, largest component document count, and actual partition document counts.

The v5 manifest must assert that every connected component maps to exactly one partition. The source-to-shard verifier must independently reconstruct the graph from the original source JSONL and recompute component assignments; it must not trust the preparer's component IDs or split labels.

Legacy v1-v4 generations remain readable and verifiable under their historical algorithms. They must never be reported as group-aware. The v4 audit remains useful for diagnosing old generations but does not retroactively repair them.

## 6. Independent verification requirements

The verifier must implement its own disk-backed grouping/replay path rather than importing the preparer's grouping or split-assignment helpers. It must compare every source record's original bytes against the correct shard stream and independently verify:

- source corpus digest and byte length;
- exact-content grouping;
- provenance identity edges and transitive closure;
- component digest and split assignment;
- shard byte digests and document counts;
- provenance sidecar bytes, row count, and digest;
- zero components spanning multiple partitions.

The verifier must support named-generation leases so historical reports remain reproducible after `CURRENT` advances.

## 7. Required negative and metamorphic tests

At minimum:

1. Same `document_family_id` across two otherwise unrelated documents keeps them together.
2. Same `source_document_id` across documents keeps them together.
3. Same `canonical_url` across documents keeps them together.
4. Transitive bridge: A-family-B and B-URL-C yields one component.
5. Exact normalized duplicate with distinct document IDs joins the same component.
6. A single document carrying two identity keys joins both identity groups.
7. Same text value in different identity namespaces does not create a cross-field edge by itself.
8. Null/empty metadata does not accidentally join unrelated documents.
9. Reordering source rows preserves component assignment and shard membership by document ID.
10. Changing a provenance identity changes the affected component digest/assignment where expected and changes generation identity.
11. Tampering with a sidecar and updating its manifest digest is still rejected by source-derived replay.
12. Tampering with a shard and updating its shard digest is still rejected by source-derived replay.
13. A component that would cross the old v4 hash partitions is kept whole in v5.
14. Legacy v4 generations without a provenance sidecar remain verifiable under v4 semantics.
15. Large synthetic input demonstrates bounded-memory behavior and no full-corpus materialization.

## 8. Acceptance gates

Implementation is complete only when:

- preparer and independent verifier agree on all component memberships and split labels;
- all required tests pass on Linux and Windows CI;
- v4 compatibility tests remain green;
- source-to-shard replay verifies a newly generated v5 fixture;
- the audit reports zero cross-split identity groups for a valid v5 generation;
- manifest and documentation clearly distinguish group-aware v5 from legacy v4.

No tokenizer fitting, model training, or validation/test leakage policy is changed by this split-format work. Validation and test partitions remain held out from any BPE/tokenizer fitting.


## 9. Implementation progress (2026-12-20)

The first reusable implementation primitive is now present:

- `adgi/native_corpus_grouping.py` provides a SQLite-backed disjoint-set structure with path compression, union-by-size, namespaced provenance identity keys, and deterministic component fingerprints over UTF-8-sorted document IDs.
- `tests/test_native_corpus_grouping.py` covers transitive family/URL bridges, namespace isolation, multi-key bridges, insertion-order-independent fingerprints, empty/oversized identity rejection, and unsupported namespaces.
- Follow-up hardening ensures parent chains are flattened before per-component digest queries, avoiding a full-corpus scan for every component once the caller has performed the one-time compression pass.

This is an implementation foundation only. The existing shard preparer and independent verifier still use the v4 content-hash split and have not yet been switched to v5. No v5 manifest is emitted, and no group-aware source-to-shard replay is claimed. CI status for this primitive is pending; no local test run is claimed.


## 10. v5 implementation and CI evidence (2026-12-20)

The opt-in v5 path is now implemented end-to-end for shard preparation and source-to-shard replay:

- `prepare_shards(..., split_strategy="group_aware")` emits `adgi-native-corpus-shards-v5`; the default remains `content_hash` and continues to emit v4.
- The preparer unions exact normalized-content duplicates after byte comparison and unions each namespaced provenance identity. It assigns one split per connected component and records component count, largest component size, per-partition document counts, digest encoding, identity policy, and exact-content policy in the manifest.
- `verify_native_corpus_shards.py` independently reconstructs the v5 graph in SQLite from the original JSONL, recomputes component fingerprints and split labels, then replays source record bytes and provenance sidecar bytes. It does not import the preparer's grouping module or split helper.
- The streaming training manifest loader, source-provenance leakage audit, and training-report verifier accept v5 while retaining v4 compatibility.
- CI includes the grouping and v5 integration test modules.

### CI evidence

For commit `b9e2ab0ef270451225d68d5ae4b626d3aaf03ac7`:

- Push run `50616580650`: SUCCESS.
- Pull Request run `50616586011`: SUCCESS.
- Windows generation lifecycle and GC tests: SUCCESS in both runs.
- POSIX generation lifecycle, GC, native model, codec, training, shard preparation, v4 replay, v5 grouping/replay, provenance audit, streaming, checkpoint, report-verifier, and experiment checks: SUCCESS.

Focused test counts in the Push run:

- Existing shard preparation: 33 passed.
- Legacy v4 source-to-shard replay: 6 passed.
- Disk-backed grouping primitive: 6 passed.
- Group-aware v5 preparation and independent replay: 4 passed, including family/source/URL grouping, exact-content bridge, provenance tampering, and shard tampering.
- Near-duplicate audit: 6 passed.
- Source-provenance leakage audit: 5 passed.

The first run exposed an ordering regression in the duplicate-only corpus validation; it was fixed by restoring the early distinct-content check. The next run exposed literal backslash-n in two new JSONL fixtures; those fixtures were corrected to write real newlines. The successful runs above are after both fixes.

### Remaining boundary

v5 is implemented and CI-verified but remains opt-in. The default shard-generation behavior has deliberately not switched from v4. A production default change should follow a real-corpus pilot that measures connected-component size skew, empty-partition risk, split proportions, SQLite time/disk use, and memory high-water. A single giant component can legitimately make a requested partition impossible; v5 fails closed rather than splitting that component.


### Streaming evaluation report v5 binding follow-up

A further integration test now exercises the complete path from a v5 generation into a streaming training report and back through the report verifier:

- The training report preserves the v5 source manifest and test-shard digest.
- The report verifier accepts the v5 schema and original-corpus identity fields.
- Its optional source-to-shard replay dispatches to the independent v5 graph reconstruction and confirms the preserved test partition.

Commit `86ab75ec30486c5d41cd8cb544699e7d8e531f70` passed both Push run `50616777584` and Pull Request run `50616783814`. The report-verifier suite explicitly passed `test_binds_stream_report_to_v5_group_aware_source_replay`.


### 11. First synthetic scale pilot and collision-bucket memory hardening (2026-12-20)

Before measuring scale, the preparer and independent v5 verifier were hardened so exact-content digest/length collision buckets are iterated directly from SQLite cursors instead of being materialized with `fetchall()`. Digest and byte length remain candidate indexes only; normalized bytes are compared in bounded chunks before any union. This avoids a Python list proportional to the number of records sharing one digest/length key.

Added `experiments/adgi_model_output/benchmark_native_corpus_group_aware_scale.py` and contract tests. The benchmark generates deterministic synthetic JSONL, runs v5 preparation plus independent source-to-shard replay, samples SQLite database/journal file sizes, records process RSS high-water and elapsed times, and writes a JSON report. It also supports a controlled giant-component scenario. It explicitly marks inputs as synthetic and does not imply production-corpus performance.

#### CI scale results

Commit `6f627fe7af042be9dcc6dbf6c505e1c398a40a0e`:

- Push run `50617316462`: SUCCESS.
- Pull Request run `50617320536`: SUCCESS.
- v5 scale benchmark contract tests: SUCCESS.
- 10,000-document preparation and independent replay: SUCCESS.
- 1,000-document single-giant-component fail-closed scenario: SUCCESS.
- Existing v5, v4 compatibility, training, checkpoint, report-verifier, and experiment checks: SUCCESS.
- Windows generation lock/GC checks: SUCCESS.

The first scale-contract CI attempt failed because the SQLite sampler searched only the benchmark parent while the preparer creates its database under the nested shard directory. The sampler was corrected to search recursively; the successful Push/PR runs below are after that fix.

The downloaded Push-run artifact `17362571249` was re-hashed locally; ZIP SHA-256 `b2a265de2f938e01124ea89d5c7414fe1554c89412bff2602cdeeebb8db3bb60` matches the GitHub artifact digest.

For the 10,000-document synthetic paired-family corpus:

| Metric | Measured |
|---|---:|
| Source bytes | 1,770,000 |
| Connected components | 5,000 |
| Largest component | 2 documents |
| Preparation | 3.647 s |
| Independent replay | 7.946 s |
| Process RSS high-water | 293,134,336 bytes |
| Sampled peak SQLite files | 7,796,224 bytes |
| Train / validation / test documents | 7,966 / 1,056 / 978 |
| Train / validation / test fractions | 79.66% / 10.56% / 9.78% |

The independent replay reconstructed all 5,000 components and confirmed the emitted partitions. RSS is the process high-water observed by `getrusage` for the benchmark process (not a per-stage isolated peak); SQLite bytes are sampled every 5 ms and may miss a shorter transient maximum.

For the 1,000-document corpus whose documents all share one family identity, the preparer returned `FAILED_CLOSED_EMPTY_PARTITION` with `group-aware split did not populate all partitions`. It did not split the component to force three partitions.

#### Interpretation and remaining gate

This establishes a first reproducible 10k synthetic engineering baseline and verifies giant-component fail-closed behavior. It does **not** establish scaling on the user's actual corpus, semantic/near-duplicate leakage detection, or production resource requirements. The next gate is a representative real-corpus pilot (or a user-approved anonymized/provenance-preserving sample) at progressively larger sizes, with component-size quantiles, top-component identities/counts, partition skew, disk use, wall time, and peak RSS. The v5 default remains opt-in and v4 remains the default.


### 12. 50,000-document synthetic scale result (2026-12-20)

The workflow was extended to 50,000 synthetic documents after the 10k run. The 50k run completed successfully:

- Push run `50617544458`: SUCCESS.
- Pull Request run `50617547324`: SUCCESS.
- Native model job and Windows generation-lock job: SUCCESS in both runs.
- Scale artifact: `17363011270`, `adgi-v5-corpus-scale-benchmark`.
- Downloaded ZIP SHA-256: `abaeaefcc12998909ee106ca624712efdbc8b04522a4425fb22491a4b81911ca`.

For 50,000 synthetic documents (25,000 connected components, each at most two documents):

| Metric | Measured |
|---|---:|
| Source bytes | 8,850,000 |
| Connected components | 25,000 |
| Largest component | 2 documents |
| Preparation | 16.026 s |
| Independent source-to-shard replay | 144.970 s |
| Process RSS high-water | 299,008,000 bytes |
| Sampled peak SQLite files | 38,655,488 bytes |
| Train / validation / test documents | 39,886 / 5,030 / 5,084 |
| Train / validation / test fractions | 79.772% / 10.060% / 10.168% |

The independent replay reconstructed all 25,000 components and validated the emitted partitions. The giant-component fail-closed control also passed: a 1,000-document corpus in one connected component returned `FAILED_CLOSED_EMPTY_PARTITION`, without splitting that component.

The 50k preparation time is about 5.0x the 10k preparation time, while replay time is about 18.4x the 10k replay time. This is a material warning: the independent verifier is currently the scaling bottleneck and must be profiled/optimized before increasing the synthetic scale target. RSS high-water increased only slightly between the two runs, but this is a process-wide high-water measurement, not a per-stage isolated peak. SQLite file size was sampled every 5 ms and may miss transient peaks.

Both sizes are deterministic synthetic corpora, not representative real-world corpora. They do not prove semantic near-duplicate detection, actual-corpus provenance coverage, or production resource requirements. **Do not infer that 100k is an appropriate next gate from these results.** First profile the v5 independent replay's grouping, component-root iteration, digest calculation, and SQLite query plan; then rerun the 10k/50k pair after any optimization and preserve independent verification semantics.

### 13. Exact-content digest-collision regression (2026-12-20)

Added `test_group_aware_digest_collisions_do_not_merge_distinct_content` to force 120 equal-length, distinct normalized document bodies to share one synthetic digest value during preparation. The expected contract is that digest and byte length only select candidate rows; bounded byte-for-byte comparison must prevent false grouping. The test then invokes the independent source-to-shard verifier against the original source bytes and checks that all 120 components remain distinct.

The first CI attempt exposed a fixture bug: the generated JSONL used a literal backslash-n instead of a line terminator. The fixture was corrected in commit `745ead8f6006d8c4d749a0c0bbd4f88e9b70b376`. PR run `50618473738` passed the disk-backed shard preparation suite and group-aware v5 preparation/independent replay suite, including this collision regression. The complete workflow was still running when this documentation update was made.


### 14. Independent replay component-membership query optimization (2026-12-20)

The 50k profile showed that preparation took 16.0 s but independent replay took 145.0 s. Code inspection identified a concrete avoidable cost in the independent verifier: it enumerated each component by issuing `WHERE parent_id = ? OR document_id = ?` membership queries without an index on `parent_id`. With mostly singleton components, this could repeatedly scan the entire nodes table.

Commit `4df5a5f996eb43badade7c5bc311e9ce2e314387` changes the verifier to:
- add a composite `(parent_id, document_id COLLATE BINARY)` index;
- rely on the post-compression disjoint-set invariant that every root is self-parented, so `parent_id = root` includes the root and all members without the OR predicate;
- use SQLite BINARY ordering for component roots and members, preserving UTF-8 byte-order semantics while allowing the index to satisfy ordered membership scans.

This is an optimization of the independent verifier only; it does not change grouping edges, component digest encoding, split assignment, or shard bytes. At the time this section was first drafted, the commit's Push and PR CI runs were pending. Both subsequently completed successfully, and the post-optimization measurements are recorded below.


#### Post-optimization 50k rerun

The verifier query optimization was exercised by CI commit `4df5a5f996eb43badade7c5bc311e9ce2e314387`:

- Push run `50618611550`: SUCCESS.
- Pull Request run `50618616095`: SUCCESS.
- Windows generation-lock job: SUCCESS in both runs.
- 10k preparation + independent replay: SUCCESS.
- 50k preparation + independent replay: SUCCESS.
- 1k giant-component fail-closed control: SUCCESS.
- Downloaded artifact `17362923038`; ZIP SHA-256 `1cc31df97224aaf9894bc306afe04c54764ae0da3708768a33142c461a1d3e59`.

Updated measurements from the same deterministic synthetic benchmark inputs:

| Metric | 10,000 documents | 50,000 documents |
|---|---:|---:|
| Preparation | 3.144 s | 16.000 s |
| Independent replay | 3.090 s | 15.592 s |
| Process RSS high-water | 297,664,512 bytes | 298,758,144 bytes |
| Sampled peak SQLite files | 7,796,224 bytes | 38,655,488 bytes |
| Components reconstructed | 5,000 | 25,000 |

The 50k independent replay fell from 144.970 s before the index/query change to 15.592 s after it (about 9.3x faster). The 10k replay also fell from 7.946 s to 3.090 s. Preparation remained approximately linear with corpus size. Both rerun reports have `status=VALIDATED` and `independent_replay_verified=true`.

This is a strong synthetic engineering result for the specific mostly-paired component distribution. It does not establish performance for highly connected or pathological identity graphs, nor for a real corpus. The 1k all-in-one-component control still fails closed, as required. A 100k synthetic run is now a reasonable next controlled scale gate, but it should retain the same correctness checks and should not replace the real-corpus pilot requirement.


### 15. 100,000-document synthetic scale gate (2026-12-20)

The 100k gate was added in commit `b179f65c40836cb52cd18f74e9b9efc95a7e281e` and ran the full preparation + independent source-to-shard replay path at 10k, 50k, and 100k, followed by the 1k all-in-one-component fail-closed control.

CI:
- Push run `50618898624`: SUCCESS.
- Pull Request run `50618902921`: SUCCESS.
- Both Linux native-code-model and Windows generation-lock jobs: SUCCESS.
- The 100k step, all lower-size benchmark steps, giant-component control, and artifact upload all completed successfully.
- Push artifact `17363606549`, ZIP SHA-256 `2a0661d68dc44ec4491984f4e523cd95146216edd01a52f709d99b5d4e18364a`.
- Pull Request artifact `17362543897`, ZIP SHA-256 `13f982829268aa0bd62ede6399ed1e8c59b3cd216c11a88fc80b946b5d1b2111`.

For 100,000 synthetic documents (50,000 connected components; largest component 2 documents), the PR-run report measured:

| Metric | Measured |
|---|---:|
| Source bytes | 17,700,000 |
| Preparation | 44.770 s |
| Independent source-to-shard replay | 44.149 s |
| Process RSS high-water | 298,561,536 bytes |
| Sampled peak SQLite files | 77,497,856 bytes |
| Train / validation / test documents | 80,032 / 9,930 / 10,038 |
| Train / validation / test fractions | 80.032% / 9.930% / 10.038% |
| Replayed components | 50,000 |
| Independent replay | VALIDATED |

The Push-run 100k report also validated all 50,000 components, with 75.932 s preparation, 75.230 s independent replay, 294,461,440 bytes process RSS high-water, and 77,451,264 sampled SQLite bytes. Its corresponding 10k and 50k stages were also slower than the PR run (7.60/7.44 s and 37.88/37.51 s versus 4.47/4.32 s and 23.16/21.80 s), indicating substantial runner-time variability or contention. Therefore, do not treat the PR-run and Push-run timing difference as a code regression; both are successful independent repetitions of the same deterministic inputs. The near-identical RSS and SQLite footprints are more stable across the two runs.

The 1,000-document all-in-one-family control again returned `FAILED_CLOSED_EMPTY_PARTITION`; it did not split the giant component to force all partitions to exist.

#### Interpretation and limits

The v5 pipeline now has successful end-to-end synthetic runs through 100k documents, including independent reconstruction of every connected component and exact source-to-shard replay. For this benchmark's mostly paired identity graph (maximum component size 2), process RSS remained approximately 294–299 MB from 10k through 100k, while sampled SQLite storage scaled from about 7.8 MB to 77.5 MB.

This does **not** establish scaling for large/transitive/high-degree identity components, a real user corpus, semantic near-duplicate detection, or production resource requirements. The benchmark RSS is a process-wide high-water mark, not a per-stage isolated peak; SQLite sampling occurs every 5 ms and may miss transient peaks. A real-corpus pilot remains mandatory before changing the default from v4 to v5. The v5 strategy remains opt-in.


### 16. 100,000-document mixed-component skew gate and latest PR verification (2026-12-20)

The next controlled scale run added a 100k corpus in which 5% of documents (5,000) belong to one connected component, while the remainder follow the deterministic mostly-paired synthetic pattern. This exercises a materially larger component without requiring the whole corpus to collapse into one partition.

CI on branch `chatgpt/natural-language-fixed-code-main-20261220`, HEAD `57efa819951405e7593e09f673437d4802fbca10`:
- Push run `50619563264`: at the time of this documentation update, the Linux native-code-model job had completed the ordinary 100k run and was executing the 5%-giant mixed-component run; do not treat the Push run as complete here.
- Pull Request run `50619567468`: SUCCESS; native-code-model and Windows generation-lock jobs both SUCCESS.
- PR artifact `17363152992`, declared SHA-256 `f18624026aa3a4bc0f80975a8c640a1b79f5bd9ec411a3e0e93eae85bec306ba`; downloaded ZIP SHA-256 independently recomputed and matched.
- The PR run passed 10k, 50k, 100k, 100k mixed-component skew, all-in-one giant fail-closed control, near-duplicate audit, provenance leakage audit, chunk-fed JSONL/long-document, Unicode normalization, exact identity, bounded-memory shard iterator, streaming trainer/resume, strict checkpoint, independent report verification, symbol codec/corpus, sequence-length baseline, and joint-objective checks.

Verified reports from the downloaded PR artifact:

| Metric | 100k mostly-paired | 100k with 5% giant component |
|---|---:|---:|
| Source bytes | 17,700,000 | 17,690,000 |
| Connected components | 50,000 | 47,501 |
| Largest component | 2 docs | 5,000 docs (5%) |
| Preparation | 44.504 s | 44.702 s |
| Independent replay | 43.892 s | 43.955 s |
| Process RSS high-water | 298,672,128 bytes | 298,856,448 bytes |
| Sampled peak SQLite files | 77,497,856 bytes | 77,070,336 bytes |
| Train / validation / test docs | 80,032 / 9,930 / 10,038 | 81,048 / 9,398 / 9,554 |
| Independent replay | VALIDATED (50,000 components) | VALIDATED (47,501 components) |

The 5,000-document connected component remained intact and was assigned wholly to one partition; the pipeline did not break it apart to improve partition ratios. The 1,000-document all-in-one-component control separately returned `FAILED_CLOSED_EMPTY_PARTITION`, confirming fail-closed behavior when the component structure makes all partitions impossible to populate.

The observed 100k mixed-component run shows that this specific 5%-giant synthetic distribution can be prepared and independently replayed without a measurable increase in process RSS relative to the mostly-paired run on this CI runner. This is not a general guarantee for arbitrary graph topology or component count, and timing is runner-dependent. RSS remains a process-wide high-water mark; SQLite size is sampled every 5 ms. All inputs are synthetic. Real-corpus pilot, semantic near-duplicate evaluation, and production resource characterization remain outstanding; v5 remains opt-in and v4 remains the default.
