# ADGI open-growth phrase/word tokenizer candidate: mechanism design

Date: 2026-12-31
Status: experimental micro-corpus prototype implemented; synthetic unit tests pass. Not fitted on OASST1 and not benchmarked against Byte-BPE.

## 1. Candidate identity

Working name: Boundary-Aware Phrase Lexicon (BAPL).

BAPL is a separate tokenizer candidate, not a modification to the production Byte-BPE tokenizer. Its distinguishing mechanism is variable-length phrase/word discovery over lossless lexical spans, followed by longest-match phrase encoding with byte fallback. It does not learn a sequence of pairwise byte merges.

The candidate is intended to test the user's phrase-first, word-next, character/byte-fallback direction while avoiding fixed semantic categories, fixed vocabulary ceilings, and permanent language-specific ID ranges.

## 2. Lossless lexical span layer

The mining layer segments training text into reversible spans. Every span retains its exact original UTF-8 bytes and source offsets.

Proposed deterministic span classes are descriptive only, not token-ID partitions:
- whitespace runs: preserve exact spaces, tabs, and line breaks;
- letter/mark/digit runs: maximal Unicode runs, including mixed Latin letters and digits where no explicit separator occurs;
- CJK ideographs: individual Unicode code points as initial atoms, allowing variable-length phrases to be mined across adjacent CJK atoms;
- punctuation and symbols: exact code-point spans, with emoji sequences kept intact where the chosen grapheme segmenter supports them; otherwise byte fallback preserves them exactly;
- invalid or unclassified sequences: UTF-8 byte fallback.

These classes are not semantic labels, model inputs, or fixed ID ranges. They only provide candidate boundaries. The implementation must version its Unicode segmentation policy and record it in the tokenizer fingerprint.

A future implementation must prove that concatenating the span bytes reconstructs every input document exactly, including mixed scripts, whitespace, punctuation, combining marks, and emoji.

## 3. Variable-length phrase discovery

Phrase discovery operates on the train split only.

1. Build a stream of reversible lexical spans for each document.
2. Enumerate repeated contiguous spans with variable length. Do not impose a fixed n-gram length or fixed phrase depth. Candidate enumeration must be bounded by observed document boundaries and available memory, not a semantic category inventory.
3. Exclude candidates that cross document boundaries. By default, punctuation-delimited spans are mined separately; whitespace between words remains part of a candidate phrase so multiword expressions can be represented losslessly.
4. Count non-overlapping occurrences under a deterministic left-to-right occurrence policy. Also record raw overlapping frequency for audit, but do not use it as if all occurrences could be encoded simultaneously.
5. Score each candidate by net description-length gain:
   - gross saving = bytes or fallback units avoided by replacing its selected non-overlapping occurrences;
   - dictionary cost = serialized candidate bytes plus required metadata and an amortized identifier/index cost;
   - selection score = gross saving minus dictionary cost, with a deterministic tie-break based on byte sequence.
6. Select the best positive-gain candidate, add it as a new phrase unit, replace its selected occurrences in the training representation, then recompute affected candidates. Stop naturally when no candidate has positive net gain or no repeated candidate remains.

The exact score unit and accounting model must be frozen before implementation. It must account for the actual encoding baseline, not assume every phrase saves one token. A phrase must not be selected merely because its raw occurrence count is high.

This is variable-length substring/phrase selection with explicit dictionary-description cost. It is not a literal fixed n-gram table. It is also not claimed to be novel until benchmarked and compared against standard alternatives.

## 4. Encoding and decoding

- Phrase units are matched against the original text using a deterministic longest-match scan.
- When two phrase candidates have equal span length, choose the lower stable token ID; all matching behavior is versioned.
- Unmatched text falls back to reversible UTF-8 byte IDs. No unknown text is discarded or normalized.
- Whitespace and punctuation can be part of a phrase only when those exact bytes were observed in the candidate; otherwise they use byte fallback.
- Decode concatenates phrase bytes and fallback byte values, then decodes UTF-8 under an explicit error policy.
- Reserved control IDs remain separate from text pieces.
- The candidate's tokenizer ID and metadata schema must be distinct from `utf8-byte-bpe-v1`; it must never be loaded as a ByteBPETokenizer by inference code.

## 5. Open growth and immutable snapshots

The initial snapshot contains only reserved IDs and byte fallback. Learned phrase IDs append after the current vocabulary end.

An extension:
- reads new approved training documents only;
- mines candidates against the current phrase/byte representation without rewriting existing entries;
- appends new phrase entries only;
- preserves every old ID's exact byte meaning and all old matching priorities;
- fingerprints tokenizer ID, schema version, segmentation-policy version, phrase bytes, ordering, parent fingerprint, and full ancestor chain;
- rejects shrinkage, ID reuse, duplicate phrase entries, invalid byte sequences, and inconsistent lineage.

Because longest-match behavior can change when new phrases are added, compatibility means old IDs and decode meanings remain stable; it does not mean the same input text must retain the same token sequence after extension. This distinction must be explicit in metadata and tests.

## 6. Complexity and feasibility gates

The candidate miner in `adgi/open_growth_tokenizer.py` has been upgraded from exhaustive substring enumeration to a generalized suffix automaton over lexical-span sequences.

Implemented:
- reset automaton extension to the root for each document, preventing cross-document phrases;
- suffix-link occurrence propagation to discover variable-length repeated substrings;
- at most linear automaton state count in the total number of lexical spans (standard suffix-automaton bound);
- compact candidate descriptors rather than materializing every candidate phrase at once;
- deterministic document ordering and bytewise tie-breaking;
- KMP-based exact occurrence scans to count non-overlapping matches;
- retain only the current best candidate and its occurrence positions, rather than retaining occurrence lists for every candidate;
- cumulative `max_mining_work` accounting for automaton transitions, clone copying, suffix-link ordering/propagation, candidate materialization, and KMP comparisons.

The automaton state/descriptor storage is linear in input span count. However, this does **not** make the complete mining procedure linear-time: suffix-link ordering is currently charged at an O(N log N) estimate, and scoring many distinct candidates can require repeated corpus scans. The cumulative work budget (default 250,000) is therefore still mandatory. The budget is a deterministic work guard, not a wall-clock or peak-RSS measurement. No claim is made that this is ready for OASST1.

Cloud validation:
- Exact code/workflow HEAD `abb3105294e6f029240d808e6174b27eed55f75d`.
- Pair-aware workflow [Run 52964481770](https://github.com/hkm665/ADGI-1.0/actions/runs/52964481770): success; 156 tests passed.
- Added tests for repeated substrings within/across documents, no cross-document candidate, and N-log-N-bounded work on a high-cardinality synthetic sequence.
- The existing synthetic tests continue to cover mixed English/Chinese phrase discovery, exact unseen-text reconstruction, longest-match encoding, byte fallback, deterministic snapshots, append-only IDs, metadata integrity, and work-budget rejection.

Still required before any full-corpus fitting:
- actual serialized dictionary-cost accounting against matched-size Byte-BPE;
- realistic-length encode/decode latency and candidate-mining runtime;
- end-to-end `_mine_phrases` multi-round resource profiling, including repeated candidate scoring.
- improve suffix-link ordering if N-log-N sorting cost is material (e.g. length counting sort);
- validate generalized suffix-automaton occurrence semantics against a brute-force oracle on randomized tiny multi-document corpora (completed: 120 deterministic random cases; cloud workflow Run 52965190719 passed at code/test HEAD `9cbbc31b4f7f2893a48a07335bc9eb210ce70545`);
- audit dictionary-cost accounting against actual serialized snapshot bytes and matched-size Byte-BPE;
- confirm streaming/chunked corpus ingestion and train-only interface;
- measure encode/decode latency and candidate-mining runtime at realistic lengths.

The cloud workflow oracle validation used only tiny randomized synthetic documents. A separate cloud-runner profiling job measured candidate discovery with three synthetic patterns (6,000 lexical spans each); each scenario ran in its own Python process and the JSON profiles were uploaded as an Actions artifact.

Successful cloud profile: [Run 52965648767](https://github.com/hkm665/ADGI-1.0/actions/runs/52965648767), exact HEAD `ae55d5f18b31647deac78f863d67c89c9df47d32`; the same workflow completed 157 tests successfully. Artifact: `bapl-synthetic-memory-profile` (ID `18330686074`).

| Scenario | Input payload | Candidate descriptors | Work units | Elapsed | tracemalloc peak | Process peak RSS |
|---|---:|---:|---:|---:|---:|---:|
| high-cardinality | 90,000 B | 0 | 107,999 | 0.064668 s | 3,914,944 B | 41,672,704 B |
| periodic | 17,000 B | 5,995 | 102,022 | 0.074048 s | 4,199,960 B | 41,988,096 B |
| repetitive | 48,000 B | 5,989 | 102,008 | 0.071014 s | 4,135,620 B | 42,856,448 B |

The process RSS values are Linux `ru_maxrss` converted from KiB to bytes and include the Python/runtime baseline; `tracemalloc` measures Python-tracked allocations and is not total process memory. The 0.065–0.074 s timings are runner-specific measurements, not portable performance guarantees. The profile covers suffix-automaton candidate discovery only, not the complete `_mine_phrases` multi-round scoring procedure, tokenizer fitting, or encoding/decoding.

The first profiling attempt (Run 52965414083) was a false green: the script could not import the repository package, and the shell pipeline did not propagate the Python failure. Its empty artifact was discarded as invalid evidence. The import path was fixed in commit `91799b39ba88dd424aec5919ce6aa8f026af76a3`; the workflow was hardened with `set -o pipefail` in commit `ae55d5f18b31647deac78f863d67c89c9df47d32`. Only the latter successful run above is used for measurements.

A second, fail-closed validation was run after hardening the workflow to set `PYTHONPATH`, enable `set -euo pipefail`, validate each JSON record, and require exactly three profile files. Exact workflow HEAD `a3a26d0245318a274413c3b14d8cdba8207d49c2`; [Run 52966033803](https://github.com/hkm665/ADGI-1.0/actions/runs/52966033803) succeeded and ran 157 tests. Artifact ID: `18329538560`.

| Scenario | Input payload | Candidate descriptors | Work units | Elapsed | tracemalloc peak | Process peak RSS |
|---|---:|---:|---:|---:|---:|---:|
| repetitive | 48,000 B | 5,989 | 102,008 | 0.068356 s | 4,135,620 B | 42,795,008 B |
| high-cardinality | 90,000 B | 0 | 107,999 | 0.059838 s | 3,914,944 B | 41,717,760 B |
| periodic | 17,000 B | 5,995 | 102,022 | 0.079903 s | 4,199,960 B | 41,881,600 B |

This second run independently reproduces the approximate 4 MB Python-tracked allocation and 41.7–42.8 MB process RSS range on the same runner class. It is still candidate-discovery-only and must not be interpreted as a complete miner or OASST1 resource bound.

These measurements show no obvious resource blow-up for these three 6,000-span synthetic inputs, but they do not establish OASST1-scale feasibility. Do not run BAPL on OASST1 until full-mining resource behavior, actual dictionary-cost accounting, realistic-length latency, and the train-only interface have been reviewed.

### Full multi-round miner and serialized dictionary smoke profile

A separate cloud profile now exercises the complete `BoundaryAwarePhraseTokenizer.train()` path, including repeated candidate scoring/replacement rounds, and measures the serialized tokenizer metadata. Exact workflow HEAD `d200bd6c6e68c11a504ffb7212dc15597520ffb9`; [Run 52966193889](https://github.com/hkm665/ADGI-1.0/actions/runs/52966193889) succeeded, with 157 tests passed. Artifact: `bapl-synthetic-full-mining-profile` (ID `18328914075`).

| Scenario | Input words | Payload bytes | Mined phrases | BAPL encoded tokens | Byte fallback tokens | Metadata bytes | Peak RSS | Elapsed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| repetitive | 256 | 2,044 | 4 | 116 | 2,044 | 3,358 | 32,747,520 B | 0.139447 s |
| high-cardinality | 256 | 3,836 | 0 | 3,836 | 3,836 | 297 | 32,264,192 B | 0.006438 s |
| periodic | 256 | 1,531 | 4 | 135 | 1,531 | 1,388 | 32,567,296 B | 0.106878 s |

The encoded-token reduction is not a complete compression or storage win. In the repetitive case, the 1,928-token reduction is accompanied by 3,358 bytes of serialized metadata for only 2,044 bytes of source text; periodic data similarly has 1,388 metadata bytes against 1,531 source bytes. This tiny synthetic corpus is not a fair amortized dictionary comparison, but it exposes why raw token-count reduction cannot be used as the acceptance metric. The high-cardinality case correctly discovers no phrases and retains byte fallback.

The profile is still a small four-document smoke test with a 1,000,000 work-unit ceiling and at most four appended phrases. It does not establish large-corpus scaling, train/validation leakage safety, tokenizer fit/encode throughput, or superiority to matched-size Byte-BPE. The next gate must amortize the actual serialized dictionary across a held-out corpus and compare total storage/sequence cost at matched vocabulary and compute budgets. Do not fit OASST1 from this profile.

## 7. Falsifiable hypotheses

H1: BAPL can reduce held-out UTF-8 bytes per text token versus standard byte-BPE at comparable vocabulary and serialized-storage budgets.

H2: Any gain persists separately for English and Chinese, rather than being driven by one language or repeated template strings.

H3: Longest-match phrase lookup and candidate discovery remain within practical latency and memory budgets.

H4: 100% exact round-trip fidelity is maintained for held-out and arbitrary unseen mixed-script text.

A failure of any of H1-H4 means the candidate does not qualify for the next window-budget stage, regardless of its conceptual appeal.

## 8. Explicit non-claims and stop conditions

- The prototype is implemented and its synthetic correctness tests pass, but it has no OASST1 fit, held-out comparison, or realistic runtime/memory benchmark.
- It does not claim improved language learning or model quality.
- It does not authorize full OASST1 fitting, model training, sampler changes, or weight updates.
- If variable-length phrase discovery collapses into an inefficient or near-equivalent BPE implementation, stop and document that result rather than relabeling it as a new mechanism.
- If dictionary overhead erases token savings, reject the candidate or revise the hypothesis before any held-out run.


## 9. Pre-fitting scoring audit finding (2026-12-31)

A source review after the synthetic candidate-discovery profile identified an unresolved scoring-accounting issue in `_mine_phrases`:

- Current heuristic computes gross gain as `nonoverlap * (len(phrase) - 1)`, while subtracting `len(phrase) + 8` as a rough dictionary allowance. The terms are not yet tied to one explicitly defined serialized representation or unit.
- After the first selection round, the working sequences contain already-selected phrase entries as single units. A later candidate can contain such entries; its marginal corpus-token savings therefore cannot safely be inferred from UTF-8 byte length alone.
- The current fixed `+8` metadata allowance is not measured from the canonical serialized tokenizer snapshot. It is not a demonstrated upper bound on dictionary/index/fingerprint/storage overhead.

This is a research-validity issue, not a suffix-automaton candidate-discovery failure. The randomized oracle and 6,000-span memory profile remain valid for their stated narrow scopes. However, they do not validate the phrase ranking objective or net compression claims.

Before any OASST1 fitting, define one reproducible marginal description-length objective using an explicit token-ID stream serialization and the exact canonical tokenizer metadata serialization. For every greedy round, calculate the current encoded corpus cost, the candidate-updated corpus cost, and the actual metadata-size delta in bytes under that same protocol. Include token-ID width/varint behavior and candidate IDs, and test cases where a later candidate contains an already-selected phrase. If the eventual production storage format differs, report both the frozen comparison format and the actual storage format rather than silently mixing units.

Required next work:
1. Specify and document the comparison serialization (including token-ID integer encoding) and canonical metadata bytes.
2. Refactor candidate scoring to compare actual marginal serialized bytes, including previously selected phrase tokens.
3. Add deterministic tests for first-round and later-round candidates, multi-byte Unicode, metadata-size changes, and a counterexample where the old heuristic chooses a non-beneficial candidate.
4. Re-run synthetic correctness/resource gates and report both candidate discovery and complete multi-round mining cost.

Until these pass, BAPL remains an algorithm prototype only. No OASST1 fitting, held-out comparison, model training, sampler change, or weight update is authorized; production eligibility remains `NOT_APPROVED`.


## 10. Full-mining synthetic profile and exact-cost scoring refactor (2026-12-31)

The first complete `train()` profiling pass ran on four-document, 256-lexical-item synthetic corpora with at most four phrases. Successful pre-refactor profile: [Run 52966292892](https://github.com/hkm665/ADGI-1.0/actions/runs/52966292892), artifact `bapl-synthetic-full-mining-profile` (ID `18330341796`). These numbers describe the previous heuristic scorer, not the exact-cost scorer now under test:

| Scenario | Input bytes | Phrases | Encoded token IDs | Token reduction vs byte fallback | Metadata bytes | Phrase payload bytes | Time | tracemalloc peak | Process peak RSS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| high-cardinality | 3,836 | 0 | 3,836 | 0 | 297 | 0 | 0.009045 s | 299,208 B | 32,333,824 B |
| periodic | 1,531 | 4 | 135 | 1,396 | 1,388 | 540 | 0.114968 s | 420,831 B | 32,792,576 B |
| repetitive | 2,044 | 4 | 116 | 1,928 | 3,358 | 1,525 | 0.151357 s | 493,048 B | 32,677,888 B |

The old scorer's apparent token-count reductions were misleading: periodic metadata alone was nearly as large as the input, while repetitive metadata exceeded the entire source payload. These are small synthetic corpora and do not establish any held-out compression result. They do show why token count alone is an invalid acceptance metric.

The scorer is being refactored to the frozen protocol in `reports/adgi-bapl-serialized-cost-protocol-20261231.md`: full-document longest-match tokenization, fixed-width unsigned-64-bit token-ID stream bytes (8 bytes per ID), plus exact canonical compact JSON metadata bytes encoded as UTF-8 with ensure_ascii=False. Each candidate is evaluated by the actual total-cost delta after appending its real token ID; this accounts for the exact ID count, metadata/fingerprint changes, and interaction with already-selected phrases. The prior fixed `+8` heuristic is removed.

A deterministic counterexample test was added where the old heuristic is positive but the exact corpus-plus-metadata objective must reject the phrase; additional tests cover uint64 range validation, canonical UTF-8 metadata sizing, and multi-byte Unicode. The first exact-cost implementation exposed two fail-closed conditions during cloud runs: the initial patch referenced the work-budget callback before defining it (fixed in commit `c1f116882e383244fbb2046266429eafe2ca4ff4`), and the exact per-candidate rescans exceeded the initial 1,000,000-unit synthetic profile budget. The profiler budget was raised explicitly to 100,000,000 units for this bounded synthetic measurement; the production/default work guard has not been silently relaxed.

At the time of this historical subsection, the exact-cost scorer and extension path were still under review. Later fixed-width profile and full-greedy oracle results are recorded in Sections 10–11. The extension-path accounting gap was subsequently corrected and passed a dedicated cloud gate, as recorded below. No OASST1 fitting or held-out comparison is authorized; no model training, sampler modification, or weight update occurred. Production eligibility remains `NOT_APPROVED`.


### Serialization-format decision update

The initial marginal-cost protocol draft and the first exact-cost profiling attempt used unsigned LEB128. Before treating those numbers as evidence, the comparison format was tightened to a fixed-width unsigned 64-bit token-ID stream (8 bytes per ID), with canonical metadata JSON encoded as UTF-8 using `ensure_ascii=False`. This is now the frozen protocol in `reports/adgi-bapl-serialized-cost-protocol-20261231.md`, and the implementation uses `_fixed_width_token_id_stream_size`.

Consequently, the exact-cost measurements from Run 52966776776 (which used the earlier varint implementation) are superseded and must not be used as current protocol results. The synthetic full-mining workflow has been updated to measure both baseline and BAPL total bytes under the fixed-width protocol and to assert that the greedy result does not increase total cost. A new cloud run is pending. The fixed-width choice is a conservative, explicit comparison serialization; it is not yet asserted to be the final checkpoint storage format.


### Fixed-width uint64 exact-cost profile

The fixed-width implementation completed all three full-mining profile steps and uploaded non-empty JSON profiles in [Run 52967271945](https://github.com/hkm665/ADGI-1.0/actions/runs/52967271945), artifact ID `18331180680`. The complete workflow is green: 161 tests passed. This run used the frozen uint64 stream protocol and exact canonical UTF-8 metadata:

| Scenario | Byte-fallback stream | BAPL stream | Baseline total (incl. metadata) | BAPL total (incl. metadata) | Total cost reduction | Phrases | Time | tracemalloc peak | Process peak RSS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| high-cardinality | 30,688 B | 30,688 B | 30,985 B | 30,985 B | 0 B | 0 | 0.014576 s | 299,696 B | 32,210,944 B |
| periodic | 12,248 B | 464 B | 12,545 B | 1,106 B | 11,439 B | 4 | 1.485012 s | 421,319 B | 32,960,512 B |
| repetitive | 16,352 B | 736 B | 16,649 B | 2,061 B | 14,588 B | 3 | 2.671658 s | 510,243 B | 32,972,800 B |

All three inputs contain 256 lexical items across four synthetic documents; at most four phrases were allowed. These measurements are bounded synthetic evidence only. The periodic/repetitive cost reductions are specific to intentionally repeated patterns, not held-out language data. The high-cardinality case retains byte fallback and has zero cost regression.

An initial run, 52967201553, exposed an invalid test assumption: it expected ensure_ascii=False metadata to be shorter than ensure_ascii=True. The metadata schema stores phrase payloads as hexadecimal strings, so the serialized metadata fields are currently ASCII-only and both JSON modes have equal size. The test was corrected to assert canonical byte equality. Follow-up [Run 52967271945](https://github.com/hkm665/ADGI-1.0/actions/runs/52967271945) then completed successfully with 161 tests passed. The profile numbers in the table are from this fully green run.

The exact-cost scorer's per-candidate full-document rescans are still relatively expensive even on 256 lexical items (about 0.98–1.72 seconds in these runner scenarios). The explicit 100,000,000-unit budget was used only by this synthetic profiling job; the production/default 250,000 work guard remains unchanged. This performance cost is a blocker for any large-corpus fitting and should be reduced or bounded with a safe candidate-pruning strategy before scaling.

### Follow-up fixed-width workflow: complete pass

The canonical-metadata test was corrected to reflect the actual schema: phrase payloads are hex-encoded, so metadata is ASCII-only and `ensure_ascii=False` is an explicit canonical setting rather than a promise of shorter output than `ensure_ascii=True`. The follow-up cloud workflow [Run 52967271945](https://github.com/hkm665/ADGI-1.0/actions/runs/52967271945), exact tested HEAD `b231194c1334762facd04dffa7f8e2e76d7713b6`, completed successfully with **161 tests passed**. It uploaded both non-empty artifacts: `bapl-synthetic-memory-profile` (ID `18331215558`) and `bapl-synthetic-full-mining-profile` (ID `18331180680`). This supersedes the pending status above for the tested HEAD; Run 52967201553 remains a failed run due to the incorrect metadata-length assertion and is not a green gate.

Updated full-mining results under the fixed-width uint64 protocol:

| Scenario | Byte-fallback stream | BAPL stream | Baseline total | BAPL total | Total cost reduction | Phrases | Elapsed | tracemalloc peak | Process peak RSS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| high-cardinality | 30,688 B | 30,688 B | 30,985 B | 30,985 B | 0 B | 0 | 0.023589 s | 299,696 B | 32,481,280 B |
| periodic | 12,248 B | 464 B | 12,545 B | 1,106 B | 11,439 B | 4 | 1.485012 s | 421,319 B | 32,960,512 B |
| repetitive | 16,352 B | 736 B | 16,649 B | 2,061 B | 14,588 B | 3 | 2.671658 s | 510,243 B | 32,972,800 B |

The total-cost reductions in the repetitive and periodic synthetic fixtures are 87.6% and 91.2%, respectively; high-cardinality correctly yields no reduction and no regression. These are deliberately repetitive four-document fixtures of 256 lexical items, with at most four new phrases. They are not representative of OASST1 or natural held-out dialogue and must not be used as an expected compression rate. The total-cost figures include actual 8-byte IDs and the complete serialized metadata snapshot, but exclude runtime memory and model/checkpoint storage as defined by the frozen protocol.

The exact scorer remains expensive: the repetitive fixture took 2.67 s and periodic 1.49 s on this runner, even at 256 lexical items. The explicit 100,000,000-unit profiling budget is synthetic-only; the default 250,000 work guard remains unchanged. The next algorithmic gate is to bound/prune candidate evaluation without changing exact marginal-cost decisions, then test against a brute-force small-corpus greedy oracle and adversarial runtime/RSS cases. No OASST1 BAPL fitting or held-out evaluation is authorized yet.

### Extension-path audit: exact parent-dictionary and lineage scoring

The extension path has now been brought onto the exact marginal-cost contract:

- `_tokenizer_mining_sequence()` derives candidate-mining units from the actual parent tokenizer output. Existing phrase IDs remain atomic; consecutive byte-fallback IDs are reconstructed into reversible lexical spans before candidate discovery.
- The first extension candidate is scored against the actual parent snapshot. Its proposed child snapshot includes the new parent fingerprint and full lineage in canonical metadata, so the one-time lineage cost is charged rather than silently placed in the baseline.
- After the first accepted addition, every subsequent candidate is scored against the current intermediate child dictionary while retaining the same child parent/lineage metadata.
- Candidate document stream sizes are recomputed for every document containing the raw candidate bytes; unaffected documents retain their exact cached stream size. The full candidate metadata delta is always included.
- Append-only phrase IDs remain in the original order, and the child snapshot records the parent fingerprint and lineage.

Regression coverage includes an extension candidate whose phrase savings are positive relative to an already-created child snapshot but insufficient to pay the child lineage overhead relative to the real parent. The correct outcome is no extension. A separate extension test verifies existing phrase atomicity, parent/lineage propagation, total-cost reduction, snapshot round-trip, and a second extension round.

This validates the bounded extension-scoring path on synthetic fixtures; it does not make BAPL ready for OASST1 or production.

Cloud gate for the parent-aware extension implementation: [Run 52969404312](https://github.com/hkm665/ADGI-1.0/actions/runs/52969404312), tested code HEAD `07faa449f65461cfcdb35041a3de25b967e2bc61`, completed successfully with **169 tests passed**. It uploaded both `bapl-synthetic-full-mining-profile` (artifact ID `18331876414`) and `bapl-synthetic-memory-profile` (artifact ID `18331706776`). The extension-specific tests cover: charging parent/lineage overhead against the real parent snapshot; refusing a candidate whose savings cannot pay that overhead; treating existing phrases atomically; preserving phrase order and decoding; metadata round-trip; and sequential extension lineage.

The same run's full-mining synthetic profiles were: repetitive 16,649 B baseline → 1,935 B BAPL (14,714 B reduction, 2.614 s); periodic 12,545 B → 1,032 B (11,513 B reduction, 1.283 s); high-cardinality 30,985 B → 30,985 B (no change, 0.018 s). Four synthetic documents/256 lexical items only; these results do not imply an OASST1 compression rate. Candidate-discovery-only 6,000-token profiles used about 3.9–4.2 MB tracemalloc and 40–43 MB process RSS. The full miner still used a profiling-only 100,000,000 work-unit ceiling; the default 250,000 guard remains unchanged.





## 11. Exact candidate enumeration, safe gain bounds, and greedy oracle (2026-12-31)

### Correctness refinement

The suffix automaton's previous longest-representative-only output was sufficient to expose repeated substrings, but not sufficient to rank every candidate under the exact serialized-cost objective. A shorter suffix can have a better net gain when a longer representative contains an already-selected phrase token. The exact miner now lazily enumerates every repeated length in each suffix-automaton state's interval `(link.length, state.length]`. Enumeration remains lazy (no quadratic candidate list is materialized), while the work guard accounts for every yielded candidate. The randomized multi-document oracle was strengthened to compare the complete set of repeated substrings against brute-force enumeration.

A separate brute-force greedy oracle now enumerates all substrings on a compact corpus with a long repeated prefix and a shorter suffix, then independently applies exact full-corpus serialization cost. The production miner's selected phrase order is compared against that oracle. This specifically guards against choosing a long concatenated phrase when two shorter candidates have better combined marginal value.

### Safe pruning refinement

A first pruning idea based only on occurrences in the current lexical-span sequence could undercount actual byte-level matches inside longer lexical spans: the encoder is longest-match over raw bytes and can match a phrase inside a larger word. That bound was therefore replaced.

The current candidate gain upper bound:
1. Counts non-overlapping raw-byte occurrences in every original document, including embedded occurrences inside longer lexical spans.
2. Encodes the candidate in isolation with the current tokenizer; a longer contextual match crossing either boundary can only reduce actual marginal savings, so isolated token count is an upper bound.
3. Computes optimistic stream savings minus the exact metadata-size delta.
4. Skips a candidate only if this upper bound cannot beat the best exact gain already found (including deterministic phrase-byte tie-breaks).

An adversarial test constructs a 1,000-byte phrase that occurs both as a standalone lexical span and inside 1,000 longer word spans. It verifies that the pruning bound counts the embedded byte matches and does not incorrectly reject a genuinely beneficial candidate. Pruned and unpruned greedy results are also compared across multiple deterministic English/Chinese/punctuation corpora.

### Cloud validation

- [Run 52968748440](https://github.com/hkm665/ADGI-1.0/actions/runs/52968748440): success, 166 tests passed; exact tested HEAD `beb9b11a0caabb57647a51b5f4c2ac4fc4cd0f89`.
- Full-mining artifact `bapl-synthetic-full-mining-profile`, ID `18331971202`; three JSON files downloaded and parsed.
- Each scenario: 256 lexical items, four documents, at most four selected phrases; fixed-width uint64 stream + canonical metadata objective:

| Scenario | Baseline total | BAPL total | Reduction | Phrases | Time | tracemalloc peak | Process peak RSS |
|---|---:|---:|---:|---:|---:|---:|---:|
| high-cardinality | 30,985 B | 30,985 B | 0 B | 0 | 0.015262 s | 307,908 B | 32,407,552 B |
| periodic | 12,545 B | 1,032 B | 11,513 B | 4 | 1.792216 s | 572,586 B | 33,243,136 B |
| repetitive | 16,649 B | 1,935 B | 14,714 B | 3 | 3.525151 s | 771,197 B | 33,333,248 B |

Compared with the pre-branch-bound all-length profile (periodic 4.64 s; repetitive 11.86 s), this run is about 2.6x and 3.4x faster respectively on the same small synthetic scenarios, while preserving exact greedy output against the unpruned/brute-force oracles. It remains too slow to scale from this tiny benchmark to OASST1. The profile-only work budget remains 100,000,000; the default work guard remains 250,000. The phrase-discovery unit test now supplies an explicit 5,000,000 budget for this exact all-length path rather than silently relaxing the default.

The all-length candidate stream can still have quadratic output/work on highly repetitive sequences even though it uses O(number of automaton states) working memory. This is an explicit scale limitation, not a linear-time claim. Before any OASST1 fitting, continue optimizing the exact scorer and profile at larger synthetic sizes; separately complete full parent-dictionary/lineage accounting for `extend()`. No OASST1 fitting/held-out comparison, model training, sampler change, or weight update occurred. Production eligibility remains `NOT_APPROVED`.

## 11. Exact greedy candidate completeness and safe pruning (2026-12-31)

A further correctness review found that returning only the longest representative from each suffix-automaton end-position class was insufficient for exact greedy description-length ranking. A shorter suffix can have a better marginal cost after a previously selected phrase is represented by one token. The miner now lazily enumerates every substring length in each repeated SAM state's interval `(link.length, state.length]` during exact `train()` mining. The candidate-discovery-only profiler retains the O(states) longest-representative mode; full mining uses the all-length lazy iterator, keeping state/descriptor memory bounded while candidate evaluation work can still be quadratic and is controlled by the explicit work budget.

The exact scorer also has an optimistic candidate-gain upper bound: it counts non-overlapping raw-byte matches (including matches inside larger lexical spans), uses isolated current-tokenizer encoding as an upper bound on possible stream savings, and subtracts the exact canonical metadata delta. Candidates whose upper bound cannot beat the current best exact gain are skipped; promising candidates still undergo full document re-encoding. A pruning-on/pruning-off differential test checks that pruning does not change greedy selections on five small multilingual/adversarial corpora.

New correctness gates:
- 120 deterministic random multi-document inputs now compare the full repeated-substring set from the SAM interval iterator against an independent brute-force substring-count oracle, rather than merely checking that each repeated substring has a longer representative.
- A separate brute-force greedy oracle compares the exact selected phrase sequence on an adversarial corpus where a shorter suffix is more profitable than the longer representative containing a previously selected phrase.
- The earlier expensive-extension counterexample continues to verify that a long candidate containing an existing phrase is rejected when its actual token-ID savings cannot pay its metadata increment.

Cloud validation: [Run 52968748440](https://github.com/hkm665/ADGI-1.0/actions/runs/52968748440), exact tested HEAD `beb9b11a0caabb57647a51b5f4c2ac4fc4cd0f89`, success; **166 tests passed**. Artifacts: `bapl-synthetic-full-mining-profile` ID `18331971202`; `bapl-synthetic-memory-profile` ID `18331886520`.

Updated fixed-width uint64 full-mining profile (four documents, 256 lexical items, at most four phrases; 100,000,000 work-unit profile budget):

| Scenario | Baseline total | BAPL total | Cost reduction | Phrases | Full-miner elapsed | tracemalloc peak | Process peak RSS |
|---|---:|---:|---:|---:|---:|---:|---:|
| repetitive | 16,649 B | 1,935 B | 14,714 B | 3 | 3.525151 s | 771,197 B | 33,333,248 B |
| high-cardinality | 30,985 B | 30,985 B | 0 B | 0 | 0.015262 s | 307,908 B | 32,407,552 B |
| periodic | 12,545 B | 1,032 B | 11,513 B | 4 | 1.792216 s | 572,586 B | 33,243,136 B |

These remain intentionally repetitive synthetic micro-corpora, not OASST1 or held-out natural-language results. The exact all-length miner is materially slower than the earlier longest-representative-only prototype. The 100,000,000-unit ceiling is profiling-only. The default `max_mining_work=250,000` is unchanged; the mixed English/Chinese phrase-discovery unit test now explicitly uses a 5,000,000-unit synthetic budget, which is itself evidence that the default guard is not yet sufficient for this small repetitive fixture. Do not raise the default to mask this. Candidate-pruning efficiency and realistic scaling remain unresolved.

The `extend()` path now uses the existing dictionary as its true baseline and charges parent/lineage metadata in the first proposed child snapshot. It has dedicated regression coverage, including a no-growth outcome when lineage overhead exceeds the stream savings. Neither `train()` nor `extend()` is approved for OASST1 fitting. No OASST1 held-out comparison, model training, sampler change, or weight update has occurred; production eligibility remains `NOT_APPROVED`.

### Extension scoring cloud gate

[Run 52969378989](https://github.com/hkm665/ADGI-1.0/actions/runs/52969378989) completed successfully on exact HEAD `041b075fc11daceac813294f98c065a19db10fc5`; **168 tests passed**. Artifacts: `bapl-synthetic-memory-profile` ID `18331069347` and `bapl-synthetic-full-mining-profile` ID `18330898499`. The extension regression proves the first proposed child must pay both phrase metadata and parent/lineage snapshot overhead relative to the actual base tokenizer; the multi-extension test confirms the next extension uses the prior child fingerprint and preserves existing phrase IDs. This is synthetic CI evidence only.


### Incremental affected-document scoring: final 169-test gate

The exact scorer now caches each document's current uint64 token-stream byte cost. For a candidate phrase it identifies every raw document containing that phrase (including matches inside longer lexical spans), re-encodes only those affected documents under the proposed tokenizer, and combines their exact stream-byte delta with the exact canonical metadata delta. Documents without the candidate byte string cannot change under longest-match encoding and are left untouched. A safe upper bound is also used for branch-and-bound against the best exact gain found so far; ties preserve deterministic byte-lexicographic ordering. A separate brute-force greedy oracle still re-encodes the full corpus for every candidate and checks the selected phrase sequence.

Additional extension regression: a 1,001-byte candidate that extends an existing 1,000-byte phrase and saves only one current token per occurrence is rejected; no new snapshot is created. Existing parent IDs and decode meanings remain unchanged.

Final cloud gate: [Run 52969404312](https://github.com/hkm665/ADGI-1.0/actions/runs/52969404312), exact tested HEAD `07faa449f65461cfcdb35041a3de25b967e2bc61`, success; **169 tests passed**. Artifact `bapl-synthetic-full-mining-profile` ID `18331876414` was downloaded and all JSON records parsed.

| Scenario (256 lexical items) | Baseline total | BAPL total | Reduction | Phrases | Elapsed | tracemalloc peak | Process peak RSS |
|---|---:|---:|---:|---:|---:|---:|---:|
| repetitive | 16,649 B | 1,935 B | 14,714 B | 3 | 2.614474 s | 776,769 B | 33,771,520 B |
| high-cardinality | 30,985 B | 30,985 B | 0 B | 0 | 0.018312 s | 312,612 B | 32,522,240 B |
| periodic | 12,545 B | 1,032 B | 11,513 B | 4 | 1.282775 s | 577,998 B | 33,378,304 B |

This is one synthetic smoke-profile run, not a controlled repeated benchmark. Repeated-pattern cases still take seconds at only 256 lexical items. The 100,000,000-unit profile ceiling remains synthetic-only; the default 250,000 work guard is unchanged. These measurements do not establish OASST1 feasibility or superiority over byte-BPE. The next gate is sparse-document scaling and a larger adversarial runtime/RSS profile. No OASST1 fitting/held-out comparison, model training, sampler change, or weight update was performed; production eligibility remains `NOT_APPROVED`.

## 12. Extension cost profiles and pre-KMP safe pruning (2026-12-31)

The safe optimistic gain bound is now evaluated before KMP occurrence-position scans. This avoids paying exact-position work for candidates whose best possible serialized gain cannot beat the current best candidate. The bound remains conservative: it uses raw-byte occurrence counts, isolated current-tokenizer encoding, and the exact metadata delta; only candidates that survive are position-scanned and exactly re-encoded on affected documents. The existing pruning-on/off greedy differential tests remain part of the cloud gate.

Extension now has two dedicated synthetic cloud profiles in addition to its unit regressions. [Run 52969770005](https://github.com/hkm665/ADGI-1.0/actions/runs/52969770005), exact tested HEAD `466da1a75f1693c1edf97bcb5d50dda343abbd09`, completed successfully with **169 tests passed**. Artifacts: `bapl-synthetic-extension-cost-profile` ID `18332605102`, `bapl-synthetic-full-mining-profile` ID `18330544756`, and `bapl-synthetic-memory-profile` ID `18331272778`.

Extension accounting profiles:

| Scenario | Parent total | Candidate child total | Actual result total | New phrases | Result | Elapsed |
|---|---:|---:|---:|---:|---|---:|
| lineage overhead blocks growth | 417 B | 465 B | 417 B | 0 | returns parent; no cost regression | 0.000927 s |
| parent dictionary growth | 807 B | — | 607 B | 1 | appends phrase; net reduction 200 B | 0.002988 s |

The first case demonstrates that a phrase can reduce cost relative to a hypothetical child snapshot while still increasing total cost relative to the real parent once parent/lineage metadata is included. The extension correctly declines that growth. The second case verifies that an extension with an existing dictionary and lineage can add a genuinely beneficial phrase while preserving append-only IDs.

Updated exact full-mining profile under the fixed-width uint64 protocol (four documents, 256 lexical items, at most four phrases, 100,000,000 profile-only work budget):

| Scenario | Baseline total | BAPL total | Reduction | Phrases | Elapsed | tracemalloc peak | Process peak RSS |
|---|---:|---:|---:|---:|---:|---:|---:|
| repetitive | 16,649 B | 1,935 B | 14,714 B | 3 | 1.700316 s | 776,361 B | 33,452,032 B |
| high-cardinality | 30,985 B | 30,985 B | 0 B | 0 | 0.014670 s | 312,612 B | 32,489,472 B |
| periodic | 12,545 B | 1,032 B | 11,513 B | 4 | 0.795481 s | 577,590 B | 33,202,176 B |

These values remain synthetic and intentionally repetitive. The full-miner profile still uses a 100,000,000-unit ceiling; the default 250,000 guard is unchanged. The small multilingual unit fixture uses a 5,000,000-unit test budget. No large-corpus scalability or OASST1 readiness is established. Cross-run wall-clock values are runner-dependent; the pruning-order change is a structural reduction in unnecessary KMP work, not a claimed universal speedup.

No OASST1 BAPL fitting/held-out comparison, model training, sampler modification, or weight update has occurred. Production eligibility remains `NOT_APPROVED`.


## Matched-vocabulary byte-BPE comparison protocol (2026-12-31)

A deterministic synthetic held-out comparison has been added in `scripts/compare_bapl_byte_bpe_matched_vocab.py` and wired into the cloud workflow. This uses the repository's actual `ByteBPETokenizer` implementation, not an external or hand-written proxy.

Frozen protocol:
- Both tokenizers train on exactly the same four training documents and are evaluated on a separately generated held-out set. The held-out set is never passed to either trainer.
- BAPL is trained first with at most four new phrase entries. Byte-BPE is then trained on the same training documents to the exact vocabulary size BAPL actually reached; the result explicitly records and gates `matched_vocabulary=true`. This avoids claiming a fair comparison if the baseline cannot reach the same vocabulary size under its minimum-frequency rule.
- Both token streams are costed at eight bytes per token ID (uint64), and the complete canonical UTF-8 metadata snapshot is included. Reports include train and held-out token counts, token-stream bytes, metadata bytes, total serialized bytes, training elapsed time, and Python tracemalloc peak.
- Four scenarios are included: repetitive, periodic, high-cardinality, and mixed Chinese/English. The first three connect to existing BAPL synthetic stress fixtures; the multilingual case probes the current segmentation policy.
- This is a tokenizer-only synthetic comparison. It does not claim matched compute, matched training time, model quality, natural-language generalization, or OASST1 performance. Wall-clock and Python allocation measurements are runner-specific.

Cloud validation completed: [Run 52970619330](https://github.com/hkm665/ADGI-1.0/actions/runs/52970619330), exact tested HEAD `ccbf458edabd5094d1fdd18051af128166225f51`, success; **171 tests passed**. All four matched-vocabulary comparison records passed the schema and exact vocabulary assertions. Artifact `bapl-byte-bpe-matched-vocabulary-profile` ID `18330674595`; full-mining artifact ID `18331682420`; extension-cost artifact ID `18331867197`; memory artifact ID `18331702269`.

### Matched-vocabulary results (256 lexical items, four training docs and four separate held-out docs)

All rows have exactly matched vocabulary size. Total cost is uint64 token stream plus complete canonical metadata snapshot.

| Scenario | Vocab | Train total BAPL | Train total byte-BPE | Held-out total BAPL | Held-out total byte-BPE | Held-out BAPL − BPE | BAPL train time | BPE train time |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| repetitive | 263 | 1,935 B | 10,379 B | 12,007 B | 10,379 B | +1,628 B (BAPL worse) | 8.768 s | 0.021 s |
| periodic | 264 | 1,032 B | 8,748 B | 1,128 B | 8,788 B | −7,660 B (BAPL better) | 2.598 s | 0.019 s |
| high-cardinality | 260 | 41,225 B | 41,070 B | 45,321 B | 45,166 B | +155 B (BAPL worse) | 0.038 s | 0.0003 s |
| mixed multilingual | 261 | 893 B | 23,414 B | 6,781 B | 23,414 B | −16,633 B (BAPL better) | 14.099 s | 0.016 s |

### Interpretation and limitations

1. **BAPL is not uniformly better.** It loses on the rotated repetitive held-out fixture by 1,628 bytes and loses by 155 bytes on high-cardinality data, where neither tokenizer learns a useful merge/phrase and BAPL's metadata schema is larger.
2. **BAPL can be much better when repeated structure transfers.** It wins on periodic and mixed multilingual held-out fixtures. These are highly structured synthetic data, not natural-language generalization evidence.
3. **Training cost is the major blocker.** On these tiny 256-item fixtures, BAPL took 2.6–14.1 seconds versus 0.0003–0.021 seconds for byte-BPE. BAPL's measured Python allocation peaks were also higher (about 0.3–0.9 MB vs 0.03–0.06 MB). This is not a fair compute-matched comparison; it is a same-data, same-vocabulary compression/fit-cost diagnostic.
4. **The train/held-out gap is material.** Repetitive BAPL shrinks its training corpus to 1,935 B but held-out cost rises above byte-BPE. Candidate selection is vulnerable to pattern memorization; held-out scoring or a regularized objective must be explored before using it as a general tokenizer learner.
5. **High-cardinality behavior is safe but not beneficial.** Both remain byte fallback at vocab 260; BAPL metadata overhead makes its serialized snapshot 155 B larger.

### Sparse-document scaling gate

The 1,024-document / 4,096-item sparse synthetic case completed within the unchanged 100,000,000 work-unit ceiling: 23 candidate descriptors, 20 exact candidate evaluations, only 40 document re-encodes, maximum two affected documents per candidate, 0.401 s elapsed, 4.78 MB tracemalloc peak, and 43.02 MB process peak RSS. It selected one phrase and reduced the defined total cost by 304 B. This is evidence that affected-document re-encoding is sparse on this constructed fixture; it does not establish large-corpus scaling.

The workflow now completes the sparse-docs gate rather than expecting an artificial work-budget failure. An earlier run failed because its assertion still expected the old failure status after the sparse token generator had been corrected; the current green run verifies the completed outcome and bounded affected-document re-encoding.

The paired 4,096-item `shared-prefix-adversarial` fixture is intentionally not expected to complete: it reached the 10,000,000 work-unit guard after 9.338 s, with 96 candidate descriptors, 80 exact candidate evaluations, 320 affected-document re-encodes, 10.52 MB tracemalloc peak, and 59.08 MB process peak RSS. The profile emits a structured `work_budget_exceeded` record; this is a resource-limit finding, not a green full-fit result.

**Decision:** keep BAPL as a research candidate, not a default tokenizer. The next gate should add multiple independent train/held-out splits and broader realistic distributions, measure the train/held-out gap, and reduce fitting time by orders of magnitude. Do not fit OASST1 or train the model until the synthetic generalization and compute-efficiency gates are stronger. No OASST1 fitting, model training, sampler modification, or weight update was performed; production eligibility remains `NOT_APPROVED`.

### Three-seed matched-vocabulary rerun (12 profiles; 2026-12-31)

A follow-up cloud run executed three deterministic seeds (0, 1, 2) for all four scenarios, with the same 256-item train/held-out design and exact vocabulary matching. The comparison step itself completed successfully and uploaded all 12 JSON records (artifact `bapl-byte-bpe-matched-vocabulary-profile`, ID `18331224414` from Run 52971959822). The enclosing workflow later failed in the downstream tokenizer unit-test step; therefore the comparison results below are valid for that completed step, but the workflow as a whole is not green.

| Scenario | Held-out total-cost delta BAPL − byte-BPE (seed 0 / 1 / 2) | Mean delta | Direction |
|---|---:|---:|---|
| repetitive | +1,628 / +1,628 / +1,628 B | +1,628 B | BAPL worse in all three |
| periodic | −7,660 / −7,933 / −7,837 B | −7,810 B | BAPL better in all three |
| high-cardinality | +155 / +155 / +155 B | +155 B | BAPL worse in all three |
| mixed multilingual | −16,633 / −16,665 / −16,634 B | −16,644 B | BAPL better in all three |

The seeds are deterministic fixture transformations, not independent samples from a realistic corpus distribution. In particular, repetitive and high-cardinality outputs are identical across seeds, and periodic/multilingual variation is modest. This establishes direction consistency across the implemented fixtures only, not statistical robustness or generalization.

BAPL fit time remains much higher in every case. The latest exact tested run measured: repetitive 6.904–7.084 s vs byte-BPE 0.0145–0.0148 s; periodic 2.037–2.147 s vs 0.0103–0.0127 s; high-cardinality 0.0513–0.0514 s vs 0.00025–0.00027 s; mixed multilingual 10.818–11.067 s vs 0.0105–0.0109 s. Python tracemalloc peaks were also higher for BAPL (about 0.325–0.923 MB across scenarios) than byte-BPE (about 0.050–0.058 MB). These are runner-specific microbenchmarks, not compute-matched training results.

### Follow-up correctness gate

The first follow-up workflow exposed three test/implementation mismatches: (1) a duplicate-candidate counter assertion expected a positive count even though the implementation did not retain that optimization; (2) an incremental substring test expected a 100-byte substring to win even though exact re-encoding showed the profitable candidate includes a trailing space; and (3) an embedded-match test expected `abcx` although the exact greedy optimum on the old fixture was `abcxyz`. The duplicate-candidate optimization was removed because its extra set bookkeeping did not provide a demonstrated benefit; its unsupported counter assertion was removed. The two remaining fixtures were aligned with the exact greedy optimum and actual longest-match behavior.

**Correctness gate passed:** [cloud workflow Run 52971959822](https://github.com/hkm665/ADGI-1.0/actions/runs/52971959822), exact tested HEAD `0bcb5b392a79f39796d6021af5aa622cf41612e5`, success; compile, all profiling/comparison stages, and **173 tests passed**. The 12 matched-vocabulary JSON records were downloaded and parsed from artifact `18331224414`; full-mining artifact `18332816322`; sparse/adversarial artifact `18332751805`; extension-cost artifact `18331893228`; memory artifact `18332882407`.

**Updated decision:** the compression direction is consistent across these constructed seed variants, but the fixture seeds are not independent evidence and fitting cost remains prohibitive. BAPL stays research-only. Do not promote, fit OASST1, or integrate into default training. The next research gate is to broaden held-out data with genuinely independent distributions and reduce candidate-scoring cost substantially. No OASST1 fitting, model training, sampler modification, or weight update was performed; production eligibility remains `NOT_APPROVED`.


### Sparse-document and adversarial scaling profile (2026-12-31)

The final green cloud workflow also ran separate sparse and adversarial profiles. Artifacts from [Run 52971738452](https://github.com/hkm665/ADGI-1.0/actions/runs/52971738452): sparse/adversarial scale profile ID `18331229741`; full-mining profile ID `18332667713`. Both archives were downloaded and all JSON records parsed.

**Sparse 4,096-item case:** 1,024 documents, only two containing the repeated phrase. The miner completed in 0.406 s using 530,043 deterministic work units. It performed 20 exact candidate evaluations, re-encoded 40 document instances total, and touched at most 2 documents for any candidate; only 920 UTF-8 document bytes were re-encoded. Peak tracemalloc was 4.77 MB and process peak RSS 42.9 MB. This is direct evidence that the affected-document index avoids rescanning all 1,024 documents for every candidate on this constructed sparse fixture.

**Larger sparse scaling cases:**

| Scenario | Documents | Lexical spans | Work units | Elapsed | Peak RSS | Result |
|---|---:|---:|---:|---:|---:|---|
| sparse-repetitive | 128 | 896 | 83,834 | 0.073 s | 33.2 MB | 1 phrase |
| sparse-repetitive | 512 | 3,584 | 347,610 | 0.293 s | 37.2 MB | 1 phrase |
| sparse-repetitive | 2,048 | 14,336 | 1,446,746 | 1.202 s | 54.6 MB | 1 phrase |
| sparse-unique | 2,048 | 14,336 | 792,597 | 0.816 s | 54.6 MB | 0 phrases |
| overlap-adversarial | 1 | 511 | 1,942,477 | 2.957 s | 34.1 MB | 1 phrase |
| nested-prefix-adversarial | 512 | 512 | 412,160 | 0.805 s | 33.5 MB | 0 phrases |

**Shared-prefix adversarial stop:** the separate 4,096-item, four-document shared-prefix fixture reached its explicit 10,000,000 work-unit profile cap at 10,015,150 units in 9.407 s; tracemalloc peak 10.52 MB and process peak RSS 59.1 MB. This is an intentional resource-gate result captured as structured JSON, not a green claim of completion. It shows that dense/repeated prefix candidate sets remain a worst-case cost risk even though sparse multi-document inputs scale well. The 10,000,000 cap applies only to this adversarial profile; the normal miner default remains 250,000 work units and was not raised.

These synthetic profiles do not establish OASST1-scale feasibility. They isolate a useful distinction: many documents with sparse repeated phrases are handled efficiently, while concentrated shared-prefix candidate spaces can still hit a deterministic work guard. Before any real corpus fit, further work is required on candidate generation complexity and realistic distribution benchmarks. No OASST1 fit, held-out comparison, model training, sampler change, or weight update occurred; production eligibility remains `NOT_APPROVED`.


### Candidate-scoring hotspot and extension-cost profiles (2026-12-31)

The final green workflow [Run 52972513025](https://github.com/hkm665/ADGI-1.0/actions/runs/52972513025) completed with **173 tests passed**. It also uploaded and validated candidate-scoring hotspot artifact `bapl-candidate-scoring-hotspots` (ID `18331684052`) and extension-cost artifact `bapl-synthetic-extension-cost-profile` (ID `18331144820`); both archives were downloaded and parsed.

**Hotspot result:** exact affected-document encoding, not suffix-automaton construction, dominates these synthetic fits.

| Scenario | _mine_phrases cumulative | encode cumulative | per-document stream sizing | upper-bound helper | suffix automaton |
|---|---:|---:|---:|---:|---:|
| periodic | 1.075 s | 0.663 s | 0.579 s | 0.211 s | 0.002 s |
| repetitive | 3.280 s | 2.180 s | 2.226 s | 0.428 s | 0.003 s |

For repetitive data, 1,667 of 2,751 candidate descriptors were branch-bound pruned, but 1,078 exact candidates still triggered 4,148 document re-encodes. For periodic data, 1,275 of 1,725 descriptors were pruned; 444 exact candidates triggered 1,750 document re-encodes. The next optimization should therefore target exact re-encoding/tokenizer `encode()` cost while preserving exact longest-match decisions, not prematurely replace the suffix automaton.

**Extension accounting:**
- `parent-dictionary-growth`: parent total 807 B; proposed child total 607 B; one phrase appended; lineage length 1 → 2; accepted, net reduction 200 B.
- `lineage-overhead-blocks-growth`: parent total 417 B; proposed child total 465 B; no phrase appended; `extend()` returned the original parent snapshot. This confirms the first extension must pay the full parent-to-child lineage metadata cost.

These remain synthetic-only microprofiles. No OASST1 fit, held-out evaluation on real dialogue data, model training, sampler change, or weight update occurred. Production eligibility remains `NOT_APPROVED`.


### Candidate-scoring fast path: path-copied trie and exact metadata sizing (2026-12-31)

The scorer now builds a candidate trie by copying only the path to the newly appended phrase, leaving the base trie unchanged. Exact document token-stream sizing then runs against that candidate trie without constructing a complete tokenizer object for every candidate. Canonical metadata byte growth is computed from the exact serialized layout (including phrase hex bytes, commas, vocabulary-size digit-width transitions, parent fingerprint and lineage) and is regression-tested against actual canonical JSON serialization, including digit-boundary cases.

Cloud validation: [Run 52973147666](https://github.com/hkm665/ADGI-1.0/actions/runs/52973147666), **176 tests passed**. Candidate-scoring hotspot artifact `18331589622` was downloaded and parsed. Same cProfile harness versus the preceding implementation:

| Scenario | Prior _mine_phrases | Path-copy fast path | Change |
|---|---:|---:|---:|
| periodic | 1.075 s | 0.772 s | -28% |
| repetitive | 3.280 s | 2.195 s | -33% |

For repetitive data, exact candidate stream sizing fell from about 2.226 s to 1.208 s; full-tokenizer construction for every candidate was removed. The dominant remaining cost is still exact candidate-document tokenization and occurrence evaluation. This is a measured optimization, not a claim that BAPL is yet competitive with byte-BPE training throughput.

### Tokenizer-to-Embedding-to-Transformer integration gate (2026-12-31)

The synthetic from-scratch integration diagnostic now completes: [Run 52973813665](https://github.com/hkm665/ADGI-1.0/actions/runs/52973813665), artifact `tokenizer-embedding-transformer-experiment` ID `18333089287`.

- Native Transformer: 2 layers, width 64, 4 heads; 32 AdamW steps; one seed; 4 training and 4 validation examples.
- Both tokenizers started at the same vocabulary size (263); no pretrained weights were used.
- BAPL appended 2 tokens (vocab 265); byte-BPE appended 8 (vocab 271).
- Both paths preserved all old embedding rows, preserved tied embedding/output-head identity, expanded optimizer state, and produced finite nonzero gradients for new embedding rows (BAPL 6.55; byte-BPE 1.91).
- BAPL validation loss changed from 5.6066 to 6.2514 after the short initial training run (worsened); byte-BPE changed from 5.6162 to 3.7265 (improved). This tiny, one-seed, synthetic comparison is not evidence of general language-learning superiority. It does show that BAPL's appended rows can participate in training and optimizer updates.

This 2-layer model is an integration diagnostic only, not the required 12–16-layer language baseline. The result does not authorize OASST1 fitting or production training. No OASST1 data, pretrained weights, default training configuration, existing production tokenizer, sampler, or existing model weights were touched. Production eligibility remains `NOT_APPROVED`.

### Reconciliation: path-copy trie experiment was not retained (2026-12-31)

The path-copy trie experiment above is historical, not the current implementation. Its cProfile-instrumented cumulative times looked better, but a separate end-to-end full-mining profile did not reproduce that benefit: path-copy measured 1.733 s periodic / 6.354 s repetitive, while the prior no-copy candidate-phrase simulation measured 1.257 s / 4.468 s on its cloud run. The path-copy implementation was therefore reverted in commit `26a25737e36cd5281f2e0c1f7f3eddf06f37bac3`. Current tested code keeps the exact metadata-size formula and uses the existing trie plus a candidate-phrase longest-match check; it does not clone a candidate trie per candidate. Do not cite the cProfile path-copy reduction as an end-to-end speedup.

The no-copy implementation passed [Run 52973386363](https://github.com/hkm665/ADGI-1.0/actions/runs/52973386363), exact HEAD `841216597855e4da758d57953f0d4d80b8632729`, with 176 tests passed. A separate fast path for counting isolated candidate tokens without allocating token-ID lists was added afterward (commits `8e2217cacd26c30cba437644394e97b82e5144e8` and `5f5b0b1e50c84d15bbe90b1973bdfe4d3b14fbcf`) and remains pending cloud verification.


### Five-seed embedding replication: token-exposure imbalance (2026-12-31)

The five-seed cloud run [Run 52974048404](https://github.com/hkm665/ADGI-1.0/actions/runs/52974048404) completed successfully; all structural embedding-growth assertions passed in all five seeds. Its artifact contains five matched-initial-vocabulary comparisons.

However, the results exposed a major confound in the initial training comparison:

| Metric (same four raw training examples, 32 updates) | BAPL | Byte-BPE |
|---|---:|---:|
| Training target-token count per full-batch update | 12 | 128 |
| Validation target-token count | 135 | 157 |
| Mean validation loss before training | 5.599 | 5.601 |
| Mean validation loss after training | 6.137 | 3.538 |
| Seeds with lower validation loss after training | 0/5 | 5/5 |
| New token rows with valid nonzero gradients | 5/5 | 5/5 |

BAPL's training batch contains only 12 next-token targets versus 128 for byte-BPE, a 10.7x difference in supervised token positions per optimizer update. The BAPL validation loss increased in all five seeds; byte-BPE validation loss decreased in all five. This is a real warning about the current phrase segmentation on this tiny corpus, but it is **not a fair equal-token-budget comparison** and cannot establish that BAPL embeddings are intrinsically worse. The repeated training examples allow the miner to collapse much of each sentence into a few atomic phrase IDs, leaving too few positions for compositional next-token learning.

The next experiment therefore separates two questions:
1. Does BAPL's phrase-count/segmentation setting create excessively short token sequences and too few prediction targets?
2. When comparing different token granularities, what is the validation negative log-likelihood per raw UTF-8 byte (bits per byte), alongside raw target-token counts and optimizer steps?

The dedicated workflow has been expanded to 20 cases: five seeds × four BAPL phrase-count caps (1, 2, 4, 8), each paired with byte-BPE at the same initial vocabulary size. The script now records train/validation token counts and byte-normalized loss. The run is pending. This remains synthetic diagnostic evidence only; no default tokenizer or production model is changed.


### Phrase-count ablation: byte-normalized embedding learning (2026-12-31)

The 20-case cloud workflow [Run 52974466075](https://github.com/hkm665/ADGI-1.0/actions/runs/52974466075) completed successfully. Artifact tokenizer-embedding-transformer-experiment (ID 18332598848) contains five seeds at each BAPL phrase-count cap.

Mean validation bits-per-byte (lower is better):

| BAPL phrase-count cap | BAPL train targets | Byte-BPE train targets | BAPL validation BPB before → after | Byte-BPE validation BPB before → after | BAPL improved |
|---:|---:|---:|---:|---:|---:|
| 1 | 68 | 140 | 7.263 → 5.532 | 8.095 → 4.876 | 5/5 |
| 2 | 40 | 132 | 7.274 → 6.161 | 7.863 → 4.809 | 5/5 |
| 4 | 12 | 128 | 6.609 → 7.244 | 7.689 → 4.857 | 0/5 |
| 8 | 12 | 128 | 6.609 → 7.244 | 7.689 → 4.857 | 0/5 |

**Interpretation:**
- The strongest BAPL setting in this fixture is phrase-count cap 1. It learns (validation BPB improves in all five seeds), but remains behind byte-BPE after training (5.532 vs 4.876 BPB).
- Cap 2 learns more weakly and remains further behind (6.161 vs 4.809 BPB).
- Caps 4 and 8 collapse the training corpus to only 12 next-token targets per update; training BPB falls to about 0.076 while validation BPB worsens in all seeds. This is consistent with severe memorization/over-compression, not useful compositional learning.
- Caps 4 and 8 produce the same actual three-phrase vocabulary on this corpus, so the configured cap is not the same as the number of mined phrases.
- This is a small synthetic fixture with four training examples and 32 updates. BPB is a more appropriate cross-tokenizer metric than raw per-token loss, but these results are not a natural-language benchmark and do not prove generalization.

**Current research decision:** do not use phrase-count caps 4/8 for language-model training on this fixture. Keep cap 1 as the least-bad BAPL candidate for the next diagnostic, not as an approved default. The next required work is a more diverse but mining-budget-bounded corpus and a controlled phrase-length/granularity study; only then should we consider a larger model or OASST1. No default tokenizer, sampler, production training, or model weights were changed.

### Isolated-token upper-bound allocation removal (2026-12-31; profile steps complete)

The branch-and-bound helper now counts the candidate phrase's isolated tokenization directly from the current trie instead of calling `encode()` and allocating a temporary token-ID list. The bound remains exact in its isolated token count; only the optimistic corpus-occurrence bound is intentionally conservative. Regression tests compare the count against `len(encode(...))` across ASCII, Unicode, existing phrases, and empty input.

Cloud profile evidence from [Run 52974525262](https://github.com/hkm665/ADGI-1.0/actions/runs/52974525262), tested code ancestor `5f5b0b1e50c84d15bbe90b1973bdfe4d3b14fbcf`:
- repetitive full mining: 4.315 s (previous no-allocation-removal profile 5.727 s);
- periodic full mining: 1.181 s (previous 1.627 s);
- high-cardinality: 0.036 s;
- sparse 1,024-document case: 0.386 s;
- 4,096-item shared-prefix adversarial case still hits the 10,000,000 work-unit guard (11.97 s in this run).

The cProfile hotspot for `_candidate_gain_upper_bound` fell from about 0.553 s to 0.251 s in repetitive, and from 0.270 s to 0.123 s in periodic; `_token_count_with_tokenizer_bytes` accounts for the remaining portion without list allocation. The workflow's profile steps passed and uploaded artifacts, but the matched-vocabulary comparison and final unit-test step are still running at the time of this report update. Do not mark the overall workflow green until it completes.

### BAPL phrase-count × Transformer learning ablation (2026-12-31)

Cloud run [52974865799](https://github.com/hkm665/ADGI-1.0/actions/runs/52974865799) completed successfully at exact HEAD `19081b747515d43cad763ff9a454ce65431af941`; artifact `tokenizer-embedding-transformer-experiment` ID `18333503942` contains 20 configurations (5 seeds × BAPL phrase caps 1/2/4/8), each with both BAPL and byte-BPE models: 40 from-scratch model runs total. The experiment uses a synthetic corpus only (4 training and 4 validation examples), 2-layer width-64 Transformer, 32 AdamW steps, no pretrained weights. The training objective was normalized as summed next-token NLL per source UTF-8 byte; the reported validation metric is bits per source byte, so differing token counts do not directly determine the comparison.

| BAPL phrase cap | Mined BAPL phrases | Initial matched vocab | BAPL validation bits/byte (mean ± population SD) | Byte-BPE validation bits/byte (mean ± population SD) |
|---:|---:|---:|---:|---:|
| 1 | 1 | 261 | 5.5319 ± 0.1202 | 4.8757 ± 0.1045 |
| 2 | 2 | 262 | 6.1609 ± 0.0965 | 4.8090 ± 0.0489 |
| 4 | 3 | 263 | 7.2439 ± 0.2543 | 4.8572 ± 0.1502 |
| 8 | 3 | 263 | 7.2439 ± 0.2543 | 4.8572 ± 0.1502 |

On this micro-corpus, BAPL's validation bits/byte were worse than byte-BPE at every tested phrase cap; increasing the cap beyond 4 did not discover additional phrases. This is a useful negative diagnostic, not evidence about open-domain language learning: the corpus is tiny, the model is deliberately a 2-layer integration probe, and the phrase candidates are highly corpus-specific. It argues against treating “more/longer phrase IDs” as an automatic learning improvement. The next tokenizer-only gate should inspect phrase selection and held-out coverage/efficiency before any OASST1 fitting; do not tune the model or sampling to rescue this synthetic result.

The run verifies only the tokenizer-to-embedding growth integration and this controlled synthetic ablation. It does not authorize OASST1 model fitting, production training, sampler changes, or changes to production model weights. Production eligibility remains `NOT_APPROVED`.


### Interpretation note: byte-normalized objective and target-position exposure (2026-12-31)

The integration script now records the training objective as summed next-token NLL divided by source UTF-8 bytes, and reports validation bits per source byte. This makes the evaluation unit explicit, but it does **not** equalize the number of next-token prediction positions seen by the two tokenizers. For a fixed batch, dividing summed NLL by bytes rather than by token count is a constant scalar rescaling of the same token-loss sum; AdamW is largely invariant to uniform gradient rescaling (apart from epsilon and other scale-sensitive details). The rerun's results match the earlier mean-token-loss run to displayed precision, as expected. Do not describe this change as a fix for unequal token exposure.

The measured training target counts remain materially different: at phrase caps 1/2/4/8, BAPL sees 68/40/12/12 next-token targets per batch, while matched-vocabulary byte-BPE sees 140/132/128/128. Thus the BPB metric is comparable in units, but the learning diagnostic still compares different numbers of prediction events per fixed source-byte batch. Follow-up should explicitly separate equal-source-byte and equal-target-token budgets, report optimizer updates and total target positions, and preserve the tiny-corpus limitation. This does not alter the negative result: BAPL's final validation BPB remains worse than byte-BPE at all four caps in this synthetic probe.

No OASST1 fitting, sampler change, or production weight update is authorized by this diagnostic; production eligibility remains `NOT_APPROVED`.

### Latest BAPL cloud gate: 5-seed matched-vocabulary matrix (2026-12-31)

[Run 52975172963](https://github.com/hkm665/ADGI-1.0/actions/runs/52975172963) completed successfully on tested HEAD `24ca2d5518756bf0c5d6745246c13537d7726d40`: compile, all BAPL profile stages, 25 matched-vocabulary comparisons (5 synthetic scenarios × 5 deterministic seed transformations), and **177 tests passed**. The preceding Run 52974525262 completed all 25 comparisons but failed only because the workflow incorrectly asserted 30 output files; the loop contains five scenarios, so the artifact-count assertion was corrected to 25 in commit `24ca2d5518756bf0c5d6745246c13537d7726d40`. This was a workflow assertion error, not a tokenizer comparison failure.

Matched-vocabulary held-out total-cost delta (BAPL minus byte-BPE, bytes) was directionally consistent across all five seed transformations:

| Synthetic scenario | Held-out delta range | BAPL fit time | byte-BPE fit time |
|---|---:|---:|---:|
| Repetitive | +1,628 (all five) | 3.795–4.030 s | 0.0137–0.0161 s |
| Periodic | −7,933 to −7,660 | 1.050–1.091 s | 0.0104–0.0131 s |
| High-cardinality | +155 (all five) | 0.0420–0.0430 s | 0.000246–0.000266 s |
| Mixed multilingual | −16,665 to −16,633 | 6.137–6.533 s | 0.00971–0.01070 s |
| Independent mixed | −6,012 to −4,973 | 8.455–11.907 s | 0.0237–0.0264 s |

BAPL is consistently better on periodic and both mixed fixtures, consistently worse on repetitive and high-cardinality fixtures. The five deterministic transformations are not statistically independent natural-language samples; this is evidence of scenario sensitivity, not a generalization claim. BAPL remains orders of magnitude slower to fit and has higher Python allocation peaks than byte-BPE.

Latest full-mining profile artifact `18334146468`: repetitive 3.889 s, periodic 1.087 s, high-cardinality 0.035 s; sparse 1,024-document / 4,096-item case 0.377 s with 20 exact evaluations, 40 document re-encodes and at most two affected documents per candidate. The 4,096-item shared-prefix adversarial fixture still reaches the 10,000,000 work-unit guard at 10.471 s, 10.52 MB tracemalloc peak and 59.06 MB process RSS. This guard remains in place; do not raise it to make the stress case appear successful.

Artifacts from Run 52975172963: matched-vocabulary matrix `18333527399` (25 JSON records); full mining `18334146468`; hotspot profile `18334681113`; sparse/adversarial scaling `18334177513`; extension-cost profile `18333737266`; memory profile `18333971829`.

This remains a tokenizer-only synthetic gate. No OASST1 fitting, model training, sampler changes or production weight updates occurred in this BAPL workflow. BAPL is not the default tokenizer; production eligibility remains `NOT_APPROVED`.

### Dense-overlap scaling extension (2026-12-31; profile stage complete)

The sparse/adversarial workflow was extended with 1,023- and 2,047-lexical-item single-document overlap fixtures. Artifact `18334392943` from Run 52975806255 shows:
- 255 lexical items: 0.312 s, 517,391 work units, completed.
- 511 lexical items: 1.474 s, 1,942,477 work units, completed.
- 1,023 lexical items: 4.044 s, 5,000,630 work units, explicit 5,000,000-unit budget exhausted.
- 2,047 lexical items: 3.815 s, 5,000,030 work units, explicit budget exhausted.

The sparse controls remain practical at larger aggregate size: 2,048 documents / 14,336 lexical items completed in 1.164 s for sparse-repetitive (1,446,746 work units) and 0.793 s for sparse-unique (792,597 work units). This separates the current bottleneck: dense within-document overlap/candidate enumeration and scoring are the problematic shape; document count alone is not. Work-unit guards were not raised. The overall Run 52975806255 was still running its matched-vocabulary comparison and unit-test stages when these scale measurements were added; do not mark that run green until those stages complete.


### Phrase lexical-unit length constraint (2026-12-31; implementation under CI validation)

The previous 20-case ablation showed that a phrase-count cap does not directly control phrase length or composition. A separate optional `max_phrase_units` constraint has therefore been added to `BoundaryAwarePhraseTokenizer.train/extend`. It bounds the number of reversible lexical units in the final joined phrase, rather than merely the number of source candidate spans. This distinction matters because joining adjacent spans can change segmentation at the phrase edge; a regression test caught the example `" 上下"`, whose standalone lexical segmentation has three units although it originated from a two-span candidate.

- Implementation: `adgi/open_growth_tokenizer.py`
- Regression test: `tests/test_open_growth_tokenizer.py::test_max_phrase_units_preserves_short_compositional_units`
- Experiment script: `scripts/experiment_tokenizer_embedding_transformer.py` records each mined phrase, UTF-8 length and lexical-unit count.
- CI: `.github/workflows/tokenizer-embedding-experiment.yml` now runs the tokenizer unit suite, then a 30-case sweep (5 seeds × phrase-unit limits 1, 2, 3, 4, 6, 8), fixed maximum phrase count 8, target-position-matched training and byte-normalized NLL/BPB.

A first implementation filtered on source candidate span count; the regression test exposed an edge-boundary mismatch. The implementation was corrected to measure the final joined phrase with the same reversible lexical segmentation used by mining. The corrected cloud run is [Run 52976055644](https://github.com/hkm665/ADGI-1.0/actions/runs/52976055644), pending at the time of this report update. Earlier failing runs are retained as regression evidence, not presented as passes.

No production tokenizer, default training configuration or model weights are changed. The new constraint is experimental and will only be considered further if the cloud regression suite and matched-budget learning ablation pass.

### Phrase-unit length × target-position-matched learning ablation (2026-12-31)

Cloud run [52976104835](https://github.com/hkm665/ADGI-1.0/actions/runs/52976104835) completed successfully at exact HEAD `1c47bdba6930dd2431f44beecd72ee65fc86f75d`; artifact `tokenizer-embedding-transformer-experiment` ID `18334491877` contains 30 configurations (5 seeds × maximum decoded lexical-unit lengths 1/2/3/4/6/8), with BAPL and matched-vocabulary byte-BPE for each (60 from-scratch model runs). The phrase-unit regression test passed in the same workflow. The corpus remains synthetic (4 training / 4 validation examples), with a 2-layer width-64 model and 32 base byte-BPE updates. BAPL optimizer updates are increased to approximately match total next-token target positions.

| Maximum phrase units | Mean mined phrases | BAPL validation BPB (mean ± SD) | Byte-BPE validation BPB (mean ± SD) | BAPL steps (mean) | BAPL / BPE total source-byte exposure |
|---:|---:|---:|---:|---:|---:|
| 1 | 8 | 4.2193 ± 0.0477 | 4.8342 ± 0.0955 | 42 | 1.31× |
| 2 | 8 | 5.6725 ± 0.1101 | 4.8342 ± 0.0955 | 70 | 2.19× |
| 3 | 8 | 7.8045 ± 0.4610 | 4.8342 ± 0.0955 | 133 | 4.16× |
| 4 | 6 | 8.4883 ± 1.2743 | 4.8141 ± 0.1126 | 186 | 5.81× |
| 6 | 4 | 10.8344 ± 0.5015 | 4.7439 ± 0.0884 | 248 | 7.75× |
| 8 | 3 | 10.7210 ± 1.1545 | 4.8572 ± 0.1502 | 342 | 10.69× |

Interpretation is deliberately narrow:
- The only positive row is the one-unit limit. Its mined units are mostly individual Han characters/punctuation (not multi-unit phrases); on this tiny fixture it improves validation BPB by about 12.7% versus matched-vocabulary byte-BPE.
- Limits of 2 or more are worse on validation, with a widening gap as BAPL steps and source-byte exposure grow. Training BPB falls toward zero while validation BPB rises, consistent with severe memorization/overfitting of the four-example training set.
- This is a target-position-matched, not source-byte-matched or compute-matched, comparison. BAPL's extra steps mean it sees 1.31× to 10.69× the source bytes of byte-BPE. The table therefore does not isolate phrase length from repeated-example exposure and optimizer-update count. The previous fixed-step phrase-count matrix remains a separate fixed-source-byte exposure probe.
- The current evidence supports testing atomic character-sized units separately from multi-unit phrase mining. It does not justify selecting a default tokenizer or claiming general language superiority.

The next controlled comparison should hold source-byte exposure / optimizer updates fixed while varying the same lexical-unit limits, then compare against the target-position-matched matrix above. Keep the tiny synthetic limitation explicit. No OASST1 fitting, sampler modification, production tokenizer replacement or production weight update is authorized; production eligibility remains `NOT_APPROVED`.

### Fixed-source-byte / fixed-update phrase-unit ablation (2026-12-31; completed)

Cloud run [52976877365](https://github.com/hkm665/ADGI-1.0/actions/runs/52976877365) completed successfully at HEAD `b6d26babc0793e76a5e38f48867c34a85691c506`; artifact `tokenizer-embedding-transformer-experiment` ID `18334666959` contains 60 configurations: 5 seeds × 6 phrase-unit caps (1/2/3/4/6/8) × 2 budget modes, with BAPL and matched-initial-vocabulary byte-BPE from-scratch models in every configuration. The phrase-length regression suite, compile step, experiment matrix and artifact upload all passed.

The comparison uses a 2-layer width-64 native Transformer, 32 base updates for byte-BPE, and four synthetic training plus four synthetic validation examples. No pretrained weights are used. The training objective is summed next-token NLL normalized by source UTF-8 bytes. In `fixed` mode, both tokenizers receive exactly 32 updates and exactly 4,608 source UTF-8 bytes per seed. In `target-matched` mode, BAPL updates are increased to approximately match next-token target positions; this deliberately increases its source-byte exposure and is not a compute- or byte-matched comparison.

**Fixed-update / fixed-source-byte result (primary controlled comparison):**

| Maximum decoded lexical units | Mean BAPL validation BPB (± SD) | Mean byte-BPE validation BPB (± SD) | BAPL wins / 5 seeds | Mean BAPL target positions vs BPE |
|---:|---:|---:|---:|---:|
| 1 | 4.3031 ± 0.0424 | 4.8342 ± 0.1068 | 5/5 | 2,688 vs 3,456 |
| 2 | 5.2941 ± 0.0782 | 4.8342 ± 0.1068 | 0/5 | 1,600 vs 3,456 |
| 3 | 6.1306 ± 0.2537 | 4.8342 ± 0.1068 | 0/5 | 832 vs 3,456 |
| 4 | 6.5029 ± 0.4276 | 4.8141 ± 0.1259 | 0/5 | 640 vs 3,712 |
| 6 | 7.3165 ± 0.2606 | 4.7439 ± 0.0988 | 0/5 | 512 vs 3,968 |
| 8 | 7.2439 ± 0.2844 | 4.8572 ± 0.1680 | 0/5 | 384 vs 4,096 |

Every fixed-mode pair has equal optimizer-update count and equal raw source-byte exposure. Cap 1 therefore gives a reproducible positive result on this fixture: BAPL is lower by 0.5311 BPB on average (about 11.0% relative to byte-BPE), winning all five seeds. Caps 2–8 lose in every seed. As the phrase cap increases, BAPL target positions fall sharply; this is direct evidence that longer merged units reduce the number of supervised next-token decisions under the same raw-text exposure.

**Target-position-matched companion matrix:**

| Maximum decoded lexical units | Mean BAPL validation BPB (± SD) | Mean byte-BPE validation BPB (± SD) | BAPL wins / 5 seeds | Mean BAPL updates | BAPL / BPE source-byte exposure |
|---:|---:|---:|---:|---:|---:|
| 1 | 4.2193 ± 0.0533 | 4.8342 ± 0.1068 | 5/5 | 42 | 1.31× |
| 2 | 5.6725 ± 0.1231 | 4.8342 ± 0.1068 | 0/5 | 70 | 2.19× |
| 3 | 7.8045 ± 0.5154 | 4.8342 ± 0.1068 | 0/5 | 133 | 4.16× |
| 4 | 8.4883 ± 1.4247 | 4.8141 ± 0.1259 | 0/5 | 186 | 5.81× |
| 6 | 10.8344 ± 0.5607 | 4.7439 ± 0.0988 | 0/5 | 248 | 7.75× |
| 8 | 10.7210 ± 1.2908 | 4.8572 ± 0.1680 | 0/5 | 342 | 10.69× |

The target-matched results reinforce the cap-1 observation but show severe validation degradation for longer phrases despite much greater repeated-example exposure. This is consistent with overfitting/memorization, not proof that the phrase tokenizer is universally inferior.

Inspection of mined phrases shows the control is acting on decoded lexical spans: cap 1 yields single Chinese characters/punctuation; cap 2 includes pairs such as `上下` and `判断`; cap 3 includes `上下文`; cap 6 includes `型根据上下文`; cap 8 includes `模型根据上下文`. Thus the observed degradation tracks loss of intermediate sequence positions as phrase length grows.

**Interpretation and decision:**
- The embedding-growth integration is structurally sound in all 60 configurations: old embedding rows remain bitwise unchanged, tied embedding/output-head identity is preserved, optimizer state expands, and newly added embedding rows receive finite nonzero gradients.
- On this tiny synthetic fixture, single-lexical-unit growth is a promising experimental condition. Multi-unit phrase merging is harmful under the tested setup.
- This does not establish natural-language generalization: the corpus is only four synthetic examples per split, and the model is a 2-layer width-64 integration diagnostic, not the 12–16-layer language baseline.
- Do not approve BAPL as the default tokenizer, do not change the production tokenizer or model weights, and do not claim an OASST1 result. Production eligibility remains `NOT_APPROVED`.
- Next research step: expand to a bounded, diverse natural-text corpus and retain a strict fixed-source-byte / fixed-update comparison. Also compare atomic-character growth against a byte fallback without multi-character phrase mining, and inspect token-boundary coverage and held-out BPB. Only after that should this branch be considered for a 12–16-layer baseline experiment.

### Candidate upper-bound tightness experiment (2026-12-31)

A corpus-wide O(1) upper bound (`floor(total_bytes / phrase_bytes)`) was tested while preserving exact candidate re-encoding and the bigram document index. It was mathematically safe but too loose: compared with the tighter per-document bound, repetitive scoring increased from 1,078 to 2,222 exact evaluations and from 4,148 to 8,724 document re-encodes; periodic increased from 444 to 985 exact evaluations and from 1,750 to 3,914 re-encodes. Deterministic work units approximately doubled (7.27M→13.46M repetitive; 2.48M→4.66M periodic). The wall-clock timings were also worse, but work counts are the more reliable evidence. The O(1) bound was reverted in commits `525ad9b0721d99d3dcd2400469e9b09ca1b56f64` and `adcdef425d36b2c0cf18a0d53545e250818d5277`; the current implementation uses the tighter per-document bound before exact embedded-byte scoring. The new source/test commits are awaiting their own cloud gate.


### Dual-budget phrase-unit ablation: fixed source-byte exposure vs target-position matching (2026-12-31)

The dual-budget cloud workflow completed successfully:
- Integration run [52977399781](https://github.com/hkm665/ADGI-1.0/actions/runs/52977399781), exact HEAD `76bcce21ae01d7250476ed3e1a7ccb9dcbe819fa`, artifact `18334897464`: 60 configurations (5 seeds × 6 lexical-unit limits × 2 budget modes), 120 from-scratch model runs.
- Pair-aware workflow [52977399728](https://github.com/hkm665/ADGI-1.0/actions/runs/52977399728): all profile/comparison stages passed and **178 tests passed**.
- Both tokenizer runs use matched initial vocabulary sizes, the same 2-layer width-64 Transformer, the same four synthetic train/validation examples per seed, and the same UTF-8-byte-normalized evaluation metric. The reported BPB numerator includes EOS next-token NLL; denominator is original UTF-8 text bytes.

Fixed-source-byte mode uses 32 optimizer updates for both tokenizers and 4,608 source UTF-8 bytes per run. Results (mean ± population SD over five initialization seeds):

| Maximum decoded lexical units | BAPL targets / batch | Byte-BPE targets / batch | BAPL validation BPB | Byte-BPE validation BPB | BAPL better in seeds |
|---:|---:|---:|---:|---:|---:|
| 1 | 84 | 108 | 4.3031 ± 0.0379 | 4.8342 ± 0.0955 | 5/5 |
| 2 | 50 | 108 | 5.2941 ± 0.0699 | 4.8342 ± 0.0955 | 0/5 |
| 3 | 26 | 108 | 6.1306 ± 0.2269 | 4.8342 ± 0.0955 | 0/5 |
| 4 | 20 | 116 | 6.5029 ± 0.3824 | 4.8141 ± 0.1126 | 0/5 |
| 6 | 16 | 124 | 7.3165 ± 0.2331 | 4.7439 ± 0.0884 | 0/5 |
| 8 | 12 | 128 | 7.2439 ± 0.2543 | 4.8572 ± 0.1502 | 0/5 |

The one-unit BAPL row is the only positive condition and remains positive under both budget modes: fixed-byte BPB 4.3031 vs 4.8342, and target-position-matched BPB 4.2193 vs 4.8342. The one-unit mined entries in this Chinese-only fixture are individual Han characters and punctuation (e.g. `上`, `下`, `模`, `。`), not multi-unit phrases. This is evidence for testing an open-growth character-sized lexicon, not evidence for longer phrase mining or multilingual word segmentation.

For limits of 2 or more, BAPL loses to byte-BPE even after target-position matching; training steps and source-byte exposure rise sharply while validation BPB worsens. This is consistent with the earlier overfitting signal. Fixed-byte mode holds updates and raw-byte exposure constant, but is not exact FLOPs matching: token sequence lengths and per-step compute differ. On the positive one-unit row, measured training time was 0.116 s for BAPL and 0.122 s for byte-BPE in this small CPU diagnostic; these timings are too small and hardware-specific to claim a throughput advantage.

Interpretation and gate:
- Retain the negative multi-unit phrase results; do not broaden the conclusion beyond the one-unit Chinese synthetic condition.
- The next tokenizer-only study, if continued, should compare open-growth single lexical units against a standard character/word baseline on a genuinely held-out multilingual corpus, with vocabulary/storage matched and byte/token/latency metrics. It must remain a separate, explicitly approved tokenizer-only audit; do not fit on OASST1 until that stage is authorized.
- No production tokenizer/default changes, OASST1 model fitting, sampler changes, or production weight updates occurred. Production eligibility remains `NOT_APPROVED`.

### Revalidation after pruning-bound optimization and scorer rollback (2026-12-31)

The 60-case fixed-byte / target-position-matched phrase-unit matrix was rerun after the O(1) aggregate-source-byte optimistic pruning bound was introduced. [Run 52977509159](https://github.com/hkm665/ADGI-1.0/actions/runs/52977509159) completed successfully; artifact `18335121939` contains all 60 configurations. The reported BPB means, seed variation and target-position counts match the earlier matrix to the displayed precision, so the aggregate-byte upper-bound optimization did not alter the selected phrase snapshots or learning results.

The paired full validation [Run 52977509078](https://github.com/hkm665/ADGI-1.0/actions/runs/52977509078) also completed successfully at tested HEAD `dddff1eaf3b597027a701af1b6cb4893ebebfe92`: **178 tests passed**.

The current branch retains an exact token-boundary-index candidate-scoring path. It builds per-document greedy-token boundary indexes, filters candidate documents with a no-false-negative byte/bigram index, and rescans only candidate-containing regions with raw-byte matching plus the boundary index. When a selected phrase changes tokenization, only those local regions are retokenized; stats separately record candidate-document boundary scans, bytes searched and bytes retokenized. Full-document candidate re-encodes remain zero. Regression coverage compares the boundary-index result with the full longest-match reference implementation, checks in-word matches and existing phrase interactions, and verifies the candidate-document filter against the unfiltered KMP oracle. Intermediate commits did fail due stale helper references and mismatched expectations; the current exact path is retained only after these regressions were restored and cloud tests passed. This is a local-scoring optimization, not proof that the complete miner scales linearly: dense overlap still reaches the explicit work guard.

No OASST1 fitting, formal pretraining, sampler modification, production tokenizer replacement or production weight update occurred. Production eligibility remains `NOT_APPROVED`.


### OASST1 pilot authorization guard (2026-12-31)

A branch-push-triggered OASST1 tokenizer/embedding pilot workflow was detected. Run [52978077596](https://github.com/hkm665/ADGI-1.0/actions/runs/52978077596) stopped at the tokenizer regression step; the pinned archive download, subset preparation and model experiment steps were all skipped. No OASST1 archive was downloaded by this run and no OASST1 fitting/model update occurred.

To prevent an unapproved future run, `.github/workflows/oasst1-tokenizer-embedding-pilot.yml` no longer runs on branch pushes. It is now manual-dispatch only and the job requires the explicit boolean input `run_oasst1_pilot=true`. This workflow has **not** been dispatched with that input. No OASST1 pilot is authorized until the user explicitly approves it. Production eligibility remains `NOT_APPROVED`.


### Correction: three push-triggered OASST1 pilot runs accessed data (2026-12-31)

A broader Actions history review found **three** pre-gate push-triggered pilot runs that downloaded the pinned OASST1 archive and prepared a bounded bilingual subset:
- [52978128274](https://github.com/hkm665/ADGI-1.0/actions/runs/52978128274), commit `0dfe15f04138cbf615606c063b0e51423d159756`
- [52978149595](https://github.com/hkm665/ADGI-1.0/actions/runs/52978149595), commit `b76c4be8a5f58cd2bb9df7621b2b2af5a9abfa1e`
- [52978189488](https://github.com/hkm665/ADGI-1.0/actions/runs/52978189488), commit `79d0507124db1499b5ca1de55559c70b04593ef2`

Each run passed the tokenizer regression gate, downloaded and SHA-256-verified the pinned archive, prepared the bounded 96-tree English/Chinese subset, then invoked the OASST1 BAPL experiment exactly once. Each invocation failed at the same explicit `max_mining_work=1,000,000` guard inside `_candidate_occurrences`, called from `BoundaryAwarePhraseTokenizer.train()`. No run completed BAPL tokenizer construction; the failure occurred before byte-BPE construction, Transformer construction, forward/backward, or optimizer steps. Therefore the three runs did perform unauthorized OASST1 data access, subset preparation and an attempted tokenizer fit, but **did not produce a tokenizer snapshot or train/update model weights**.

For completeness, two other push-triggered runs, [52978013595](https://github.com/hkm665/ADGI-1.0/actions/runs/52978013595) and [52978077596](https://github.com/hkm665/ADGI-1.0/actions/runs/52978077596), stopped at the tokenizer regression step before downloading OASST1. All five pilot runs failed; all three runs that reached the data stage have empty artifact lists. No pilot result artifact was uploaded, and no generated subset was committed to the repository. The downloaded archive and subset were held only in each temporary GitHub Actions runner workspace.

The push trigger has since been removed in commit `e4baeb41286d70348a10095eabebe8a833212bb9`. The workflow is now manual-dispatch only and requires `run_oasst1_pilot=true`; it has not been dispatched under that gate. Do not raise the mining budget or retry. No further OASST1 access, tokenizer fitting, model training, or weight updates are authorized without explicit user approval. This correction supersedes the narrower preceding notes.

### Atomic lexical-unit tokenizer-only comparison against byte fallback (2026-12-31)

Cloud run [52978491743](https://github.com/hkm665/ADGI-1.0/actions/runs/52978491743) completed successfully at the experiment branch revision containing the atomic-unit comparison; artifact `bapl-atomic-unit-byte-fallback-profile` ID `18335154435` contains 10 cases (5 seeds × 2 independent synthetic scenarios). The paired workflow completed with **179 tests passed**. The comparison is tokenizer-only: BAPL is constrained to one decoded lexical unit per added phrase, byte-BPE is matched to BAPL vocabulary size, and a pure byte-fallback baseline uses the 260-entry base byte vocabulary with zero merges. All three tokenizers are checked for exact round-trip reconstruction. No Transformer, optimizer or model weights are involved.

| Synthetic held-out scenario | BAPL total serialized bytes | Matched byte-BPE | Pure byte fallback | BAPL cost reduction vs matched BPE | BAPL cost reduction vs byte fallback |
|---|---:|---:|---:|---:|---:|
| independent-mixed | 12,466 | 14,667 | 16,147 | 15.0% | 22.8% |
| mixed-multilingual | 15,222 | 20,945 | 23,918 | 27.3% | 36.4% |

The total includes fixed-width uint64 token streams plus serialized tokenizer metadata. Mean held-out token counts were 1,501 vs 1,806 vs 2,001 (independent-mixed), and 1,852 vs 2,591 vs 2,972 (mixed-multilingual), for BAPL / matched byte-BPE / byte fallback respectively. Representative mined single units include English words such as `representation`, `Transformer`, `generalization`, `capacity`, and individual Han characters such as `上`, `下`, `习`, `可`, `因`, `型`. The selection follows the lossless lexical segmentation; it does not impose language-specific semantic ID partitions.

The cost reduction comes with a serious fitting-time tradeoff:
- independent-mixed: BAPL mean fit time 0.604 s, matched byte-BPE 0.052 s, byte fallback 0.0002 s; BAPL tracemalloc peak about 0.63 MB.
- mixed-multilingual: BAPL mean fit time 16.949 s, matched byte-BPE 0.082 s, byte fallback 0.0003 s; BAPL tracemalloc peak about 0.84 MB.
- The repeated mixed-multilingual pattern therefore takes roughly 208× the byte-BPE fitting time despite only 256 lexical items. This is a synthetic dense-overlap stress signal, not a production throughput measurement, but it confirms candidate mining—not encoding/decoding—is the next major engineering constraint.

Interpretation: one-unit BAPL has a promising serialized-cost signal on these two synthetic distributions and beats both matched byte-BPE and pure byte fallback. It is not evidence of natural-language generalization or a default-tokenizer decision. Its very high mining cost on repetitive mixed text blocks scaling to a larger real corpus until the candidate-occurrence/scoring algorithm is made substantially more efficient and revalidated. No OASST1 data was accessed by this comparison; no model was trained. The OASST1 pilot remains manual opt-in and unauthorized without explicit user approval. Production eligibility remains `NOT_APPROVED`.

### Candidate scoring and atomic-unit mining acceleration (2026-12-31)

The current scorer retains the exact token-boundary-index path, now validated end-to-end:
- A per-document index maps original greedy-token boundaries to token positions.
- The raw-byte/bigram document filter is a no-false-negative candidate-document superset; KMP still verifies candidate token-sequence positions.
- For a candidate occurrence at an original token boundary, the scorer simulates longest-match tokenization only until the new cursor reaches an original boundary again. Any additional candidate matches inside that changed region are included. The untouched suffix is then identical, so full-document re-encoding is unnecessary.
- Work stats now distinguish candidate-document boundary scans, bytes searched, and bytes locally retokenized. Full-document candidate re-encodes and their byte count are explicitly zero.

Cloud validation:
- Pair-aware workflow [Run 52980149169](https://github.com/hkm665/ADGI-1.0/actions/runs/52980149169), exact tested HEAD `0dbd58cf796ff4bc9f47dad86bf3eb50939e3482`: **184 tests passed**.
- Tokenizer→embedding→Transformer integration workflow [Run 52980149104](https://github.com/hkm665/ADGI-1.0/actions/runs/52980149104): success at the same HEAD.
- Coverage includes fixed and deterministic randomized comparisons of local boundary scoring against the full longest-match reference, existing-phrase interactions, in-word matches, randomized KMP document-filter equivalence, and early lexical-span-count equivalence.

The atomic-unit stress profile found that the former `len(_lexical_spans(phrase_text))` gate dominated runtime: 54,820 complete segmentations consumed 12.784 s of a 13.119 s profile. The new `_lexical_span_count(..., stop_after=max_phrase_units)` counts the same reversible spans but exits as soon as a candidate exceeds the limit. The updated mixed-multilingual profile completed in 0.537 s; the count helper used 0.166 s, with 53,824 calls. The miner work-unit count and selected eight-phrase snapshot were unchanged.

The fixed 10-case atomic-unit comparison (5 seeds × 2 synthetic scenarios) was rerun at the same code revision. Comparing old artifact `18335154435` with new artifact `18334909737`, all 10 cases have identical BAPL phrases, vocabulary sizes, held-out token counts, and held-out serialized costs. Only fit time changed:
- mixed-multilingual BAPL mean: 16.949 s → **1.315 s** (12.89× faster); matched byte-BPE mean 0.076 s.
- independent-mixed BAPL mean: 0.604 s → **0.394 s** (1.53× faster); matched byte-BPE mean 0.048 s.
- Byte fallback remains about 0.0002 s. BAPL is still materially slower than byte-BPE, so this is a substantial reduction, not a scaling clearance.

The full-mining profile still shows the shared-prefix adversarial case reaching the explicit 10,000,000 work-unit guard; that resource boundary is retained, not raised. These are synthetic measurements only. No OASST1 data access, OASST1 fitting, formal pretraining, sampler modification, production tokenizer replacement, or production weight update occurred. The OASST1 pilot remains manual opt-in and unauthorized without explicit user approval. Production eligibility remains `NOT_APPROVED`.


### Rejected KMP-offset reuse and exactness-preserving rollback (2026-12-31)

A follow-up attempt reused KMP offsets from the lexical mining sequence to avoid the raw-byte `bytes.find` scan in local candidate retokenization. It was rejected by the existing embedded-word regression: a candidate such as `abcx` can match at a byte-token boundary inside a longer lexical span such as `abcxunique000`, even though the lexical-span sequence represents that whole word as one unit and KMP does not report the embedded prefix. Using KMP offsets as the complete occurrence list therefore undercounts real longest-match opportunities and changes the selected phrase.

Commits `20ab721` and `e1c07e6` reverted that shortcut. The exact raw-byte search plus token-boundary convergence path remains active; the previous measured speedups and selected tokenizer snapshots are preserved. The paired cloud workflow [Run 52981063003](https://github.com/hkm665/ADGI-1.0/actions/runs/52981063003) passed **184 tests** at HEAD `e1c07e64ce1160bce7d19a5032484a65d5b2d4c9`, including the embedded-longer-word regression. No OASST1 access or fitting was performed; its pilot remains manual opt-in and unauthorized without explicit user approval.
