# HALC standard BPE baseline — measured results

**Date:** 2026-12-17  
**PR:** #180 (draft, research-only)  
**Measured source revision:** `a30050946e1622d1e428ab826be1aca5142aab27`  
**Workflow:** [HALC standard BPE baseline #50076734056](https://github.com/hkm665/ADGI-1.0/actions/runs/50076734056)  
**Artifact:** [Download JSON report](https://github.com/hkm665/ADGI-1.0/actions/runs/50076734056/artifacts/17127836741)

## 1. Corpus actually measured

Dataset: `examples/language_grounding_zh/alpha66_5000_leakfree_dataset.json`  
SHA-256: `1e0bf5b50c3cea8f399b0863a8773ac995ad9b9c503a4934128ceef79694f5f4`

| Partition | Records | UTF-8 bytes | Unicode chars | CJK chars |
|---|---:|---:|---:|---:|
| Train (tokenizer fitting only) | 3,943 | 118,044 | 39,348 | 38,942 |
| Holdout (measurement only) | 980 | 29,247 | 9,749 | 9,651 |

The holdout partition was not used for tokenizer training. The alpha66 release audit identifies this dataset as programmatically generated and not human-annotated; real-world language-generalization claims are blocked. It is a narrow Chinese construction/slot-grounding corpus, not representative general Chinese, multilingual, code, or office-document pretraining data. This run is therefore a pipeline/tokenizer sanity measurement only, not the required real-corpus baseline.

## 2. Matched 2,048 vocabulary comparison

All three learned tokenizers reached exactly 2,048 entries. All round trips were exact.

| Backend | Actual vocab | Holdout tokens | Tokens/CJK char | UTF-8 bytes/token | Train seconds | Median encode seconds |
|---|---:|---:|---:|---:|---:|---:|
| ADGI native ByteBPETokenizer | 2,048 | 6,076 | 0.62957 | 4.8135 | 16.5700 | 0.03174 |
| Hugging Face ByteLevel BPE (Rust) | 2,048 | 5,861 | 0.60729 | 4.9901 | 0.1379 | 0.006735 |
| SentencePiece BPE + byte fallback | 2,048 | 5,943 | 0.61579 | 4.9213 | 0.02882 | 0.002588 |

Observations:
- At matched vocabulary size, the standard ByteLevel BPE used 3.54% fewer holdout tokens than the current ADGI native ByteBPE implementation.
- SentencePiece BPE used 2.19% fewer tokens than the current ADGI native ByteBPE implementation.
- The current Python native BPE trainer was substantially slower on this small corpus. This is an implementation/runtime comparison on the same hosted runner, not a model-quality result.
- All encoders reproduced the original holdout text exactly.

## 2.1 HALC literal n-gram result at the same 2,048 vocabulary

The HALC prototype from PR #179 was added to this exact benchmark runner. It mined 1,788 literal n-gram entries from the training partition only, giving HALC an actual vocabulary of 2,048 IDs. The 980-record holdout was not used for mining.

| Backend | Actual vocab | Holdout tokens | Tokens/CJK char | UTF-8 bytes/token | Train/mining seconds | Median encode seconds | Artifact bytes |
|---|---:|---:|---:|---:|---:|---:|---:|
| HALC n-gram dictionary + byte fallback | 2,048 | 7,927 | 0.82137 | 3.6895 | 0.2410 | 0.00922 | 133,533 dictionary metadata |
| ADGI native ByteBPE | 2,048 | 6,076 | 0.62957 | 4.8135 | 14.5261 | 0.02734 | merge metadata not included in this report |
| Hugging Face ByteLevel BPE (Rust) | 2,048 | 5,861 | 0.60729 | 4.9901 | 0.1495 | 0.00646 | model file not included in this report |
| SentencePiece BPE + byte fallback | 2,048 | 5,943 | 0.61579 | 4.9213 | 0.02934 | 0.00217 | model file not included in this report |

All four tokenizers achieved exact holdout round-trip.

Interpretation:
- HALC used **35.25% more tokens** than Hugging Face ByteLevel BPE, **33.38% more** than SentencePiece BPE, and **30.46% more** than the current ADGI native ByteBPE at the same 2,048 vocabulary size.
- HALC still reduces tokens substantially versus the fixed UTF-8 byte baseline, but that is the expected benefit of adding multi-character dictionary entries. It does not beat standard BPE.
- HALC's serialized dictionary metadata alone is 133,533 bytes, larger than the entire 118,044-byte training text partition. This is not a full physical-storage comparison, but it is already a warning that per-run dictionary overhead can erase storage savings.
- The current HALC candidate ranking is not competitive with BPE's learned pair-merging on this dataset. Do not treat the current L2-L4 n-gram dictionary as a tokenizer improvement.

Decision for this diagnostic corpus (two independent axes):

1. **Token-efficiency result: REJECT the current HALC L2-L4 literal n-gram tokenizer as a replacement for standard BPE on this dataset.** At the matched 2,048 actual vocabulary size, HALC used 7,927 held-out tokens versus 5,861 for Hugging Face ByteLevel BPE (+35.25%). This is an observed algorithmic/token-count disadvantage on this diagnostic corpus; increasing corpus size does not by itself remove it.
2. **Artifact-amortization result: NOT YET A GENERAL REJECTION.** The 133,533-byte dictionary metadata is a fixed measured JSON artifact cost for this 2,048-entry run. Its relative burden decreases as more text reuses the same frozen dictionary, but only if the dictionary is actually reused across that larger corpus/model generation. A compact binary registry may have a different size and must be measured, not assumed.

For a transparent conditional break-even calculation, the holdout contains 29,247 source UTF-8 bytes and 7,927 HALC tokens. If, solely for this calculation, each encoded token is stored as a 2-byte codeword, then body size is 15,854 bytes and measured `R_body = 29,247 / 15,854 = 1.84477x`. With `D = 133,533` bytes of current JSON dictionary metadata and ignoring framing/index/checksum costs, `B_min = D * R_body / (R_body - 1) ≈ 291,603 bytes`. This is a conditional estimate, not a measured end-to-end compression result: the 2-byte wire representation is assumed, the ratio comes from a small held-out partition, and the JSON artifact may not equal an optimized deployment registry.

The often-cited 2.85x figure is a theoretical ratio based on an assumed 5.7 source bytes per coding unit divided by a 2-byte codeword; it is **not** the measured ratio of this 2,048-entry HALC run. Do not mix the two. The 35.25% token disadvantage and the dictionary-amortization burden are separate findings. Any future L2-L4 proposal must beat same-actual-vocabulary BPE on held-out data and report complete physical artifacts, not merely codeword-body cost.

This is a narrow, programmatically generated Chinese construction/slot-grounding corpus, not representative general Chinese pretraining data. The negative result is decisive for this implementation on this dataset, not a universal proof that every future multi-granular tokenizer must lose.

## 3. Requested 32,000 vocabulary probe

The corpus could not support a full 32k vocabulary under the chosen minimum-frequency and byte-fallback settings.

| Backend | Requested vocab | Actual vocab | Holdout tokens | Tokens/CJK char | UTF-8 bytes/token | Exact round trip |
|---|---:|---:|---:|---:|---:|---|
| Hugging Face ByteLevel BPE | 32,000 | 2,351 | 5,795 | 0.60046 | 5.0469 | yes |
| SentencePiece BPE + byte fallback | 32,000 | 16,974 | 5,539 | 0.57393 | 5.2802 | yes |

Neither backend reached 32,000 entries. The actual vocabulary sizes differ because the backends use different pre-tokenization and vocabulary construction rules. Therefore this is a 32k requested-size capacity probe, not a matched-32k comparison.

Increasing the requested vocabulary from 2,048 to 32,000 only reduced holdout tokens by:
- ByteLevel BPE: 5,861 → 5,795 (1.13%);
- SentencePiece BPE: 5,943 → 5,539 (6.80%).

These results are specific to this small corpus and must not be generalized to ordinary Chinese text.

## 4. Byte-level baseline

The fixed UTF-8 byte tokenizer used 29,247 tokens on the same holdout set:
- 3.03046 tokens per CJK character;
- 1.0 UTF-8 byte per token;
- exact round trip.

At 2,048 vocabulary, the BPE systems used approximately 79–80% fewer tokens than the fixed byte representation on this corpus. This is expected subword compression and does not establish a HALC-specific gain.

## 5. Decision

1. **Do not implement HALC L2-L4 as a new tokenizer merely to merge characters into words and phrases.** Standard BPE already performs this class of operation.
2. Keep the current fixed-byte fallback for universal coverage and exact reversibility.
3. Treat the current ADGI native ByteBPE as a research baseline, not a proven improvement over standard BPE. Its training and encoding performance warrants optimization or replacement if it remains in a production path.
4. Do not claim a 32k vocabulary result: this dataset only produced 2,351 ByteLevel BPE entries and 16,974 SentencePiece BPE entries.
5. Keep parameterized templates, typed semantic structures and cross-language semantic sharing outside the tokenizer experiment. They need a separate semantic/DSL evaluation.
6. Do not run neural model training on the basis of this tokenizer-only result.

## 6. Corpus-size and scaling-law correction

A prior audit counted 1,448,879 bytes of repository text and described this as approximately 1.45M tokens. That unit conversion is invalid: bytes are not tokenizer tokens. The full-repository token count has not been measured with a specified tokenizer, and the byte count is not evidence of a general pretraining corpus. The MTC manifest is explicitly a coverage target, not a collected corpus; its current inventory lists 74 authored scenarios, 32 source catalog entries and zero verified evaluation records.

If a fixed text corpus is reduced to one-third as many tokens, 1.45M tokens would become about 0.483M tokens, not 4.35M. Token compression does not multiply the source information. It may allow more source bytes to fit within a fixed storage or compute budget only if additional source material actually exists.

The Chinchilla 20:1 ratio is a compute-optimal scaling observation, not a hard parameter-count ceiling. It should not be used to certify a tiny corpus as sufficient for a target model.

## 7. Next required experiment

Before deciding whether any HALC tokenizer layer has value, obtain the claimed 1.45M-token corpus (or another representative, provenance-cleared general-language corpus) as an immutable, checksum-addressed dataset with the required adgi-text-corpus-manifest-v2 contract, authorization/provenance metadata, tokenizer/version record, deduplicated token-count calculation, and train/validation/holdout family splits. The current repository and Library search did not identify this corpus or a storage path; the 3M manifest is a target plan, not collected data.

Then rerun:
- 32k standard BPE on that real corpus;
- same-actual-vocabulary comparisons for standard BPE and any HALC tokenizer candidate;
- bytes/token, tokens/CJK-character, tokenization throughput and vocabulary/embedding overhead;
- exact round trip and offset preservation;
- held-out language/task evaluation.

Only after tokenizer-level results justify it should a small, compute-budgeted model experiment compare learning quality. This report does not claim that stage has occurred. The current diagnostic corpus does not satisfy the project's real-corpus validation requirement.


## 8. V1.4 four-arm diagnostic extension (not a real-corpus result)

**Latest verified implementation revision:** a2ed67dcbc6121340a038cebeefd95a29c1cc9db  
**Workflow:** [#50100731587](https://github.com/hkm665/ADGI-1.0/actions/runs/50100731587)  
**Artifact:** [JSON benchmark artifact](https://github.com/hkm665/ADGI-1.0/actions/runs/50100731587/artifacts/17137618279)

This run added the Unicode character + byte fallback arm, the ADGI literal word/phrase dictionary arm, and requested ByteLevel BPE sizes 30.5K, 32K and 44K. It still used the same 3,943-record training / 980-record holdout alpha66 synthetic diagnostic corpus. All exact round trips passed. The final run keeps SentencePiece only as the matched 2,048-token cross-check rather than repeating it at every larger requested size.

| Arm | Requested vocabulary | Actual vocabulary | Holdout tokens | Tokens/CJK char | Dictionary metadata |
|---|---:|---:|---:|---:|---:|
| A: Unicode character + byte fallback | — | 418 (162 train chars + 256 byte IDs) | 11,547 | 1.19646 | — |
| B: ADGI literal n-gram + byte fallback | 30,500 | 19,785 | 6,764 | 0.70086 | 1,465,039 bytes |
| C: HF ByteLevel BPE | 30,500 | 2,351 | 5,795 | 0.60046 | tokenizer model not included |
| C: HF ByteLevel BPE | 32,000 | 2,351 | 5,795 | 0.60046 | tokenizer model not included |
| D: HF ByteLevel BPE | 44,000 | 2,351 | 5,795 | 0.60046 | tokenizer model not included |

Interpretation:
- The synthetic corpus supports only 2,351 ByteLevel BPE entries under these settings. The 30.5K/32K/44K requests all saturate at the same actual vocabulary. This is not a valid comparison among three large BPE vocabularies and does not establish that 44K BPE is intrinsically limited.
- The ADGI word/phrase dictionary reaches only 19,785 of its requested 30,500 entries. Its metadata alone is about 1.47 MB, over twelve times the 118,044-byte training partition. Its 6,764 holdout tokens remain above ByteLevel BPE's 5,795, but actual vocabulary sizes are not matched, so this is not a fair algorithmic win/loss comparison.
- The character arm uses 11,547 tokens, as expected for a finer-grained representation. It provides the low-granularity control, not a model-quality result.
- All arms reproduced the holdout text exactly. This establishes only correctness for these tested examples.
- No neural model was trained. No held-out language-model quality, BPB/NLL, FLOPs, Attention/KV cost, or semantic capability was measured.

**Decision:** the new runner and diagnostic controls work, but alpha66 cannot answer the real V1.4 question. The decisive experiment remains blocked until a provenance-qualified, deduplicated, family-isolated general-language corpus is acquired. Do not treat these saturation numbers as a real-corpus four-way result or as evidence for selecting a production tokenizer.


## 9. Exact actual-vocabulary pairing follow-up (pending CI)

A follow-up runner option `--matched-vocab-sizes 2351` now trains HALC and Hugging Face ByteLevel BPE with the same requested vocabulary size and emits a `matched_vocab_comparisons` table only when their **actual** vocabulary sizes are exactly equal. The default CI run includes this 2,351-entry pair because the prior synthetic diagnostic saturated ByteLevel BPE at 2,351 while the 30.5K-request HALC arm produced 19,785 entries. The requested size alone is never treated as proof of a match. Results will be appended only after the new CI artifact is available.

The proposed B1/B2 boundary-policy experiment needs language-specific interpretation. Applying `unicode_word_boundary` to Chinese text would treat Chinese letters as word characters and suppress many intentional intra-expression substring matches; it is not a valid general Chinese segmentation rule. A fair B1/B2 test must use a curated English phrase subset (or another language-specific segmenter) and keep the held-out corpus, vocabulary size and all other settings matched. The current alpha66 Chinese diagnostic must not be used to claim that English word-boundary policy improves Chinese HALC.

## 10. Exact actual-vocabulary comparison: HALC 2,351 vs HF ByteLevel BPE 2,351

**Code revision:** `1fe416f4cefa55a9041fba27ec440e77722e589c`  
**Workflow:** [#50109403026](https://github.com/hkm665/ADGI-1.0/actions/runs/50109403026) — SUCCESS  
**Artifact:** [JSON benchmark artifact](https://github.com/hkm665/ADGI-1.0/actions/runs/50109403026/artifacts/17141678808)

This run adds a requested-size-matched HALC/HF ByteLevel BPE pair. Both backends produced exactly 2,351 actual IDs; the report only creates a matched comparison when actual vocabulary sizes are equal.

| Backend | Requested vocab | Actual vocab | Holdout tokens | Dictionary metadata |
|---|---:|---:|---:|---:|
| HALC n-gram dictionary + byte fallback | 2,048 | 2,048 | 8,151 | 286,347 bytes |
| HF ByteLevel BPE | 2,048 | 2,048 | 5,861 | tokenizer model bytes not yet included |
| HALC n-gram dictionary + byte fallback | 2,351 | 2,351 | 8,073 | 335,535 bytes |
| HF ByteLevel BPE | 2,351 | 2,351 | 5,795 | tokenizer model bytes not yet included |

**Observed result:** HALC used **39.07% more tokens at 2,048 IDs** and **39.31% more tokens at 2,351 IDs** than HF ByteLevel BPE. The two exact-size pairs show that increasing this HALC dictionary from 2,048 to 2,351 IDs only modestly reduces its own token count (8,151 → 8,073), while it remains about 39% behind BPE. This is the strongest same-size comparison currently available on alpha66. It strengthens the negative result for the current HALC n-gram miner/DP tokenizer on this diagnostic corpus. It does not establish a universal result for all phrase-aware or semantic representations.

The 30,500-request HALC arm in this latest run produced 18,125 actual entries, 7,105 held-out tokens and 2,869,019 bytes of JSON dictionary metadata. Its actual vocabulary is not matched to the 2,351-entry HF BPE arm, so it is not an algorithmic same-size comparison. The older 19,785-entry / 1,465,039-byte result in §8 is a historical earlier revision and is superseded for current-head diagnostics by this run.

For conditional physical-cost illustrations (holdout source = 29,247 UTF-8 bytes), assume 2-byte stored token IDs:
- 2,048-entry HALC: 8,151 tokens → 16,302 body bytes; `R_body≈1.79407x`; D=286,347-byte JSON dictionary; `B_min≈646,952 bytes`.
- 2,351-entry HALC: 8,073 tokens → 16,146 body bytes; `R_body≈1.81141x`; D=335,535-byte JSON dictionary; `B_min≈749,057 bytes`.

Both break-even values omit frame/index/checksum costs and assume the measured JSON dictionary is reused unchanged. They are conditional estimates, not production compression claims. A fair full physical-storage comparison also requires measuring the serialized HF tokenizer artifact, framing/index overhead, and the actual dataset serialization format.

The earlier B1/B2 boundary-policy hypothesis is **not tested by this run**. The production HALCTokenizer still performs literal substring matching; `unicode_word_boundary` currently exists in the offline coverage analyzer only. In addition, applying that boundary policy indiscriminately to Chinese would be invalid because Chinese characters are Unicode letters and ordinary Chinese lexical spans often have no spaces. A valid B1/B2 experiment requires explicit per-entry policy support and a curated English (or otherwise language-appropriate) corpus. Do not claim that this follow-up measured or fixed the 35–39% disadvantage.


## 9. Current-head correction and new two-stage research track (2026-12-17)

This section supersedes earlier same-vocabulary figures in §2 when discussing the current implementation head. The older 7,927-token / +35.25% observation remains historical and must not be mixed with the current-head rerun.

| Actual vocabulary | Current HALC holdout tokens | HF ByteLevel BPE holdout tokens | HALC token delta |
|---:|---:|---:|---:|
| 2,048 | 8,151 | 5,861 | +39.07% |
| 2,351 | 8,073 | 5,795 | +39.31% |

Both pairs round-trip exactly on the same alpha66 train/holdout split. These are synthetic diagnostic results only. The increase from 2,048 to 2,351 HALC IDs reduces its own holdout count by only 78 tokens; it does not close the gap to BPE. Do not extrapolate these percentages to natural Chinese or a qualified pretraining corpus.

Conditional first-layer body and dictionary arithmetic (2-byte token-ID storage assumption; not end-to-end wire measurements):
- 2,048: body 16,302 B, R_body ≈ 1.79407x, JSON dictionary metadata 286,347 B, conditional B_min ≈ 646,952 B.
- 2,351: body 16,146 B, R_body ≈ 1.81141x, JSON dictionary metadata 335,535 B, conditional B_min ≈ 749,057 B.

Both calculations omit framing/index/checksum and use current JSON metadata size. The complete storage comparison also needs the BPE tokenizer artifact and actual serialized stream format.

### New metric vocabulary

Every reported multiple must carry an explicit label:
- **[口径A-body]**: source UTF-8 bytes / first-layer codeword body bytes only; theoretical 2.85x is an assumption-based example, not measured total storage.
- **[口径A-total]**: source UTF-8 bytes / first-layer body + fallback + dictionary/registry + frame/index/checksum/version bytes.
- **[口径B]**: T_bpe32k / T_codeword; less than 1 means first-layer codeword uses more logical tokens than the raw-text BPE baseline.
- **[口径C]**: source UTF-8 bytes / fully serialized two-stage BPE_c(codewordize(text)) stream plus both dictionaries/merge tables and protocol overhead.

A-body, A-total, B and C are different quantities. Do not publish a bare “2.85x”.

### BPE over codeword IDs

A research-only prototype is added at scripts/run_codeword_bpe_probe.py. It trains deterministic adjacent-pair merges over the first-layer integer Token ID sequence (not raw UTF-8 bytes and not textual codeword spellings), then recursively expands merges before first-layer decoding. Unit tests cover deterministic training, threshold behavior, input immutability and exact expansion.

CI runs this on alpha66 with a capped 16-merge diagnostic. Its purpose is implementation/round-trip validation only; the tiny synthetic corpus is not allowed to support an algorithmic superiority claim. The report emits the four requested counts (T_byte, T_codeword, T_bpe32k, T_bpe-on-codeword) and records actual BPE vocabulary sizes.

### Corpus gate and model-capacity metric correction

The project now requires at least 100 MB of qualified, deduplicated, license-reviewed training text before making tokenizer superiority claims. This is a minimum screening gate, not a sufficient proof of generality; source diversity, domain coverage, leakage-safe splits, long-tail frequency and multiple seeds remain required.

The heuristic d_model / mean_characters_per_token is not a valid allocation of embedding dimensions per character. Transformer token vectors are not divided among the characters they span. No d_char >= 40 or <20 hard gate is adopted. Phrase span is evaluated through vocabulary/parameter cost, frequency and update statistics, held-out compositionality, contextual ambiguity, reversibility and matched-compute task quality.


### BPE_c pipeline diagnostic artifact (run #50117468890)

The first research-only CI diagnostic completed successfully. On alpha66 (training 118,044 UTF-8 bytes; held-out 29,247 UTF-8 bytes), using a 2,048-ID first layer and a deliberately capped 16 second-layer merges:

| Metric | Count |
|---|---:|
| T_byte | 29,247 |
| T_codeword | 8,151 |
| T_bpe32k (raw text) | 5,795 |
| T_bpe-on-codeword (16 merges only) | 7,815 |

First-layer vocabulary = 2,048; second-layer merges = 16; total vocabulary = 2,064; exact recursive expansion + first-layer decode = true. Raw-text HF BPE requested 32K but reached only 2,351 actual IDs.

This confirms the new merge/expand pipeline is lossless and executes in CI. The 16-merge cap is only a smoke-test setting; it is not a converged BPE_c tokenizer and must not be used to decide whether BPE_c can compete. The source corpus is synthetic and only 118 KB, far below the new 100 MB minimum evidence gate. No tokenizer superiority claim is made.


Prototype boundary clarification: the current BPE_c probe merges HALC dense first-layer Token IDs as atomic symbol surrogates. It does not yet consume the production fixed-length-codeword wire stream or the finalized codeword-to-dense-ID adapter. Therefore its successful round-trip validates the two-stage symbol merge/expansion path only; it is not a physical fixed-codeword serialization benchmark.


## 11. BPE_c on first-layer HALC IDs — alpha66 diagnostic only

**Workflow:** [#50133561506](https://github.com/hkm665/ADGI-1.0/actions/runs/50133561506) — SUCCESS  
**Artifact:** [codeword-sequence BPE diagnostic](https://github.com/hkm665/ADGI-1.0/actions/runs/50133561506/artifacts/17153517983)  
**Code revision:** `c3a889e833feae55d05633cdfaaf092d50c40929` (differential-oracle follow-up; the measured tokenizer implementation is inherited from PR #180 HEAD `0e2a8b56d1dd073e53ced2234c29f7a4b95b9164`)

The diagnostic trains a second-stage BPE over the first-layer HALC dense integer Token IDs. It does **not** operate on the production fixed-length codeword wire stream, UTF-8 bytes, or the textual spelling of codewords.

| Metric | Measured value |
|---|---:|
| Training source bytes | 118,044 |
| Holdout source bytes | 29,247 |
| First-layer HALC actual vocabulary | 2,048 |
| First-layer HALC holdout Tokens | 8,151 |
| BPE_c merge count | 16 |
| BPE_c actual total vocabulary | 2,064 |
| BPE_c holdout Tokens | 7,815 |
| Raw-text ByteLevel BPE requested vocabulary | 32,000 |
| Raw-text ByteLevel BPE actual vocabulary | 2,351 |
| Raw-text ByteLevel BPE holdout Tokens | 5,795 |
| BPE_c training time | 0.02005 seconds |
| Exact expansion / round trip | true |

Interpretation:
- The actual CI workflow explicitly passed --first-layer-vocab-size 2048, --total-vocab-size 2064 and --max-merges 16. Therefore the second-stage merge budget for this run was intentionally capped at **16**, and all 16 were used (100% of this smoke-test cap). The script defaults (total vocabulary 4096, no explicit max-merges cap) were not the parameters used by this workflow.
- BPE_c reduced the first-layer HALC holdout Token count by 336 Tokens (about **4.12%**) in this capped diagnostic run.
- BPE_c used 7,815 holdout Tokens versus 5,795 for raw-text ByteLevel BPE, a descriptive difference of 2,020 Tokens (34.86%). This is **not a fair tokenizer-efficiency comparison**: the BPE_c arm was explicitly capped at 16 merges (2,064 total IDs), while the raw-text ByteLevel BPE arm reached 2,351 actual IDs. The 34.86% figure must not be interpreted as the full-budget BPE_c disadvantage.
- The current run establishes only that the capped 16-merge second-stage pipeline executes and round-trips exactly. It does not reveal how many additional merges would be available under a larger budget, how the curve changes as first-layer vocabulary changes, or whether full-budget BPE_c can compete.
- The second-layer merge table, first-layer dictionary, framing, indexes and checksums are not included in the Token count comparison as physical bytes. No end-to-end wire-storage ratio is established.
- The 118,044-byte training partition is synthetic alpha66 diagnostic data, far below the required 100-MB provenance-qualified corpus gate. The measured 0.02005-second time is not a scale benchmark.

**Decision:** retain BPE_c only as a lossless research prototype and pipeline proof. Full-budget BPE_c token efficiency remains **unmeasured / undetermined**. Do not select it as a production tokenizer or claim a compression advantage or disadvantage from this capped, non-matched comparison.

### Minimum-data notes for a future, separately authorized study

A rough occurrence-volume planning estimate for 1,788 first-layer entries, assuming about 100 occurrences per entry, average span 4 Chinese characters and 3 UTF-8 bytes per character, is:
1,788 × 100 × 4 × 3 = 2,145,600 bytes (about 2.05 MB).
This is **not a strict lower bound on unique source bytes**: n-gram occurrences overlap, so summing their spans can count the same source bytes repeatedly. It is only a rough material-planning heuristic under the stated assumptions. Actual sufficiency must be determined by measuring each first-layer entry's frequency, the post-encoding adjacent-pair frequency distribution, attainable merge counts, first-layer coverage and held-out token changes.

Keep the thresholds distinct:
- **~2.05 MB heuristic occurrence-volume estimate:** a rough planning calculation for the stated entry/frequency/span assumptions; not a benchmark threshold or statistical guarantee.
- **100 MB qualified corpus gate:** minimum precondition for formal tokenizer superiority comparisons. It remains the governing gate; below it, run only correctness/pipeline diagnostics and make no superiority claim.

A future scan may examine first-layer sizes 512/1,024/2,048/4,096 across 118 KB / 2.4 MB / 10 MB diagnostic corpora, recording first-layer coverage, actual second-layer merges, adjacent-pair frequency distributions, held-out Token count and a properly matched baseline. A cell with merge-budget utilization below 50% is marked **insufficient merge activity / no conclusion**. This is a proposed design only; no scan was run during the current freeze window.

## 12. Compositionality probe artifacts — data-construction validation only

Two synthetic probe artifacts were uploaded by the same successful HALC workflow:

- [Single-family approval-role-action probe](https://github.com/hkm665/ADGI-1.0/actions/runs/50133561506/artifacts/17153987308)
- [Three-family probe](https://github.com/hkm665/ADGI-1.0/actions/runs/50133561506/artifacts/17153582973)

The three-family artifact contains 39 training, 6 validation and 9 test records across approval-role-action, leave-role-action and payroll-item-review families. It reserves three held-out member combinations: legal approval, union approval and allowance review. Each held-out composition is encoded as its two component surfaces, with exact round trip and no whole-phrase token in the test arm.

The artifact explicitly records:
- synthetic data only; no human annotation;
- semantic generalization not evaluated;
- model training not allowed by this probe;
- vocabulary sizes are not matched between selective and all-whole-phrase arms;
- component/surface exposure is recorded separately from held-out member combinations.

The all-whole-phrase arm records more phrase hits on train/validation than the selective arm, but both have zero held-out phrase hits. This demonstrates only literal phrase admission and reversible component encoding. It does not show that a trained model has learned to infer an unseen composition. A model-level experiment requires a pre-registered matched-parameter/token-budget design, multiple seeds, held-out family evaluation and an independently scored semantic output.
