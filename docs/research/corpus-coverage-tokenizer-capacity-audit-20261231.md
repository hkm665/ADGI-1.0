# ADGI corpus coverage and tokenizer capacity audit

Date: 2026-12-31  
Branch: `chatgpt/open-language-encoding-spec-20261231`  
Audited source revision: `a08e5e923ca6e7c9257fb7b28f2bcfbd297ab6a0`  
Status: preliminary evidence audit with two completed tokenizer capacity measurement rounds; **not** a complete raw-corpus census, not a model-quality benchmark, and not approval for production training.

## 1. Executive finding

An earlier snapshot of the pretraining CLI exposed a `--tokenizer-vocab-size 512` default and a 200,000-byte tokenizer sample default. **That statement is stale for the current audited branch.** The current `adgi/native_pretrain.py` CLI requires explicit `--tokenizer-vocab-size` and `--tokenizer-sample-bytes` values for new training; zero tokenizer sample bytes means using the full training partition. The historical 512 value is neither a current default nor a system ceiling.

**Decision:** do not promote 512 as a formal vocabulary configuration. Do not replace it with another unexamined hard ceiling. Vocabulary capacity must be selected from measured corpus coverage and equal-compute model outcomes. The 512 value may remain only as a historical undersized diagnostic control.

A further scaling issue is present: the current BPE trainer recomputes all adjacent-pair counts and rewrites every sequence for each merge. The encoder also replays the complete merge table over the token sequence. Scaling directly from hundreds of merges to tens of thousands without algorithmic work may make tokenizer construction and encoding unnecessarily expensive. This must be benchmarked and likely optimized before a large capacity sweep.

## 2. Repository evidence

The audit inspected the following files at the source revision above:

- `adgi/native_tokenizer.py`
- `adgi/native_pretrain.py`
- `adgi/native_data.py`
- `tests/test_native_tokenizer.py`
- `tests/test_native_pretraining_quality.py`
- `docs/research/oasst1-bilingual-exposure-followup-20261230.md`
- `docs/research/native-language-model-bootstrap-audit-20261225.md`

### 2.1 Tokenizer implementation facts

- Base vocabulary: 4 special IDs plus 256 byte IDs = 260 IDs.
- Learned token pieces are concatenations of earlier byte/token pieces.
- Merge selection is adjacent-pair frequency, with deterministic tie-breaking.
- Byte fallback means unseen Unicode text can still be represented losslessly at the byte level.
- The tokenizer class has no intrinsic 512-token ceiling. `ByteBPETokenizer.train(..., vocab_size=...)` accepts a caller-supplied size at or above 260 and stops earlier if no pair meets `min_frequency`.
- The current new-training CLI requires explicit vocabulary capacity and tokenizer sample-byte arguments; zero sample bytes means the full training partition. Earlier 512 / 200,000-byte CLI defaults are stale and must not be used to describe the current branch.
- The tokenizer class-level API may retain its own convenience default; that is separate from the new-training CLI contract.
- Existing tests exercise small vocabularies (for example 300 and 400) to keep unit tests cheap. Those tests are correctness fixtures, not recommendations for real language training.

### 2.2 Scaling concern in current BPE implementation

For every learned merge, `ByteBPETokenizer.train` scans all current sequences to rebuild pair counts, then scans and rewrites all sequences. `encode` similarly applies every merge sequentially to the complete token sequence. This straightforward implementation is useful as a reference implementation, but its cost may grow sharply as the vocabulary grows.

Before a 16K/32K/64K+ sweep, benchmark:
- tokenizer training wall time and peak memory versus merge count;
- encoding throughput on short, medium, and long documents;
- output equivalence against the reference implementation;
- deterministic merge ordering and exact encode/decode round-trip.

If it does not scale, implement an incremental pair-count/priority-queue trainer and an efficient merge application path, retaining the current implementation as a correctness oracle. Do not let a tokenizer implementation bottleneck be mistaken for a model-learning limitation.

### 2.3 Current corpus measurement limitations

The current `_language_bucket` heuristic counts CJK ideographs and ASCII alphabetic characters, then assigns a document to zh/en/other. `language_exposure_counts` counts CJK ideographs as zh, ASCII letters as en, and punctuation, digits, whitespace, symbols, and all other scripts as other.

This is a coarse diagnostic heuristic, not reliable multilingual language identification. In particular:
- Japanese text containing many Han characters can be classified as Chinese.
- Korean, Arabic, Cyrillic, Devanagari, Thai, and other scripts are grouped into `other`.
- Digits, punctuation, emoji, and whitespace are not language evidence but are currently counted in `other`.
- A single document-level majority bucket can hide mixed-language passages.

The full coverage report must therefore separate Unicode script inventory from language identification. At minimum, report Unicode script/block counts, language labels where source metadata supports them, mixed-language document rates, and a distinct punctuation/number/whitespace/symbol bucket. Never present the current three-bucket heuristic as a complete language census.

## 3. Available OASST1 pilot evidence

The completed random-init pilot recorded in `oasst1-bilingual-exposure-followup-20261230.md` reports:

| Measure | Recorded value |
|---|---:|
| Selected OASST1 trees/documents | 3,000 |
| Training documents | 2,700 |
| Validation documents | 300 |
| Model | 12 layers, d_model 128 |
| Vocabulary used in that pilot | 1,024 |
| Tokenizer sample | 200,000 bytes |
| Training epochs | 9 |
| English target tokens per epoch | 2,090,010 |
| Chinese target tokens per epoch | 208,421 |
| English/Chinese target-token ratio | about 10.03:1 |

This is strong evidence that the *training exposure* in that pilot was highly English-skewed. It is not a complete measurement of the raw corpus vocabulary, phrase inventory, long-tail distribution, or the 512-token configuration. The run used 1,024 vocabulary entries, not 512. The 512 value discussed here is the audited CLI default, not the vocabulary size of that completed pilot.

The same pilot record says generated continuations failed the human readability gate. That failure cannot be attributed to vocabulary size alone: the run also had a roughly 10:1 language target-token imbalance, a small model width, short context, and limited training data. No causal attribution to one factor is justified from that run.

OASST1 remains `INTERNAL_RESEARCH_PILOT_ONLY`; production eligibility remains `NOT_APPROVED`. This audit does not change that status.

## 4. What is not currently available in this branch

No raw approved corpus directory or complete raw corpus snapshot is tracked in the inspected repository tree. The source code accepts external `.txt`, `.md`, and `.jsonl` paths, but repository code alone cannot reconstruct the exact raw documents used in the pilot.

The pilot record provides aggregate document and target-token statistics, but not the raw text needed to calculate:
- unique character, word, subword, and phrase inventories;
- Zipf/long-tail frequency curves;
- per-script and per-language byte coverage;
- tokenization efficiency for alternative vocabulary capacities;
- phrase overlap and compositional reuse;
- held-out out-of-vocabulary expansion and byte-fallback rates;
- exact source-document genre/domain distributions.

Therefore this document does **not** invent those numbers. A full corpus census is blocked until the exact, rights-cleared research corpus snapshot and its manifest are available to the cloud workflow.

## 5. Required corpus coverage report

The next report must be generated from a pinned corpus snapshot, with no train/test leakage, and must include:

### Corpus identity and provenance
- source name, version/revision, download/source URI, license/terms review, approval state;
- source archive checksum and extracted-file checksums;
- preprocessing code revision and configuration;
- document IDs, source groups/threads, and deduplication policy;
- exact train/validation/test split fingerprints and split seed.

### Distribution and coverage
- document count, total UTF-8 bytes, Unicode code points, and grapheme-cluster counts;
- language labels from source metadata plus a separate script inventory;
- mixed-language document and passage rates;
- document length percentiles and empty/invalid record counts;
- counts for letters, Han, kana, Hangul, Cyrillic, Arabic, Devanagari, Thai, other scripts, digits, punctuation, whitespace, emoji, and other symbols;
- character, word, subword, and phrase frequency distributions, including long-tail curves;
- document-type/genre/source distributions where reliable metadata exists.

### Tokenizer comparison
For each candidate capacity and algorithm, record:
- actual resulting vocabulary size (not only requested size);
- tokenizer sample bytes/documents and sampling policy;
- train/validation/test tokens per byte and per code point;
- byte fallback and fragmentation rates;
- per-language and per-script token expansion;
- exact round-trip and deterministic fingerprint checks;
- tokenizer build time, peak memory, and encode/decode throughput.

### Learning-value comparison
Only after the corpus and tokenizer comparisons are complete:
- compare candidate tokenizers with the same raw data, model architecture, data split, seed policy, and declared compute budget;
- report bits per byte/character as well as token-level loss;
- report embedding and output-head parameter costs;
- evaluate held-out Chinese, English, mixed-language, and novel-composition generation independently;
- retain blinded human readability/coherence/prompt-adherence review.

## 6. Capacity experiment policy

- 512 is not the formal baseline and is not a ceiling.
- 1,024 is the size used in the cited completed OASST1 pilot; it is not proven adequate.
- Candidate capacities should be selected after the corpus census. 8K/16K/32K/48K/64K may be useful initial comparison points, and larger candidates must remain admissible if evidence justifies them.
- Do not assume larger is always better: embedding and output projection costs grow with vocabulary size, and rare-token estimates may become data-starved.
- Do not assume smaller is fairer: excessive fragmentation increases sequence length and can consume the learning/compute budget.
- The selected size is the best measured trade-off under declared quality and compute criteria, not the largest number that fits or the smallest number that runs.

## 7. Immediate blockers and next actions

1. Obtain the exact pilot corpus artifact/manifest and verify its checksum and rights/approval status in the Get Hope environment.
2. If the raw pilot artifact is unavailable or cannot be approved even for this internal audit, obtain a separate explicitly approved research corpus; do not silently substitute another dataset.
3. Add a corpus census script that consumes the same canonical document format as `load_text_documents`, emits machine-readable JSON plus a human-readable Markdown report, and records all source/split fingerprints.
4. Add a tokenizer scaling benchmark before starting high-capacity vocabulary sweeps.
5. Only then run the corpus-informed capacity comparison.

No model training was launched for this audit. No tokenizer implementation or checkpoint was changed. No production corpus approval is implied.


## 8. Addendum — pinned OASST1 pilot corpus census completed

A later repository investigation located the exact output artifact from the completed OASST1 pilot:
- Workflow run: `52123905021`
- Artifact: `17985001010`, 53,453,804 bytes
- Artifact SHA-256: `d7eeed577bafedc05ad5bdb7724be1f041847994fd509e93ddc0df9ee8ed7890`
- Source revision: `a2c461b87baf5f2c581c20ca75d13d4e7b21c5cb`
- Source archive SHA-256: `2a9a8fd343e9b28e04a895a669d3253f82d93e9c174d440199ae19d5fafbdff7`
- Extracted documents SHA-256: `1c7d17b84cd1b67b752682805c613f3e2ecc4f46584a3caefb7c63add433e4f1`

A cloud-only coverage workflow was added and executed:
- Workflow: `.github/workflows/oasst1-corpus-coverage-audit.yml`
- Run: `52939488362`
- Exact HEAD: `db6194ecedea3c7bcf3dbeb2a3f69f95b32e94b1`
- Focused audit tests: 3 passed.
- Pinned artifact download and SHA-256 verification: passed.
- Corpus coverage report generation and artifact upload: passed.
- Report artifact: `18317824010`.

### Measured inventory

| Measure | Result |
|---|---:|
| Selected documents | 3,000 |
| UTF-8 bytes | 5,382,657 |
| Unicode code points | 5,062,240 |
| Distinct code points | 3,608 |
| ASCII-letter word tokens | 787,993 |
| Distinct ASCII-letter words | 30,384 |
| Singleton ASCII-letter words | 11,010 |
| Han code points | 140,652 |
| Distinct Han code points | 3,108 |
| Distinct contiguous Han bigrams | 40,372 |
| Distinct contiguous Han trigrams | 70,454 |

Document UTF-8 byte length: min 33, P50 1,491, P90 3,453, P95 4,246, P99 6,748, max 12,689; mean 1,794.22 bytes.

Unicode script counts are recorded in `oasst1-pilot-corpus-coverage-20261231.md`. They show that the selected dialogue documents contain small but non-zero Cyrillic, Greek, Hebrew, Hiragana, Katakana, Arabic, Devanagari, and other-script material in addition to Latin and Han. These are script counts, not language identification.

### Corrected scope statement

The previous section's statement that the corpus census was blocked is now superseded **for this pinned 3,000-document pilot artifact only**. The full raw OASST1 source archive (10,364 ready trees), all 4,034 filter-eligible trees, and any broader general-purpose pretraining corpus have not been comprehensively inventoried by this run.

This census is not a tokenizer comparison. It does not establish that 512, 1,024, 4K, 32K, 64K, or any other vocabulary size is adequate. It also does not change OASST1's `INTERNAL_RESEARCH_PILOT_ONLY` / production `NOT_APPROVED` status.

Full human-readable results: `docs/research/oasst1-pilot-corpus-coverage-20261231.md`.


### Final exact-HEAD verification

The first corpus report run passed on the initial implementation. A follow-up review tightened Han classification to Unicode character names rather than broad code-point ranges. One new test initially failed because its test fixture contained a literal escaped string instead of the intended Unicode scalar; the fixture was corrected to use `chr(0x2A6E0)`.

The final exact-head run `52939891271` on `1781047310c188c5b5592a4a549b50ee82d43ede` passed:
- 4 focused audit tests;
- pinned source artifact SHA verification;
- full 3,000-document coverage generation;
- report artifact upload (`18319527510`).

The corrected report retained the same aggregate corpus counts. The failure above was a test-fixture defect, not a corpus-data or script-classification failure. The later documentation-only commit does not change the tested code.


## 9. BPE capacity experiment — first cloud result

A train-only BPE capacity benchmark was added and completed on the same pinned 3,000-document artifact:
- Workflow: [52940707515](https://github.com/hkm665/ADGI-1.0/actions/runs/52940707515), success.
- Exact tested code HEAD: `a0c0891f5b84a496c70f26788c1e1aa6e25cd828`.
- Focused tests: 6 passed; artifact provenance check and report upload passed.
- Benchmark report: `docs/research/oasst1-bpe-capacity-benchmark-20261231.md`.
- 2,700 train documents / 4,852,317 bytes; 300 held-out validation documents / 530,340 bytes.
- Full training partition was used to fit merges; no 200KB tokenizer sample was used.
- Tested actual vocabularies: 1,024, 4,096, 8,192, 16,384, 32,768.

| Vocab | Validation tokens/byte | Validation bytes/token | Encode throughput |
|---:|---:|---:|---:|
| 1,024 | 0.4261 | 2.347 | 0.803 MB/s |
| 4,096 | 0.2979 | 3.357 | 0.643 MB/s |
| 8,192 | 0.2527 | 3.957 | 0.592 MB/s |
| 16,384 | 0.2183 | 4.581 | 0.554 MB/s |
| 32,768 | 0.1936 | 5.166 | 0.523 MB/s |

The 32,768 fit used 4,852,317 training bytes, completed in 37.28 seconds, and reached process peak RSS 665,392 KiB. The validation token count at 32K was 54.6% lower than at 1,024. Encode throughput was about 34.9% lower. This is a meaningful compression/throughput trade-off on this pilot, not proof of better model learning or an optimal capacity.

**Important correction to the earlier 512 note:** the current `adgi/native_pretrain.py` CLI now has no fixed vocabulary default. New training requires an explicit `--tokenizer-vocab-size`; it also requires an explicit `--tokenizer-sample-bytes` (zero means the full training partition). The historical 512 setting is not a default or ceiling in this branch. The capacity benchmark did not use 512.

The first benchmark's throughput measurements were single-pass. A follow-up implementation now adds seeded randomized capacity order, warmups, repeated full-partition timing with median reporting, and a contiguous-Unicode-script diagnostic. Its exact-HEAD cloud run is being validated separately; do not mix its not-yet-verified outputs with the first completed result.


## 10. BPE capacity experiment — second cloud round completed

The repeated/warmed benchmark completed on the same pinned 3,000-document OASST1 pilot artifact:
- Workflow: [52941417276](https://github.com/hkm665/ADGI-1.0/actions/runs/52941417276), success.
- Exact tested code HEAD: `34bd2739316c030d8c05cf79ce6d9de027f79161`.
- Focused tests, pinned source artifact verification, corpus coverage generation, BPE benchmark, and artifact upload: passed.
- Artifact: `18320640870`; ZIP SHA-256: `f543d47213c04e680bcca3873feda4fa1362e981e6d5d2684aa9d8f810ce4204`.
- Timing: seeded randomized capacity order, one warmup pass, three complete validation-partition repeats, median reported.
- Maximum tokenizer fit: 41.10 seconds; peak RSS 666,132 KiB.
- Validation token counts match the first round exactly; median throughput estimates are lower under the more robust repeated/warmed protocol.

| Vocab | Validation tokens/byte | Validation bytes/token | Median encode throughput |
|---:|---:|---:|---:|
| 1,024 | 0.4261 | 2.347 | 0.789 MB/s |
| 4,096 | 0.2979 | 3.357 | 0.632 MB/s |
| 8,192 | 0.2527 | 3.957 | 0.574 MB/s |
| 16,384 | 0.2183 | 4.581 | 0.528 MB/s |
| 32,768 | 0.1936 | 5.166 | 0.489 MB/s |

From 1K to 32K, validation token count falls by 54.6%, while repeated/warmed median encode throughput falls by about 38.0%. Use this second-round throughput instead of the first round's single-pass figures; do not average measurements from different timing protocols.

The new contiguous-Unicode-script diagnostic shows the Han bucket falling from 0.6847 to 0.2433 tokens/byte between 1K and 32K, and Latin from 0.5061 to 0.2866. These are script-run diagnostics, not language identification: each contiguous script run is encoded independently, cross-script merges are excluded, and Han does not uniquely identify Chinese.

**Conclusion:** the compression trend is reproducible, but neither 32K nor any other capacity is yet selected as optimal. No model was trained. No embedding/output-head parameter cost or equal-compute downstream quality was measured. The selected pilot remains `INTERNAL_RESEARCH_PILOT_ONLY`; production training remains `NOT_APPROVED`.

Next research step: inspect and benchmark tokenizer algorithm scaling before expanding to 64K/128K, and acquire a broader approved corpus snapshot. Then run equal-parameter/equal-compute model comparisons with bits-per-byte/character and independent language-specific generation evaluation. Do not launch production training from this pilot.


## 11. BPE capacity experiment — third cloud round (64K / 128K)

- Workflow [52942285257](https://github.com/hkm665/ADGI-1.0/actions/runs/52942285257) completed successfully on exact code HEAD `8b0336bc696db4b8c5dee7ea04d08e36689b1023`.
- Focused tests, source SHA-256 verification, corpus audit, 7-capacity benchmark and artifact upload passed.
- Artifact ID `18320915603`; SHA-256 `0a58d765532bba1dd97416ca1145e97a6c072a6320dc11862b8a128622a4dd2e`.
- One 128K merge table was fitted on the 2,700-document training split only; smaller capacities are deterministic prefixes. Timing used one warmup and three validation repeats with randomized capacity order.
- 128K fit: 41.3291 seconds, 750,192 KiB peak RSS, 130,812 merges.

| Vocab | Validation tokens/byte | Bytes/token | Median encode throughput |
|---:|---:|---:|---:|
| 1,024 | 0.4261 | 2.347 | 1.144 MB/s |
| 4,096 | 0.2979 | 3.357 | 0.886 MB/s |
| 8,192 | 0.2527 | 3.957 | 0.802 MB/s |
| 16,384 | 0.2183 | 4.581 | 0.734 MB/s |
| 32,768 | 0.1936 | 5.166 | 0.677 MB/s |
| 65,536 | 0.1758 | 5.688 | 0.600 MB/s |
| 131,072 | 0.1644 | 6.084 | 0.634 MB/s |

From 1K to 128K, validation tokens decline about 61.4%. From 32K to 64K, tokens/byte decline about 9.2%; from 64K to 128K, a further 6.5%. Compression gains are diminishing. The 128K throughput being slightly above 64K is a small timing difference, not evidence of faster encoding.

Han script-run tokens/byte: 0.6847 (1K), 0.2433 (32K), 0.2197 (64K), 0.2048 (128K). Latin: 0.5061, 0.2866, 0.2723, 0.2653. These are contiguous Unicode-script diagnostics, not language identification or bilingual quality scores.

No model was trained. Embedding/output-head parameter costs, optimizer state, logits cost, rare-token sample efficiency, fixed-compute quality and generation quality remain unmeasured. The selected OASST1 pilot remains `INTERNAL_RESEARCH_PILOT_ONLY`; production training remains `NOT_APPROVED`. The 128K result is a measured tokenizer point, not a selected optimum.


## 12. Native model vocabulary-cost audit

Repository inspection confirmed the actual bootstrap CLI defaults: 12 layers, width 128, FFN width 352, 4 query heads, 2 KV heads, batch 8, sequence length 768; native model embedding/output weights are tied by default.

A new analytical calculator and unit test were added:
- `scripts/analyze_native_vocab_cost.py`
- `tests/test_native_vocab_cost.py`
- CI workflow [52943763965](https://github.com/hkm665/ADGI-1.0/actions/runs/52943763965), success. It compiled the code, installed CPU PyTorch, verified estimates against actual instantiated model parameter counts, and emitted the baseline capacity table.

| Vocab | Token matrix params (tied) | Total unique model params | Output MACs / token |
|---:|---:|---:|---:|
| 32,768 | 4,194,304 | 6,410,112 | 4,194,304 |
| 65,536 | 8,388,608 | 10,604,416 | 8,388,608 |
| 131,072 | 16,777,216 | 18,993,024 | 16,777,216 |

At batch 8 × sequence 768, raw full-sequence logits contain 201,326,592 elements at 32K, 402,653,184 at 64K, and 805,306,368 at 128K. If materialized as FP32, these correspond to 0.75, 1.50, and 3.00 GiB respectively (half those sizes for BF16/FP16). These are tensor-size calculations, not measured peak memory; gradients, loss intermediates, activations and allocator overhead are additional.

**Interpretation:** 32K → 128K reduces tokenizer validation tokens by about 15.1% on the selected pilot, but triples total unique model parameters in this 128-wide baseline and quadruples full-vocabulary logits elements. Weight tying avoids a duplicate output matrix, but does not avoid the output-distribution cost.

The calculator is deliberately limited to the dense SwiGLU/GQA baseline; it does not silently estimate MoE or LCSI branches. CI verified the analytical parameter count against actual model instances. An isolated CPU FP32 forward/backward/optimizer microbenchmark has now been completed for these three capacities; see Section 13. It does not replace the required GPU/production-shape benchmark or equal-compute held-out learning-quality evaluation. No capacity is selected as optimal.


## 13. Native model forward/backward cost benchmark — completed

The first attempt (workflow run `52943986606`) was invalid: its Python commands failed to import the `adgi` package, while the shell pipeline allowed the `tee` process to mask the failure. The uploaded JSON files were empty. Those outputs were explicitly discarded and are not used below.

The workflow was corrected to set `PYTHONPATH`, enable `set -euo pipefail`, and validate non-empty JSON contents and required result fields before upload. The corrected run completed all three isolated matrix jobs successfully:
- Workflow: [52944446867](https://github.com/hkm665/ADGI-1.0/actions/runs/52944446867), all 3 jobs successful.
- Exact tested HEAD: `1a088be2b313aa6cfeebad9aa5acd3730f8bc814`.
- 32K artifact: `18320253403`, 420-byte ZIP; SHA-256 `7b3431a36129999189ed1ed8cc7f849b7cdb77b6c037e7bb212e75ac34b246f5`.
- 64K artifact: `18321905418`, 419-byte ZIP; SHA-256 `6338bfda0595c5bd7b11dc14b37d5569dfe98d4cf241ee6da5436f6f9634e99c`.
- 128K artifact: `18322020927`, 420-byte ZIP; SHA-256 `f5786b00b85bd4fe0793237d708da9c1845bde9372907bbc2ad5166aa433b42b`.
- All three archives were downloaded and inspected. Each contains a non-empty, parseable JSON result with the requested vocabulary size and required fields.

### Measurement protocol

- Actual ADGI native model: 12 Transformer layers, d_model 128, d_ff 352, 4 query heads, 2 KV heads, tied embedding/output weights.
- CPU, FP32, batch size 1, sequence length 128.
- One warmup optimizer step, then three measured steps; report the median.
- Each vocabulary capacity ran in its own GitHub-hosted runner process to isolate process peak RSS.
- Each step includes forward pass, loss, backward pass, and AdamW optimizer update.
- Inputs are synthetic token IDs, not OASST1 text.

### Results

| Vocabulary | Median step time | Target tokens/s | Peak process RSS | Unique trainable parameters |
|---:|---:|---:|---:|---:|
| 32,768 | 0.12189 s | 1,041.9 | 592.6 MiB | 6,410,112 |
| 65,536 | 0.17129 s | 741.4 | 726.0 MiB | 10,604,416 |
| 131,072 | 0.25584 s | 496.4 | 892.3 MiB | 18,993,024 |

### Interpretation and limitations

Within this specific CPU microbenchmark:
- 32K → 64K: median step time rises about 40.5%, target-token throughput falls about 28.8%, and process peak RSS rises about 22.5%.
- 64K → 128K: median step time rises about 49.3%, target-token throughput falls about 33.0%, and process peak RSS rises about 22.9%.
- 32K → 128K: median step time is about 2.10× as long, target-token throughput is about 52.4% lower, and process peak RSS is about 50.6% higher.

The process RSS includes Python/PyTorch runtime and model/optimizer allocations; it is not a direct measurement of accelerator peak memory. This test uses batch 1 and sequence length 128, whereas the native pretraining CLI baseline uses batch 8 and sequence length 768. It is therefore a controlled directional comparison, not a production memory forecast. Three repeats per capacity are sufficient for an initial systems signal but not a high-confidence performance characterization. The small CPU-only run does not establish GPU scaling, mixed-precision behavior, activation-memory behavior at the production sequence length, or model learning quality.

**Decision:** this benchmark confirms that enlarging the vocabulary materially increases the cost of the current dense full-vocabulary output path, even with tied embeddings. It does not prove that 32K is the best tokenizer: larger vocabularies also shorten sequences, and the tokenizer pilot measured that benefit. The next fair comparison must measure full training steps at realistic batch/sequence settings (including actual accelerator memory if available), then compare held-out bits per byte/character and generation quality under a fixed compute budget. Keep 32K/64K/128K as experimental points; do not hard-code a final capacity from this microbenchmark. OASST1 remains `INTERNAL_RESEARCH_PILOT_ONLY`, and production training remains `NOT_APPROVED`.


## 14. Tokenizer sampling provenance metadata correction

A code review found that the actual tokenizer sample builder uses deterministic document-level UTF-8 byte-proportional allocation. It does not impose per-language quotas. However, the checkpoint metadata incorrectly named the strategy `deterministic_document_language_stratified_byte_budget_v1`. This was a provenance-label defect: it did not change the selected sample bytes, tokenizer merges, or the capacity results above, but it could mislead future checkpoint audits and experiment reproduction.

The metadata identifier is now `deterministic_document_proportional_utf8_byte_budget_v1`. The `sample_bytes_by_language` field remains a coarse diagnostic breakdown only; it is explicitly not a sampling quota or a language-identification claim.

Cloud verification:
- Code commit: `74cfaa16c457b24f36e059e794a10c180817901b`.
- Regression test commit: `6dd1cc3597d9a3f87cc4b68fbba291b451d060cd`.
- Focused CI workflow: [52945060680](https://github.com/hkm665/ADGI-1.0/actions/runs/52945060680), completed successfully.
- Syntax compilation, all `tests.test_native_pretraining_quality` tests, and all `tests.test_native_pretrain_cli` tests passed.
- The existing full tokenizer corpus audit was also triggered by its path filters and is tracked separately; it is not needed to establish the focused metadata-contract result.

No tokenizer sampling algorithm or training behavior was changed in this correction. Existing checkpoints retain their original recorded metadata; this change corrects metadata for newly created checkpoints and does not rewrite historical checkpoint provenance.


### Full corpus-audit workflow follow-up

The accidentally triggered full corpus audit for the code commit completed successfully:
- [Workflow run 52945016817](https://github.com/hkm665/ADGI-1.0/actions/runs/52945016817), head `74cfaa16c457b24f36e059e794a10c180817901b`, conclusion: success.
- Artifact `adgi-tokenizer-corpus-audit-74cfaa16c457b24f36e059e794a10c180817901b` was uploaded (artifact ID `18321132885`).

A second duplicate audit for the regression-test commit `6dd1cc3597d9a3f87cc4b68fbba291b451d060cd` is still running under [workflow run 52945022635](https://github.com/hkm665/ADGI-1.0/actions/runs/52945022635) as of this update. It is redundant for the metadata correction; the focused CI above is the required contract verification. The full-audit workflow path filters have since been narrowed to avoid retriggering this expensive corpus-wide job for unrelated pretraining test edits.


The duplicate full corpus audit for the regression-test commit has now also completed successfully:
- [Workflow run 52945022635](https://github.com/hkm665/ADGI-1.0/actions/runs/52945022635), head `6dd1cc3597d9a3f87cc4b68fbba291b451d060cd`, conclusion: success.
- Artifact `adgi-tokenizer-corpus-audit-6dd1cc3597d9a3f87cc4b68fbba291b451d060cd` uploaded as artifact ID `18321532952`.

Both accidentally triggered corpus audits completed. The metadata contract itself remains verified by focused workflow `52945060680`; the duplicate full audit did not change the metadata correction's scope or justify production training.
