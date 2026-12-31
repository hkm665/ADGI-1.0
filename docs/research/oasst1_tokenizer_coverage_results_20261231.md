# OASST1 Tokenizer Corpus Coverage — Measured Results

Date: 2026-12-31  
Scope: pinned OASST1 3,000-tree bilingual research-pilot extraction  
Status: corpus audit passed; no model training performed; no vocabulary optimum established.

## 1. Reproducible source inventory

The cloud workflow downloaded the pinned OASST1 archive and verified its SHA-256. The preparation step found:

| Measure | Result |
|---|---:|
| Source conversation trees | 10,364 |
| Usable trees after filters | 4,034 |
| Selected trees | 3,000 |
| Selected dialogue documents | 3,000 |
| Train / validation documents | 2,700 / 300 |
| Total UTF-8 bytes | 5,382,657 |
| Training UTF-8 bytes | 4,852,317 |
| Unicode codepoints | 5,062,240 |
| Unique codepoints | 3,608 |
| Hapax codepoints | 731 (20.26% of unique codepoints) |
| Dialogue-marker documents | 2,999 / 3,000 |

The selected trees contain 10,809 English-labelled messages and 1,503 Chinese-labelled messages. There are 2,627 selected trees with English and 373 with Chinese. These counts describe this selected dialogue pilot, not a balanced or comprehensive multilingual corpus.

The Unicode script inventory is strongly Latin-dominant: 3,784,183 Latin codepoints and 145,778 CJK codepoints. Small counts also occur in Cyrillic, Greek, Hebrew, Hiragana, Arabic and several other scripts. Their presence does not constitute adequate training coverage for those languages.

## 2. Confirmed tokenizer-sample distortion and correction

### Original sampler

The first cloud audit measured the old equal-quota `zh/en/other` sampler:

| Coarse character bucket | Training partition | Old 200KB sample |
|---|---:|---:|
| CJK codepoints (`zh` proxy) | 8.02% | 41.21% |
| ASCII Latin letters (`en` proxy) | 70.08% | 40.45% |
| Everything else (`other` proxy) | 21.89% | 18.34% |

This was a sampler-induced distortion, not the source corpus distribution. The old implementation divided the tokenizer budget approximately equally among the active buckets.

Important: `other` is **not a language label**. It includes punctuation, whitespace, digits, symbols, combining marks and non-CJK/non-ASCII-Latin scripts. The buckets are a coarse character-class proxy only.

### Corrected sampler

The branch now allocates sample bytes proportionally across all source text records and selects deterministic UTF-8-safe spans. It does not use fixed language buckets to decide tokenizer exposure.

The corrected cloud audit reported:

| Coarse character bucket | Training partition | Corrected 200KB sample | Difference |
|---|---:|---:|---:|
| ASCII Latin letters | 70.0827% | 70.4325% | +0.3498 pp |
| Everything else | 21.8926% | 21.6980% | -0.1946 pp |
| CJK ideographs | 8.0247% | 7.8696% | -0.1551 pp |

- Requested sample budget: 200,000 bytes.
- Actual complete-UTF-8 sample: 199,719 bytes.
- Sample share of the training partition: 4.116%.
- Sample fragments drawn from 2,699 of 2,700 training documents.
- All sampled fragments decode as valid UTF-8.

The coarse character-bucket distribution now tracks the training partition closely. This verifies the specific sampling correction; it does not prove that a 4.1% sample covers all rare phrases, genres, scripts, or source families.

## 3. Script-level coverage caveat

The corrected sample also tracks the dominant Unicode script mix reasonably closely:

| Script / character class | Training partition | Corrected sample |
|---|---:|---:|
| Latin | 70.10% | 70.45% |
| CJK | 8.32% | 8.12% |
| Whitespace | 16.31% | 16.23% |
| Punctuation | 4.07% | 3.96% |
| Numbers | 0.72% | 0.78% |
| Symbols | 0.41% | 0.43% |

However, the 200KB sample contained no sampled codepoints from several very rare script classes present in the full training partition, including Arabic, Bengali, Cyrillic, Devanagari, Hebrew and Hiragana. Their total source counts are very small in this OASST1 extraction, but this proves that proportional sampling at 4.1% does not guarantee every long-tail symbol or script appears.

The byte-level base vocabulary still losslessly encodes those characters through UTF-8 byte fallback; absence from the BPE sample means the tokenizer did not learn script-specific merges for those examples. This is an encoding-safety guarantee, not equivalent to good representation efficiency or learned language coverage.

The next tokenizer data stage must compare a larger sample or full-training-partition tokenizer build, and separately report long-tail coverage. It must not silently inject an arbitrary language/script quota and call the result representative.

## 4. Full-training-partition audit after adding no-sample mode

The audit workflow now passes `--tokenizer-sample-bytes 0`, which explicitly selects the entire training partition. The full-corpus report confirms:

- Training documents: 2,700 / 2,700.
- Training UTF-8 bytes: 4,852,317 / 4,852,317 (100%).
- Sample fragments: all 2,700 training documents.
- Coarse character-bucket byte shares match exactly because the full partition was used: English proxy 70.0827%, CJK proxy 8.0247%, other-character proxy 21.8926%.
- The full tokenizer training input therefore includes all rare-script occurrences present in this pilot corpus; this does not mean the corpus has enough examples to learn those languages.

The 512-token historical diagnostic was retrained on this full training partition. On the same deterministic 32-document evaluation subsets, it measured 0.566477 tokens/UTF-8-byte on train and 0.503736 on validation; base-byte-token shares were 52.09% and 39.04%, respectively. These are representation diagnostics only, not model learning metrics.

The audit-only step completed in approximately 75 seconds on the GitHub Actions Ubuntu runner. This is a single measured run, not a controlled speedup claim. No model parameters were trained.

Cloud run: `52936388249`, commit `c255ab64af42a22d32a73437baf092dcb92ae67d`, artifact `18317174613`, conclusion `success`. The run compiled the repository, passed tokenizer corpus audit, tokenizer quality/sampling, tokenizer API and pretraining CLI tests, verified the pinned source archive, prepared the pilot corpus and completed the full-partition audit.

## 5. Model-cost sensitivity from the current Transformer configuration

The inspected `NativeTransformerConfig` defaults to `d_model=256` and `tie_embeddings=True`. The token embedding and output projection share one weight matrix when tying is enabled. Therefore the vocabulary-dependent embedding/output parameter count is approximately:

`vocab_size × d_model` when tied, and `2 × vocab_size × d_model` when untied.

| Vocabulary size | Tied, d_model=256 | Tied, d_model=512 | Untied, d_model=256 | Untied, d_model=512 |
|---:|---:|---:|---:|---:|
| 512 | 131,072 | 262,144 | 262,144 | 524,288 |
| 1,024 | 262,144 | 524,288 | 524,288 | 1,048,576 |
| 2,048 | 524,288 | 1,048,576 | 1,048,576 | 2,097,152 |
| 8,192 | 2,097,152 | 4,194,304 | 4,194,304 | 8,388,608 |
| 16,384 | 4,194,304 | 8,388,608 | 8,388,608 | 16,777,216 |
| 32,768 | 8,388,608 | 16,777,216 | 16,777,216 | 33,554,432 |
| 65,536 | 16,777,216 | 33,554,432 | 33,554,432 | 67,108,864 |

These figures are only the vocabulary-dependent embedding/output parameters, not total model parameters. Output-logit computation and activation memory also scale with vocabulary size. The tokenizer capacity sweep must therefore be followed by equal-compute model experiments; lower tokens/byte alone is not sufficient to choose a vocabulary.

## 6. Preliminary full-corpus vocabulary-capacity sweep: 1K–32K (not accepted)

<escape>**Data-integrity warning:**</escape> This first sweep is retained for traceability but is not accepted as a final result. The workflow wrote `corpus-coverage.md` into the same directory that the benchmark recursively loaded as training data. The benchmark therefore reported 3,001 documents instead of the expected 3,000 and included one generated report document. A corrected workflow now separates raw corpus and report directories and verifies the corpus directory contents before benchmarking. The 1K–32K table below is preliminary only; it must not be used to select a tokenizer.

The incremental BPE implementation was benchmarked on the entire 2,701-document training partition (4,853,456 UTF-8 bytes) from the same pinned OASST1 extraction. Each candidate was trained from scratch on the same full training partition. Train and validation token metrics use the same deterministic hash-selected 32 documents per split; all evaluated documents round-tripped exactly.

| Requested / actual vocabulary | Train tokens per byte | Validation tokens per byte | Validation base-byte-token share | Tokenizer training seconds |
|---:|---:|---:|---:|---:|
| 512 / 512 (full-corpus audit control) | 0.566477 | 0.503736 | 39.04% | not isolated in audit step |
| 1,024 / 1,024 | 0.448490 | 0.402231 | 25.90% | 16.73 |
| 2,048 / 2,048 | 0.369397 | 0.334385 | 18.71% | 20.02 |
| 8,192 / 8,192 | 0.254153 | 0.240098 | 10.44% | 25.05 |
| 16,384 / 16,384 | 0.215965 | 0.209001 | 7.55% | 28.14 |
| 32,768 / 32,768 | 0.184594 | 0.185461 | 5.56% | 31.18 |

Relative to the 512 full-corpus control, the 32K tokenizer reduced tokens per UTF-8 byte by approximately **63.2% on the held-out subset** and **67.4% on the train evaluation subset**. The held-out base-byte-token share fell from 39.04% to 5.56%. All 32 held-out documents decoded exactly for every tested capacity.

The largest measured process peak RSS after the candidates was approximately 953,552 KiB (about 931 MiB). The 32K candidate trained in 31.18 seconds on the full 4.85MB training partition in the GitHub Actions runner.

This is strong evidence that 512 was a severe representation-efficiency bottleneck for this pilot corpus. It is **not** evidence that 32K is optimal or that the model's language ability improved by 63.2%. The metric is tokenizer sequence length, not model loss or dialogue quality. The validation sample is 32 dialogue documents, and OASST1 is English-heavy and dialogue-dominated. The curve was still improving at 32K, so the capacity optimum has not been found.

Cloud sweep: run `52937001468`, commit `fb9c1b451c50407809cfc94cdbcccc37105b04db`, artifact `18316834798`, conclusion `success`. It ran the full tokenizer regression suites, full-corpus audit, and the 1K/2K/8K/16K/32K capacity sweep. No neural model was trained.

## 7. Legacy 512 BPE diagnostic

The 512-vocabulary run is retained only to measure the old small-vocabulary configuration. It is not a recommended size, a ceiling, or a model capability baseline.

The audit trained a 512-token Byte-BPE on the corrected 200KB sample. Token metrics were measured on deterministic hash-selected subsets of at most 32 documents per split:

| Metric | Train subset | Validation subset |
|---|---:|---:|
| Documents sampled | 32 | 32 |
| UTF-8 bytes sampled | 38,284 | 47,239 |
| Tokens per UTF-8 byte | 0.575201 | 0.506636 |
| Base byte-token share | 53.3445% | 37.8264% |

These are tokenizer-only diagnostics on small document subsets. They are not full-corpus totals, do not compare larger vocabularies, and do not measure model learning or generation quality.

## 8. Rights and research boundary

The source manifest declares:
- source revision: `a2c461b87baf5f2c581c20ca75d13d4e7b21c5cb`;
- archive SHA-256: `2a9a8fd343e9b28e04a895a669d3253f82d93e9c174d440199ae19d5fafbdff7`;
- declared license: Apache-2.0;
- training eligibility: `INTERNAL_RESEARCH_PILOT_ONLY`;
- production training eligibility: `NOT_APPROVED`.

No production training was started. The audit workflow uploaded aggregate reports and manifests only, not the raw dialogue corpus.

## 9. Engineering conclusions

1. The former equal language-bucket tokenizer sampler materially distorted the data distribution. The byte-proportional replacement corrected this measurable problem.
2. The present OASST1 subset is a small, dialogue-dominated, English-heavy pilot. It is not a sufficient general-purpose pretraining corpus.
3. The historical 200KB tokenizer sample covered only 4.116% of training bytes. The current audit workflow can instead use the entire training partition; positive sample budgets remain available for larger corpora.
4. The prior full-rescan BPE implementation has been replaced on this branch with incremental pair-count updates and rank-heap encoding. Randomized reference-equivalence tests and cloud regression suites passed; larger-capacity runtime and memory still require measurement.
5. Vocabulary capacity must remain a measured variable. The next sweep must include candidates well beyond 512, but no fixed alternative size should be declared sufficient in advance.
6. The 3-million-record MTC plan is a future task/capability-evaluation target, not an existing general-language pretraining corpus.

## 10. Exact cloud evidence

- Legacy equal-quota audit: run `52932950432`, commit `bcc351130942197e17c309b09911883aa5940763`, artifact `18315528546`.
- Corrected byte-proportional audit: run `52933609804`, commit `399c343d5abd5d7bb65d95bb25921168009fba54`, artifact `18315449338`, conclusion `success`.
- Final full-regression audit: run `52934324583`, commit `d5d7fd9e5398bcd61d6f5e340e20f7e4ce6ab106`, artifact `18317142604`, conclusion `success`. It also ran the tokenizer corpus audit, tokenizer quality/sampling tests, tokenizer API tests, and pretraining CLI tests.
- Full-training-partition audit with incremental BPE: run `52936388249`, commit `c255ab64af42a22d32a73437baf092dcb92ae67d`, artifact `18317174613`, conclusion `success`.
- Full-corpus 1K–32K capacity sweep: run `52937001468`, commit `fb9c1b451c50407809cfc94cdbcccc37105b04db`, artifact `18316834798`, conclusion `success`.
- Workflow steps included compile/test contracts, pinned source download and SHA verification, corpus preparation, audit-only execution and artifact upload. No training job exists in this workflow.

Artifact links:
- [Original sampler audit](https://github.com/hkm665/ADGI-1.0/actions/runs/52932950432/artifacts/18315528546)
- [Corrected proportional-sampling audit](https://github.com/hkm665/ADGI-1.0/actions/runs/52933609804/artifacts/18315449338)
- [Final full-regression audit](https://github.com/hkm665/ADGI-1.0/actions/runs/52934324583/artifacts/18317142604)
- [Full-training-partition audit](https://github.com/hkm665/ADGI-1.0/actions/runs/52936388249/artifacts/18317174613)
- [Full-corpus 1K–32K capacity sweep](https://github.com/hkm665/ADGI-1.0/actions/runs/52937001468/artifacts/18316834798)

## 11. Next work

1. **Completed:** final report schema and regression workflow now explicitly label `other` as a character bucket, not a language; run `52934324583` passed.
2. Expand the rights-cleared corpus inventory beyond dialogue; do not promote OASST1 to production use without separate approval.
3. **Corrected capacity sweep pending:** rerun the 1K–32K and 32K–128K comparisons with strict separation between corpus and report directories; do not accept the earlier 3,001-document results.
4. Add more robust held-out script/genre breakdowns and bits-per-byte reporting; include exact corpus fingerprints and the model-cost scenarios already documented.
5. Only after tokenizer-only comparisons on a sufficiently broad rights-cleared corpus are sound, run equal-compute model experiments and independent human-readable generation evaluation.
