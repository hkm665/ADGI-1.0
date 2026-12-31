# Tokenizer capacity diagnostic plan (2026-12-31)

## Question

Does increasing the byte-level BPE vocabulary from 1,024 to 2,048 or 4,096 materially reduce tokenization cost for Chinese and English, and does the tokenizer remain lossless on held-out documents?

This is a measurement experiment only. It does not train model weights or change the production tokenizer.

## Controls and isolation

- Source corpus: the exact OASST1 pilot `documents.jsonl` artifact from Actions artifact ID `17852282624` (the 10-epoch native 12-layer pilot).
- Document split: the repository's deterministic `split_text_documents` function, validation fraction 0.1, seed 17.
- Tokenizer fit: training documents only. Validation documents are passed only to the metric routine after each tokenizer is fitted.
- Tokenizer sample: 200,000 UTF-8 bytes, seed 17, using the existing deterministic language-stratified sample builder.
- Compared vocabulary sizes: 1,024 / 2,048 / 4,096.
- Sequence-length accounting: 256 tokens, reported as approximate fixed-width training blocks.
- Same tokenizer sample is reused for all vocabulary sizes; no CrossWOZ records or evaluation prompts are used for fitting.

The script records train/validation document fingerprints, zero-overlap document-ID assertion, sample SHA-256, actual vocabulary/merge count, fit duration, serialized tokenizer metadata size, and per-language train/validation metrics.

## Metrics

For Chinese, English, and other-language documents separately:
- UTF-8 bytes and Unicode characters.
- Content token count (excluding BOS/EOS).
- Bytes/token, characters/token, tokens/character.
- Per-document token-length mean/median/p95.
- Approximate 256-token block-length mean/median/p95 and block count.
- Strict UTF-8 encode/decode round-trip failures.

A strict round-trip failure is a tokenizer correctness failure. A reduction in tokens/character is an encoding-efficiency improvement only; it is not evidence of better semantic learning or generation.

## Cloud execution

Workflow: `.github/workflows/native-tokenizer-capacity-diagnostic.yml`

- Workflow run: `52896018142`
- Trigger: push on the isolated diagnostic branch.
- First run: `52896018142` failed during focused-test imports, before downloading the corpus or fitting any tokenizer.
- Root cause: eager `adgi` package initialization imported `adgi/induced_language_grounding.py`, which contained a malformed nested-quote f-string. The existing `is_cjk` value was already computed immediately above the malformed expression.
- Fix committed on the diagnostic branch: replace the malformed expression with `f'is_cjk={is_cjk}'`; add this dependency to compile checks and workflow path filters.
- The initial failed run is not counted as validation. A subsequent run passed the focused tokenizer diagnostic test but failed artifact extraction because it referenced the checkpoint-only artifact `18236851957`, which contains no corpus documents.
- The correct pinned corpus artifact is `17852282624` from run `51788677597`; its archive contains `documents.jsonl`, `source-manifest.json`, and the original pilot checkpoint.
- A CJK feature range check in the imported grounding module also contained an over-escaped Unicode range. It has been corrected and a regression test added; the current workflow runs that test as well.
- Corrected run `52904793943` passed compilation, both focused tests, and corpus download, then exposed that direct script execution lacked the repository root on `sys.path`. The CLI now resolves the repository root itself, and a subprocess smoke test invokes it from a separate working directory.
- A further smoke-test failure was caused by the test fixture writing literal `\\n` characters rather than JSONL line breaks; the fixture was corrected.
- The original tokenizer encoder rescans the full token sequence once per merge, making full-corpus measurement at 4K vocabulary unnecessarily expensive. The diagnostic now uses a local heap-based encoder that preserves lowest-rank-first merge order. A regression test compares its token IDs exactly against the existing reference encoder on bilingual, repeated-pattern, and mixed samples.
- Latest run `52905132216` has passed compilation and all focused tests; corpus artifact download is in progress. The full vocabulary comparison and uploaded artifact are still pending.
- Output artifact (pending): `adgi-tokenizer-capacity-diagnostic`

## Decision rules

1. Reject any vocabulary size with a nonzero strict round-trip failure.
2. Compare Chinese and English independently; do not select a tokenizer based on aggregate averages.
3. Report actual fit time and metadata size alongside compression. A larger vocabulary is not automatically preferable.
4. This experiment does not compare model widths or training quality. Once tokenizer capacity is measured, a subsequent from-scratch training comparison must hold corpus, split, model architecture, sequence length, optimizer, and token budget fixed, and must report per-language validation and blind generation quality.
5. Do not continue training the existing failed 1,024-vocabulary checkpoint as a substitute for this controlled comparison.

## Status

Implementation has been committed to `chatgpt/tokenizer-capacity-diagnostic-20261231`. No merge, release, or deployment has occurred.


## Measured results (Actions run 52905132216)

The exact-HEAD cloud run completed successfully. Artifact: `adgi-tokenizer-capacity-diagnostic` (artifact ID `18305716951`).

### Integrity and split checks

- Corpus documents: 4,047; train: 3,642; validation: 405.
- Train/validation document-ID overlap: 0.
- Tokenizer fit partition: `train_only`.
- Sample: exactly 200,000 UTF-8 bytes; seed 17; SHA-256 `7000df1811cd3744e218f3f40e61d28c8f46baafa097ef1ec32d7a9bac4ba348`.
- Actual vocabularies matched requested sizes: 1,024 / 2,048 / 4,096.
- Strict UTF-8 round-trip failures: zero for every language and every vocabulary size on both train and validation partitions.

### Held-out validation results

| Vocabulary | Chinese chars/token | Chinese content tokens | English chars/token | English content tokens | Fit seconds | Metadata bytes |
|---:|---:|---:|---:|---:|---:|---:|
| 1,024 | 0.8194 | 20,704 | 2.0785 | 330,497 | 14.44 | 7,618 |
| 2,048 | 1.0101 | 16,794 | 2.4701 | 278,100 | 30.39 | 17,955 |
| 4,096 | 1.1768 | 14,415 | 2.8872 | 237,924 | 57.45 | 39,304 |

Relative to 1,024, the 2,048 tokenizer reduced held-out content-token count by 18.9% for Chinese and 15.9% for English. The 4,096 tokenizer reduced it by 30.4% for Chinese and 28.0% for English. Moving from 2,048 to 4,096 provided a further 14.2% Chinese and 14.4% English token reduction (based on the 2,048 counts).

The held-out language slices contain 32 Chinese documents and 373 English documents. Chinese estimates therefore have substantially higher sampling uncertainty; these figures are corpus-specific tokenizer measurements, not a broad multilingual benchmark.

### Model parameter and resource implications

With a tied input/output embedding table and `d_model=128`, embedding parameters are `vocab_size × 128`:

| Vocabulary | Tied embedding parameters | Delta vs 1,024 |
|---:|---:|---:|
| 1,024 | 131,072 | 0 |
| 2,048 | 262,144 | +131,072 |
| 4,096 | 524,288 | +393,216 |

These deltas are modest relative to the approximately 2.35M-parameter 12-layer pilot, but the tokenizer metadata and vocabulary-dependent logits/softmax computation also grow. The diagnostic measured metadata size, not end-to-end training throughput or peak memory.

### Interpretation and next experiment

- 1,024 is an avoidable bottleneck for this bilingual corpus: the larger vocabularies encode held-out Chinese and English more compactly, with exact UTF-8 round trips preserved.
- 4,096 is the strongest compression result among the tested sizes. 2,048 is an intermediate trade-off with lower metadata and a smaller vocabulary-dependent output layer.
- This does **not** prove that 4,096 produces better language modeling, lower validation loss, more readable generations, or better dialogue. A larger vocabulary changes the prediction problem and may alter optimization dynamics.
- Do not simply resume the failed 1,024-vocabulary checkpoint or change only the tokenizer under its existing weights.
- Next, run a controlled from-scratch comparison using identical train/validation documents, data order policy, model depth/width, context length, optimizer schedule, and a clearly stated compute/token budget. Compare at least 2,048 and 4,096; include 1,024 only as a diagnostic control if budget allows. Report per-language validation loss/perplexity, UTF-8 validity, blind held-out prompt generations, repetition/collapse measures, and actual tokens/sec / peak memory. Keep initialization random and independent for each tokenizer.
- Given the tiny Chinese validation slice, add a larger independently sourced Chinese held-out corpus before making any general bilingual capability claim. Do not use it for tokenizer fitting or training.

### Status correction

Run `52905132216` and artifact `18305716951` are complete and successful; the earlier pending status above is superseded by this measured-results section. PR #372 remains Draft/Open/Unmerged. No model weights were changed by this diagnostic.
