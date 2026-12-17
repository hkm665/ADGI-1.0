# ADGI tokenizer benchmark baseline — 2026-12-17

## Purpose and limits

This is a reproducible engineering baseline, not a production tokenizer selection.
The experiment uses a deterministic synthetic corpus spanning Chinese, English,
Python, JSON, tables, SQL/C++, whitespace, numbers, and line endings. It contains
repeated templates and therefore overstates compression for repeated structures.
It does not represent a licensed production corpus or held-out language-quality
evaluation.

Environment: Python 3.13.5, SentencePiece 0.2.1, PyTorch is not involved.
Corpus: 500 generated records, 81,148 UTF-8 training bytes, 16,172 UTF-8 test
bytes. Both tokenizers use a 260-token byte base and exact UTF-8 round-trip was
verified. SentencePiece used Unigram, byte fallback, identity normalization,
no dummy prefix, and no whitespace collapsing. SentencePiece's actual vocabulary
may be smaller than requested when `hard_vocab_limit=false`.

## Measured baseline

The first measurement used the original ADGI sequential full-sequence merge
encoder. A heap-based ranked-merge encoder was then implemented and checked
against the original algorithm on fixed multilingual/code/whitespace cases plus
20 deterministic randomized strings.

| Backend | Requested / actual vocab | Train seconds | Median encode seconds | Test bytes / token | Exact round-trip |
|---|---:|---:|---:|---:|---|
| ADGI byte-BPE, original encoder | 512 / 512 | 1.853 | 0.2725 | 2.337 | yes |
| ADGI byte-BPE, heap encoder | 512 / 512 | 1.874 | 0.01952 | 2.337 | yes |
| SentencePiece Unigram + byte fallback | 512 / 512 | 0.042 | 0.0016 | 1.958 | yes |
| ADGI byte-BPE, original encoder | 1024 / 1024 | 3.591 | 0.4690 | 18.674 | yes |
| ADGI byte-BPE, heap encoder | 1024 / 1024 | 3.360 | 0.02144 | 18.674 | yes |
| SentencePiece Unigram + byte fallback | 1024 / 879 | 0.031 | 0.0014 | 2.065 | yes |

The optimized ADGI encoder reduced median encode time by approximately 14.0x at
vocabulary 512 and 21.9x at vocabulary 1024 on this test. It preserves the exact
legacy merge order and token IDs; it does not change training merges or model
vocabulary identity.

## Interpretation

1. The original Python encoder repeatedly scanned the complete token sequence
   once per merge. A rank/position heap with lazy invalidation removes those
   repeated full scans. This is a safe implementation optimization, not a new
   tokenization algorithm.
2. SentencePiece is still materially faster in this small CPU experiment. It
   should remain a serious comparison candidate, but it is not automatically
   selected: it produces more tokens per byte here at vocab 512 and the synthetic
   repeated corpus distorts the vocab-1024 compression result.
3. The very high 18.674 bytes/token for ADGI vocab 1024 is a warning about the
   synthetic template-heavy sample, not evidence of real-world compression.
4. Training speed for ADGI byte-BPE remains a concern: pair counts and all
   sequences are recomputed for every merge. The encode optimization does not
   solve large-corpus tokenizer training cost.
5. The benchmark does not establish semantic quality, multilingual fairness,
   code quality, or a production vocabulary size.

## Decision

Keep byte fallback and exact reversible offsets as invariants. Retain the heap
encoder optimization after equivalence tests. Do not select a production vocab
size or replace ADGI's tokenizer based on this synthetic run.

Next gate: run the committed benchmark harness on a legally usable, source-
manifested corpus with disjoint train/validation/test families. Compare at least
512, 1K, 2K, and a production-scale vocabulary candidate; include real Chinese,
English, additional languages, code, JSON, numbers, and whitespace. Measure
training throughput, warm/cold encode throughput, bytes/token by domain,
vocabulary utilization, exact offsets and round-trip, embedding/output-head
parameter cost, and held-out task quality. A Rust-backed BPE implementation
should be added to that comparison when the optional `tokenizers` package is
available.

Reproduce with:

```bash
python scripts/benchmark_native_tokenizers.py \
  --documents 500 --vocab-sizes 512 1024 --repeats 3 \
  --output tokenizer-benchmark.json
```
