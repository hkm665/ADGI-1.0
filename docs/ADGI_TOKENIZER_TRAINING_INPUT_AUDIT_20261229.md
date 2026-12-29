# ADGI tokenizer training-input audit — 2026-12-29

## Decision

The production pretraining CLI does **not** use the 260-token `ByteTokenizer` as its normal fresh-training tokenizer. Its fresh-training path trains `ByteBPETokenizer` with a default requested vocabulary of **32,768**. The 260-token byte tokenizer remains used by engineering tests and compatibility/resume paths.

However, the current default BPE training sample budget is only **200,000 UTF-8 bytes** (`--tokenizer-sample-bytes`). That is a material unresolved risk for a 32,768-entry vocabulary: the requested vocabulary size is not evidence that the trained merge table contains useful, well-supported units across the intended communication domains. The BPE trainer can stop before reaching the requested size when pair frequencies fall below its minimum threshold; even when it reaches the size, a small or unrepresentative sample can bias merges.

**Do not claim the tokenizer is adequate merely because the CLI defaults to 32K. Do not change the sample budget by guesswork.** The actual merge count, token utilization, bytes/token, language/domain coverage, and encode/decode round-trip must be measured on an approved, frozen corpus.

## Repository evidence

- `adgi/native_pretrain.py` sets `--tokenizer-vocab-size` default to `32768`.
- The same parser sets `--tokenizer-sample-bytes` default to `200000`.
- On a fresh run, `_build_tokenizer_corpus` samples from the training split only, then `ByteBPETokenizer.train(..., vocab_size=args.tokenizer_vocab_size)` builds the merge table.
- Resume/checkpoint paths restore the exact tokenizer metadata and reject model/tokenizer vocabulary mismatches.
- `tests/test_native_pretrain_cli.py::test_native_pretrain_defaults_to_32k_tokenizer_target` verifies only the requested target value. It does not verify actual trained vocabulary size, merge utilization, compression, or multilingual fairness.
- `ByteTokenizer.vocab_size=260` is a byte-level fallback and is not the fresh-run default BPE path.
- The existing synthetic tokenizer benchmark is not suitable for selecting production settings; its own report warns that repeated templates distort compression.

## What remains unverified

1. Actual number of BPE merges learned from a real, rights-approved communication corpus.
2. Effective vocabulary utilization and frequency distribution (including dead/rare merges).
3. English bytes/token and token-length distribution by conversational function (short turns, long explanations, multi-turn context).
4. Chinese coverage and bytes/token if/when bilingual training is in scope.
5. Tokenizer train-time and encode throughput at realistic corpus scale.
6. Whether 32K is the right target versus 16K, 32K, 48K, or 64K for the approved corpus and model parameter budget.
7. Whether the 200KB sample budget yields stable merges across independent document samples/seeds.

## Required next experiment

After exact-source rights/privacy approval and a frozen training-only corpus manifest:

- Fit candidate tokenizers on the same training-only source split, never on validation/test.
- Compare requested vocabularies 16,384 / 32,768 / 49,152 / 65,536 and tokenizer sample budgets 0.2MB / 2MB / 20MB / full eligible training split (subject to compute).
- Use at least three deterministic sample seeds for the sample-budget comparison.
- Report actual vocab size, merge count, token frequency quantiles, unused/rare merge counts, tokens per UTF-8 byte, bytes per token, exact round-trip failures, training time, and encode throughput.
- Stratify results by dialogue source, short/long turn, question/answer/feedback/explanation, and language.
- Select settings using held-out token efficiency and downstream dialogue quality/compute trade-offs, not vocabulary size alone.

The first experiment should be an isolated tokenizer study, not a model training run. Freeze the selected tokenizer metadata and fingerprint before model initialization.

## Current gate

The audited candidate corpora remain `NOT_APPROVED`; therefore this experiment is specified but **not run**. No corpus text from unapproved sources is used to train a tokenizer. No formal pretraining is authorized by this note.
