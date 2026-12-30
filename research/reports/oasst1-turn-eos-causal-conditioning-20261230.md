# OASST1 assistant-target causal conditioning audit

**Status:** completed data-window audit; no new model training performed by this audit.

## Provenance

- Training workflow: `52418373500`
- Training artifact: `18105901211`
- Audit workflow: `52721222123`
- Audit artifact: `18229020287` (four raw JSON reports for 128/256/512/1024-token windows)
- Audit commit: `6dd1bbed59d07bf2613cc95565f7e71e9f735f66`
- Dataset: OpenAssistant/OASST1 revision `a2c461b87baf5f2c581c20ca75d13d4e7b21c5cb`
- Source archive SHA-256: `2a9a8fd343e9b28e04a895a669d3253f82d93e9c174d440199ae19d5fafbdff7`
- Checkpoint: 12-layer, 2,346,880 parameters, random initialization, tokenizer vocabulary 1,024, trained with `max_seq_len=128`.
- Exact split reproduced with seed 17 and validation fraction 0.1. The audit's train and validation document-ID fingerprints matched the training report: 2,700 training documents and 300 validation documents. Validation documents were excluded from the audited training counts.

## Method

For each assistant answer target token, the audit reconstructed the actual next-token training block. With block length (L), the block stride is (L-1); a target at global token index (t) is predicted from the causal prefix in the block beginning at `floor((t-1)/(L-1))*(L-1)`.

The audit measures how much of the immediately preceding matching User message is still present in that causal prefix. The archived training artifact predates `assistant_turn_start_offsets`: it contains authoritative `assistant_turn_end_offsets`, while the assistant header is located by role-marker parsing inside each bounded turn segment. This prevents role-like strings in assistant answer bodies from extending or splitting the preceding turn, but a quoted `Assistant:` header inside a user message remains a rare parser limitation. The newer corpus-preparation path now emits both start and end offsets, and the turn-anchored dataset uses those exact offsets; a future audit on that new corpus artifact can remove this legacy-artifact caveat.

The 256/512/1024 rows below are **counterfactual data-window audits** over the same training documents and tokenizer. They measure how much question content would remain visible if the data were segmented at those lengths; they are not model evaluations and do not claim that the 128-token checkpoint can use those longer contexts.

## Context-length comparison

| Hypothetical block length | Mean fraction of matching user content visible per answer target | Targets with any user content visible | Targets with the full user message visible |
|---:|---:|---:|---:|
| 128 | 14.62% | 17.48% | 12.80% |
| 256 | 31.58% | 34.17% | 29.62% |
| 512 | 56.98% | 58.79% | 55.61% |
| 1024 | 82.15% | 83.06% | 81.38% |

All four runs covered the same 5,074 assistant turns and used the same exact 2,700-document training split.

## Why 128-token windows fail on long answers

At the actual training window length of 128:

| Assistant answer length | Turns | Assistant target tokens | Mean user-content visibility |
|---|---:|---:|---:|
| 1–32 tokens | 426 | 7,940 | 86.60% |
| 33–64 tokens | 440 | 20,967 | 80.16% |
| 65–127 tokens | 653 | 61,988 | 65.68% |
| 128–255 tokens | 944 | 176,910 | 34.23% |
| 256+ tokens | 2,611 | 1,660,018 | 9.46% |

The 256+ group accounts for 51.46% of assistant turns and 86.11% of assistant answer target tokens. Only 11.66% of its answer target positions have any matching user-message content in the causal prefix.

## Conclusion and next experiment

The current sequential 128-token block construction is a major data-objective defect for dialogue learning: most assistant answer targets, especially in long answers, are trained as continuation tokens after the matching user message has fallen out of the model's causal context. This can plausibly contribute to generic continuation behavior and weak prompt conditioning. It does **not** by itself prove the sole cause of repetition or explain every generation failure.

Next, implement and test a turn-anchored training-window path that retains a bounded user-question prefix and recent assistant-answer history for every answer chunk, with labels masked on conditioning-only prefix tokens. Compare it against a 512-token sequential-window baseline using the same train/validation split, tokenizer, initialization policy, and held-out dialogue evaluator. Do not launch another long run until the new data path and loss-mask contracts pass cloud regression.


## Turn-anchored data path implementation

A separate `turn_anchored` mode is now implemented without changing the default sequential mode:

- Uses the corpus's authoritative assistant-turn start/end offsets to identify the actual assistant header.
- Retains up to 64 tokens of the current conversation prefix and up to 16 tokens of recent answer history in each chunk.
- Chunks long answers so every assistant target chunk is preceded by that bounded context.
- Masks conditioning-prefix labels with `-100`; only assistant response tokens and the turn EOS contribute to the loss.
- Exposes `--dialogue-windowing turn_anchored`, `--question-context-tokens`, and `--answer-history-tokens` in the pretraining CLI.
- Cloud regression passed for dataset construction, multi-turn history, target-token coverage, label masking, model loss, dataloader integration, and CLI wiring in run `52721222123` (156 tests total).
- An end-to-end one-epoch CLI smoke test trained a tiny model from random initialization with this mode and verified the checkpoint's corpus manifest records the assistant-only loss policy.

**Training status:** this new data mode has passed cloud tests but has not yet been used for a full model training run. The existing 512-token sequential-window baseline is being trained separately.

## Authoritative turn-boundary metadata and latest regression

The corpus preparation step now emits both `assistant_turn_start_offsets` and `assistant_turn_end_offsets` for every retained User/Assistant pair. It rejects non-alternating paths rather than silently treating an orphaned Assistant message as a new turn. The loader validates that each start offset points exactly to an `Assistant:` header, and the corpus fingerprint includes the new metadata.

The turn-anchored dataset uses those offsets to avoid confusing role-like text inside a question with the actual Assistant header. It tokenizes the prompt/header and answer body separately, excludes the formatting newline from answer targets, and keeps that newline in conversation history. Conditioning-prefix labels remain masked; assistant answer and EOS targets are supervised.

- Latest focused cloud regression: workflow `52723820688`, conclusion **success**.
- Tests executed: **161 passed**, including corpus preparation, start/end offset validation, turn-anchored chunking, multi-turn history, prefix masking, exact question-visibility accounting, model loss, EOS weighting, and CLI integration.
- The dataset defaults remain `question_context_tokens=64`, `answer_history_tokens=16`. The prepared controlled training configuration selects `max_seq_len=512`, `question_context_tokens=160`, and `answer_history_tokens=32`; this keeps full questions up to roughly 150 tokens in the prompt suffix while retaining recent answer history.
- The separate 512-token sequential baseline run `52718356770` is still in progress. No turn-anchored model training result is claimed yet.

## EOS objective imbalance

On the exact 2,700-document training split, the sequential-window audit counted 5,074 EOS targets among 2,239,866 next-token targets (0.227%). In the assistant-only turn-anchored objective, the same 5,074 EOS targets are among 1,927,823 assistant targets (0.263%). EOS remains a rare target even after masking user-message loss.

The training code now supports an explicit EOS target multiplier while preserving the default weight of 1.0. A multiplier of 20 would make EOS account for approximately 5.0% of the weighted token-loss mass in the assistant-only target distribution; this is a mathematical estimate, not a measured model improvement. It will be evaluated separately after the unweighted turn-anchored baseline, so context/target masking and EOS weighting are not confounded.

## Turn-anchored question-budget simulation

A second cloud audit (workflow `52722564611`, artifact `18229017078`) measured question visibility under the turn-anchored suffix policy on the exact 2,700-document training split. With a 512-token maximum sequence and 16 answer-history tokens:

| Question-context budget | Mean question content visible | Full question visible | Any question content visible |
|---:|---:|---:|---:|
| 64 | 87.62% | 68.85% | 100% |
| 128 | 96.15% | 90.28% | 100% |
| 160 | 97.22% | 93.48% | 100% |
| 256 | 98.54% | 96.69% | 100% |
| 384 | 99.15% | 97.97% | 100% |

The 128-token budget already preserves some current-question content for every assistant target position and the full question for about 90% of targets. At 160 tokens, mean visibility rises to 97.22% and full-question visibility to 93.48%, with 7,898 windows versus 7,714 at 128 and 8,722 at 256 (all with 16 answer-history tokens). The planned 160-token question budget is therefore a compute/context compromise; the final training audit will measure the exact 160/32 configuration on the regenerated corpus with authoritative start offsets.

These are dataset-window measurements, not model-quality measurements. The audit source artifact predates the new start-offset field, but the 5,074 assistant-turn count matched the exact training split; the next training workflow additionally validates and uses authoritative start offsets.

## Precision path in the current CPU runs

The native model is created with PyTorch's default `float32` parameters, and the training loop contains no autocast, GradScaler, FP16, or BF16 conversion. The current 512-token sequential baseline therefore runs forward, loss, and backward in FP32 on CPU. No claim is made that FP32 is 4x slower; a precision-speed comparison has not yet been run and should be benchmarked separately on supported hardware.

## Controlled execution order

1. Complete the 512-token sequential-window baseline from random initialization and retain its checkpoint, validation history, and held-out generation outputs.
2. Train the same 12-layer/128-dimension/1024-vocabulary configuration from random initialization with turn-anchored assistant-only targets, 512-token windows, 160 question-context tokens, 32 answer-history tokens, and EOS weight 1.0.
3. Compare held-out generation with identical prompts, decoding settings, and seeds. Treat validation losses as non-comparable across sequential and assistant-only objectives; prioritize answer relevance, repetition, UTF-8 validity, EOS termination, and max-token truncation.
4. Only after the unweighted turn-anchored result, test EOS weighting as a separate objective ablation. Do not combine it with vocabulary or model-width changes in the same run.

## Exact turn-anchored target audit

The focused cloud workflow `52725040449` completed successfully and uploaded the exact target audit (`turn-anchored-target-audit.json`) plus the matching question-visibility audit. On the 2,700-document training split, with 512 max sequence length, 160 question-context tokens, and 32 answer-history tokens:

- 5,074 assistant turns produced exactly 5,074 EOS targets.
- 7,980 turn-anchored blocks contain 1,927,824 assistant target tokens, including EOS.
- The flattened target-token sequence exactly matches the independently tokenized assistant response bodies plus one EOS per turn; dataset target counts also match.
- 938,282 conditioning-prefix input tokens are masked from loss; no prefix token is supervised.
- Mean question-content visibility is 97.22%; full-question visibility is 93.48%; every assistant target position retains at least some current-question content.
- The exact audit source was the existing training artifact, whose JSONL predates authoritative start offsets; the next training workflow regenerates the same selected trees and uses validated start offsets before repeating the audit.

This is a data/objective correctness result, not a trained-model quality result.

The 512-token sequential audit produced 5,790 windows on the same training split; the 160/32 turn-anchored dataset produces 7,980 blocks, about 37.8% more blocks. This is the measured compute-side cost of repeatedly presenting the current question and recent answer history while supervising only assistant responses. It is a deliberate tradeoff, not a free context improvement.
