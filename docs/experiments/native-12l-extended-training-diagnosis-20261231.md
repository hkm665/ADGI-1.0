# Native 12-layer pilot: extended-training diagnosis (2026-12-31)

## Scope and evidence

This note records the completed 12-layer OASST1 pilot extension. It is a small from-scratch research pilot, not an approved production corpus or a usable general dialogue model.

- Model: 12 layers, d_model 128, 4 query heads / 2 KV heads, d_ff 352, max sequence length 256.
- Tokenizer: UTF-8 byte-level BPE, vocabulary 1,024.
- Parameter count: 2,346,880.
- Training: resumed the exact epoch-5 checkpoint for five more epochs.
- Resume integrity: optimizer, RNG, and data-source state restoration flags all true; data-source preflight performed.
- Final state: epoch 10, global_step 35,840.

## Training trajectory

| Epoch | Train loss | Validation loss |
|---:|---:|---:|
| 5 | 2.2158 | 2.7733 |
| 6 | 2.0935 | 2.7707 |
| 7 | 2.0191 | 2.7754 |
| 8 | 1.9642 | 2.7794 |
| 9 | 1.8936 | 2.7758 |
| 10 | 1.8628 | 2.7937 |

The additional training reduced training loss but did not improve the final validation loss. Epoch 6 was marginally better than epoch 5; subsequent epochs were worse, and epoch 10 was the worst of the final five. This is evidence against simply extending this same training run.

## Language imbalance and generation findings

The source manifest selected 15,118 English messages and 1,503 Chinese messages (3,674 English trees and 373 Chinese trees). The training sampler uses inverse-square-root language sampling; the report estimates 18.3% of sampled target tokens as Chinese and 72.2% as English.

The final validation set remains strongly imbalanced by token count:
- Chinese: 20,267 target tokens, loss 5.8212.
- English: 329,366 target tokens, loss 2.5979.
- Mixed: 1,204 target tokens, loss 4.8569.
- Other: 769 target tokens, loss 3.6490.

Thus the aggregate validation loss conceals a major Chinese weakness. The per-language metrics must be treated as first-class gates, not optional diagnostics.

The first 50-sample CrossWOZ blind artifact contained no empty continuations, but 22/50 outputs contained the UTF-8 replacement character U+FFFD. Manual inspection found widespread malformed text, topic drift, and incoherence. This is a failed generation-quality result, not a pass.

## Evaluation provenance limitation

The first CrossWOZ preparation run was executed from commit `ebd23a3`, before the corrected overlap filter was added. Its manifest claimed substring filtering, but the code only excluded exact normalized full-text hash matches. Therefore the first 50-sample blind artifact must not be described as a strictly independent held-out evaluation.

A separate branch, `chatgpt/crosswoz-overlap-audit-20261230`, implements normalized exact-document plus contiguous-character-shingle overlap detection (48-character default) and regression tests. The real-data audit completed successfully: 4,047 pilot documents indexed, 6,441,421 shingles built, 3,089 CrossWOZ records retained across 494 dialogues, and zero records excluded for detected long contiguous overlap. Manual near-duplicate review remains required; this filter cannot prove semantic independence.

## Research decision

1. Do not continue training this same checkpoint merely to increase epoch count.
2. Do not infer that adding layers alone will solve the observed failure.
3. Preserve this checkpoint and reports as a negative/diagnostic baseline.
4. Before the next training run, measure tokenizer behavior on Chinese and English separately (bytes per token, characters per token, unknown/invalid decode behavior, and UTF-8 boundary validity) for multiple vocabulary sizes.
5. Design the next controlled experiment so only one major factor changes at a time. A tokenizer-vocabulary comparison should keep the corpus, split, architecture depth/width, sequence length, optimizer, and token budget fixed as far as technically possible. Report per-language validation loss and generation validity/quality.
6. Enrich the Chinese corpus only with source- and license-verified material; report language-specific document, message, and target-token counts. Do not use CrossWOZ test data for training.

## Status

- Extended training run: completed successfully as a compute job; model-quality gate: failed.
- Initial CrossWOZ blind generation: quality gate failed and independence claim invalidated by the old overlap filter.
- Corrected real-data overlap audit and regenerated blind artifact: completed successfully; 50 blind outputs regenerated, with the same 22/50 U+FFFD incidence. This confirms the malformed-generation result persists after the corrected overlap check.
- No merge, release, or deployment performed.
