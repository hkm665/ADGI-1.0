# ADGI OASST1 multi-turn dialogue pilot

## Objective
Exercise the real-data path end to end: reconstruct multi-turn conversation paths, train assistant-response tokens, evaluate held-out loss, restore the optimizer in a fresh process, and retain generated held-out responses for human review.

## Pinned source
- Dataset: OpenAssistant/oasst1
- File: `2023-04-12_oasst_ready.trees.jsonl.gz`
- Revision: `a2c461b87baf5f2c581c20ca75d13d4e7b21c5cb`
- Dataset-card license declaration: Apache-2.0
- Archive SHA-256: `2a9a8fd343e9b28e04a895a669d3253f82d93e9c174d440199ae19d5fafbdff7`

The dataset card documents 10,364 ready-for-export trees and 88,838 messages. It is human-generated and human-annotated, but also contains synthetic-message flags. Preprocessing excludes deleted, rejected, synthetic, and positively PII-labelled messages. Each assistant node becomes a sample containing its root-to-parent conversation prefix plus the target reply.

## Leakage, language balance and objective
Train/validation separation is performed by complete `message_tree_id`, before samples are expanded. Sibling branches cannot cross the split. The bounded pilot sample is selected deterministically with Chinese (`zh`) and English (`en`) quotas where both are available. The BPE tokenizer is trained only on selected training conversations; validation text is never used to fit its vocabulary.

Context tokens are masked from loss; only assistant response tokens are supervised after an explicit assistant-response marker. Long assistant targets are divided into bounded continuation windows so target tokens are covered exactly once. Every continuation window must retain the original user question plus a suffix of the already-seen assistant response; a window without user conditioning is rejected. Context truncation preserves the latest user-role marker and at least one query token. Training and inference share the same prompt serialization, including newline boundaries.

## Pilot scope
The GitHub Actions run uses a 2-layer, 128-dimensional model on a deterministic bilingual subset of real OASST1. It starts from random initialization because the previously reported alpha.89 weight file is not currently available in the repository or current CI artifacts.

The workflow checks held-out loss, saves the checkpoint and optimizer, restores both in a fresh process, and generates held-out responses for human review. Generated outputs receive a mechanical integrity screen only. A mechanical failure is recorded as `MECHANICAL_FAILURE`; a clean mechanical screen remains `PENDING_HUMAN_REVIEW`. No CI result or loss reduction can automatically mark dialogue quality as accepted. The workflow uploads the pilot evidence first, then fails closed unless `reviews/oasst1-dialogue-pilot.json` records a human `ACCEPTED` decision bound to the exact checkpoint, both generated-output files and both audit files; the record must cover all 24 paired outputs in both languages.

This is an engineering and learning-signal pilot, not proof that the small model can conduct normal conversations and not qualification of the canonical 48-layer model. Full 48-layer training requires recovery of the prior checkpoint or an explicitly approved base-pretraining stage, plus persistent cloud compute and checkpoint storage.

## Retained evidence
The workflow uploads source and split manifests, train and validation JSONL, training history, checkpoint SHA-256, fresh-process optimizer-restore report, and generated held-out responses. The pilot does not create a customer runtime or production release.
