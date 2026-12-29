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

Context tokens are masked from loss; only assistant response tokens are supervised after an explicit assistant-response marker. Old context turns are removed from the left to fit the active window. Overlong targets are excluded and counted rather than silently truncated.

## Pilot scope
The GitHub Actions run uses a 12-layer, 512-dimensional model (39,599,616 parameters) on a deterministic bilingual subset of real OASST1. It starts from random initialization because the previously reported alpha.89 weight file is not currently available in the repository or current CI artifacts. The run is a limited SFT-only engineering pilot, not the planned base-language pretraining stage.

The workflow checks held-out loss, saves the checkpoint and optimizer, restores both in a fresh process, and generates held-out responses for human review. The actual generation gate was NOT_PASSED: held-out Top-1 accuracy was 1.0321%, token perplexity was 2,074.95, first-response-token accuracy was 0%, and all 12 greedy samples were mechanically flagged. Seeded sampling avoided simple repetition flags but still produced incoherent or truncated outputs. See docs/ADGI_REPETITIVE_GENERATION_ROOT_CAUSE_20261229.md for the checkpoint-level investigation.

This is an engineering and learning-signal pilot, not proof that the small model can conduct normal conversations and not qualification of the canonical 48-layer model. Full 48-layer training requires recovery of the prior checkpoint or an explicitly approved base-pretraining stage, plus persistent cloud compute and checkpoint storage.

## Retained evidence
The workflow uploads source and split manifests, train and validation JSONL, training history, checkpoint SHA-256, fresh-process optimizer-restore report, and generated held-out responses. The pilot does not create a customer runtime or production release.
