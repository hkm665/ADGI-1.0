# ADGI OASST1 multi-turn dialogue pilot

## Objective
Exercise the real-data path end to end: reconstruct multi-turn conversation paths, train assistant-response tokens, evaluate held-out loss, and retain generated held-out responses for human review.

## Pinned source
- Dataset: OpenAssistant/oasst1
- File: `2023-04-12_oasst_ready.trees.jsonl.gz`
- Revision: `a2c461b87baf5f2c581c20ca75d13d4e7b21c5cb`
- Dataset-card license declaration: Apache-2.0
- Archive SHA-256: `2a9a8fd343e9b28e04a895a669d3253f82d93e9c174d440199ae19d5fafbdff7`

The dataset card documents 10,364 ready-for-export trees and 88,838 messages. It is human-generated and human-annotated, but also contains synthetic-message flags. Preprocessing excludes deleted, rejected, synthetic, and positively PII-labelled messages. Each assistant node becomes a sample containing its root-to-parent conversation prefix plus the target reply.

## Leakage and objective
Train/validation separation is performed by complete `message_tree_id`, before samples are expanded. Sibling branches cannot cross the split. Context tokens are masked from loss; only assistant response tokens are supervised. Old context turns are removed from the left to fit the active window. Overlong targets are excluded and counted rather than silently truncated.

## Pilot scope
The GitHub Actions run uses a 2-layer, 128-dimensional model on a deterministic subset of real OASST1. It starts from random initialization because the previously reported alpha.89 weight file is not currently available in the repository or current CI artifacts.

This is an engineering and learning-signal pilot, not proof that the small model can conduct normal conversations and not qualification of the canonical 48-layer model. It records held-out loss and actual generated responses for human review. Full 48-layer training requires recovery of the prior checkpoint or an explicitly approved base-pretraining stage, plus persistent cloud compute and checkpoint storage.

## Retained evidence
The workflow uploads source/split manifests, train and validation JSONL, training history, checkpoint SHA-256, resumability metadata, and generated held-out responses. The pilot does not create a customer runtime or production release.
