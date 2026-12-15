# ADGI Native Approved Replay Buffer — Experimental

## Purpose

Replay is the rehearsal counterpart to EWC: EWC constrains parameter movement, while replay reintroduces approved examples from earlier task families during later training. This increment provides a governed storage and sampling primitive; it does not silently alter the Native training loop.

## Implemented

- Explicit per-example approval metadata: approval ID, source ID, source dataset SHA-256, task family, training split and training eligibility.
- Strict rejection of sealed-test/non-training examples and raw text or unknown fields.
- Token-tensor-only storage with deterministic fingerprints and duplicate rejection.
- FIFO capacity enforcement by example count and unmasked token count.
- Deterministic task-family round-robin sampling.
- Capacity-bound state serialization and validated restore.

## Safety and integration boundary

The buffer accepts already-tokenized tensors only. It does not scrape conversations, infer consent, adjudicate model failures, or promote evaluator output into training data. The error-review queue remains ineligible until an authorized review process creates a separately versioned training example with explicit approval metadata.

The initial implementation is deliberately separate from train_native_transformer. Integration should be a subsequent opt-in step that mixes replay batches with current-task batches under a declared ratio and records the exact replay-buffer digest in checkpoint metadata. This avoids changing optimizer semantics before the buffer itself is reviewed.

## Required experiment

Compare from the same base checkpoint and task order: sequential fine-tuning, EWC only, replay only at several ratios, and EWC + replay. Report per-task acquisition and retention, calibration, forgetting, task-family balance, replay-token budget, throughput and provenance rejection counts. Tune on development tasks and keep sealed task families untouched.
