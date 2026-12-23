# ADGI Native Approved Replay Buffer — Experimental

## Purpose

Replay is the rehearsal counterpart to EWC: EWC constrains parameter movement, while replay reintroduces approved examples from earlier task families during later training. This increment provides a governed storage and sampling primitive; it does not silently alter the Native training loop.

## Implemented

- Explicit per-example approval metadata: approval ID, source ID, source dataset SHA-256, task family, training split and training eligibility.
- Strict rejection of sealed-test/non-training examples and raw text or unknown fields.
- Token-tensor-only storage with deterministic fingerprints and duplicate rejection, including typed LCSI record IDs/type IDs/masks and the declared reader mode.
- FIFO capacity enforcement by example count and unmasked token count. A batch is preflighted as a unit: duplicates within/across the batch, internal example overflow, or total token overflow reject the whole batch; FIFO eviction only removes pre-existing entries.
- Deterministic task-family round-robin sampling.
- Capacity-bound state serialization and validated restore.
- Optional Native trainer integration: approved replay samples are appended to each epoch's current-task batches; the replay buffer state and deterministic epoch sampling cursor are stored in the same checkpoint as model, optimizer and EWC state.

## Safety and integration boundary

The buffer accepts already-tokenized tensors only. It does not scrape conversations, infer consent, adjudicate model failures, or promote evaluator output into training data. The error-review queue remains ineligible until an authorized review process creates a separately versioned training example with explicit approval metadata.

Integration remains explicitly opt-in through `replay_buffer`, `replay_count`, and `replay_seed` on `train_native_transformer`. Each replay sample is a batch-size-one example appended after current-task batches for that epoch. The exact buffer state and deterministic epoch cursor are checkpointed and validated on resume; a changed seed/count or missing/incompatible state fails closed.

## Required experiment

Compare from the same base checkpoint and task order: sequential fine-tuning, EWC only, replay only at several ratios, and EWC + replay. Report per-task acquisition and retention, calibration, forgetting, task-family balance, replay-token budget, throughput and provenance rejection counts. Tune on development tasks and keep sealed task families untouched.
