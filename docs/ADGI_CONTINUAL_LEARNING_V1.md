# ADGI Continual Learning V1 — engineering contract

Status: SPECIFICATION / IMPLEMENTATION NOT COMPLETE  
Base reviewed: `3e7627e75b426042457081c75e154c944c2c20fc` (PR #100 head)  
Canonical architecture: 48-layer Native Transformer research profile.  
This document records the required engineering contract; it does not claim that batch-to-batch continual learning is already operational.

## 1. Findings from the current implementation

Existing primitives are real and reusable:

- `adgi/native_replay.py`: bounded, deduplicating, task-balanced replay buffer; requires explicit approval and training-split provenance.
- `adgi/native_continual_learning.py`: per-example diagonal empirical Fisher estimation, parameter anchors, EWC penalty and state construction.
- `adgi/native_training.py`: accepts `ewc_state`, `ewc_strength`, `replay_buffer`, `replay_count`; saves optimizer, EWC and replay state and supports resume.
- `adgi/native_training.py`: checkpoint payload already stores model config, tokenizer metadata, training state and continual-learning state.
- MRKE ledger/context identity and source-family split hardening are present on PR #100.

These primitives do **not** yet constitute a complete continual-learning pipeline. The following integration blockers were found by source inspection:

1. **Corpus identity blocks incremental batches.** `native_pretrain.py` compares the saved tokenizer metadata's complete `corpus` manifest with the current corpus manifest. `train_native_transformer()` also compares the complete supplied tokenizer metadata during resume. A legitimate new batch changes the corpus manifest and is therefore rejected, even when tokenizer and model architecture are compatible.
2. **MRKE identity blocks round-to-round continuation.** Checkpoint loading requires the saved `multi_round` identity to equal the requested identity. A new extraction round has a new round ID/index/objective, so it cannot naturally continue from the prior round's weights without conflating lineage identity with compatibility identity.
3. **Replay is appended, not mixed.** Current training iterates all current batches and then replay batches. `replay_count` is a count per epoch, not a fraction. It does not implement a shuffled 80:20 stream and may create an avoidable phase shift in optimizer updates.
4. **Tokenizer is retrained for a fresh run.** When no resume checkpoint is supplied, `native_pretrain.py` trains a new Byte-BPE tokenizer from the current training partition. There is no separate frozen-tokenizer artifact workflow for subsequent batches.
5. **Architecture profile is not enforced by the CLI.** The CLI's lightweight `--layers` default is 4 for smoke configurations. The canonical 48-layer profile exists in model configuration, but batch-training manifests must explicitly bind to it; test defaults must remain lightweight.
6. **No promotion decision exists.** Training records loss/history, but there is no frozen old-vs-new benchmark report, regression budget, net-gain decision, candidate promotion, or atomic rollback pointer.
7. **No automatic forgetting monitor exists.** Fisher/EWC and replay are opt-in training mechanisms, not a periodic old-capability regression monitor.

## 2. Non-negotiable identity split

Do not use one digest for all compatibility decisions. Persist separate identities:

- `architecture_fingerprint`: canonicalized complete model config + parameter-name/shape manifest + architecture schema version.
- `tokenizer_fingerprint`: tokenizer algorithm/schema + exact vocabulary/merges/special-token metadata.
- `training_data_fingerprint`: this batch's exact data and split manifest.
- `replay_buffer_fingerprint`: approved replay contents, provenance and policy.
- `round_identity`: MRKE round ID/index/objective and parent-ledger lineage.
- `training_run_id`: unique immutable run identity, with parent checkpoint SHA.

Resume compatibility requires architecture and tokenizer fingerprints to match. It must not require the *new batch's* training-data fingerprint to equal the previous batch's fingerprint. Each batch data fingerprint is appended to immutable training lineage. MRKE round identity is recorded per batch; it is not silently rewritten, and a new round is permitted only through an explicit continual-learning transition that pins the parent checkpoint and prior ledger digest.

The tokenizer is frozen by exact artifact fingerprint, not by an untested assumption that 32K BPE is optimal. Select vocabulary size using coverage, fertility, compression, Chinese/code/English evaluation and embedding/output parameter cost before the first production training batch. Once selected, all ordinary batches must load the same tokenizer artifact.

## 3. Batch training protocol

Each candidate batch is immutable and includes:

- batch ID, parent checkpoint SHA and parent batch ID;
- architecture/tokenizer fingerprints;
- source corpus digest and source-family IDs;
- train/validation/test split digests and split policy version;
- MRKE round identity and prior-ledger digest, if applicable;
- code commit, environment, seed, optimizer/scheduler config and compute budget;
- approval/provenance and privacy-review status.

No evaluation/test split may enter replay. Replay insertion requires explicit approval, source provenance and `source_split=train`. Deduplication must cover exact content and stable source families; semantic deduplication remains a separate measured feature, not implied by SHA-256.

## 4. Replay mixture

Treat 80% new / 20% replay as an initial experiment arm, not a permanent constant.

Implement a deterministic interleaving sampler that:
- accepts a target replay fraction in [0, 1);
- interleaves new and replay batches throughout the epoch rather than appending replay at the end;
- uses task-family-balanced replay sampling and stable per-epoch seeds;
- records actual new/replay examples, tokens and optimizer updates (not only requested counts);
- handles short/empty replay buffers explicitly and reports the achieved ratio;
- is resumable without replaying the same random sample stream after a checkpoint restart.

Run controlled arms: new-only; replay-only where meaningful; replay at 10%, 20%, 30%; and matched-compute baselines. Compare at equal optimizer steps and separately at equal token/FLOP budgets. Do not equate example-count ratio with token ratio when sequence lengths differ.

## 5. EWC protocol

- Estimate diagonal Fisher on a frozen, approved anchor set representing retained capabilities.
- Persist Fisher objective, sample count, anchor parameter digest, architecture fingerprint and anchor dataset digest.
- Validate exact parameter names/shapes and finite non-negative Fisher values.
- Test at least EWC strengths 0 / low / medium / high on matched runs.
- Avoid treating a raw numeric strength as portable across model scale, loss reduction, batch size or task mixture. Calibrate against old-task retention and new-task learning.
- Preserve the prior EWC anchor/state and record any consolidation/merge operation; never silently replace the anchor with the latest checkpoint.
- Report EWC penalty separately from task loss and track its gradient/compute overhead.

## 6. Learning-rate and optimizer continuity

For each new batch, support two explicitly named policies:
- `CONTINUE_OPTIMIZER`: restore optimizer state and apply a controlled learning-rate transition/warmup.
- `RESET_OPTIMIZER`: retain model weights but initialize a fresh optimizer and record why.

The policy must be selected before training and included in the run manifest. Compare both when batch distribution shifts materially. A warmup schedule must be defined in optimizer steps, logged, and checkpointed. Never claim optimizer-state continuity if only model weights were restored.

## 7. Evaluation and promotion

Use a frozen, versioned benchmark suite that is never added to replay. Maintain separate:
- new-batch learning evaluation;
- old-capability retention evaluation;
- held-out generalization/composition evaluation;
- safety, provenance and abstention evaluation;
- resource evaluation (tokens, FLOPs where available, wall time, peak memory, energy where measurable).

Normalize metrics before aggregation. A promotion decision must include per-family deltas and confidence intervals or repeated-seed uncertainty where applicable. A single scalar net-gain score cannot override hard regression floors.

Candidate promotion requires all of:
1. architecture/tokenizer compatibility;
2. training artifact and dataset fingerprint verification;
3. no hard regression-floor breach on protected old capabilities;
4. positive pre-registered weighted net gain;
5. no safety/provenance regression;
6. evaluation report and reproducibility manifest present;
7. checkpoint round-trip and inference smoke pass.

If any hard gate fails, candidate remains rejected/quarantined; the last accepted checkpoint remains the production candidate. Rollback must switch an immutable accepted-checkpoint pointer, not overwrite the old checkpoint.

Suggested normalized score:

`net_gain = sum(weight_i * normalized_delta_i) - resource_penalty`

This score is advisory after hard gates, not a substitute for them.

## 8. Required checkpoint package

```
batch_NN/
  data/
    source_manifest.json
    split_manifest.json
    sha256.json
  tokenizer/
    tokenizer.json
    tokenizer_metadata.json
  checkpoint/
    model.pt
    optimizer.pt
    scheduler.pt
    ewc_state.pt
    replay_buffer.pt
  config.json
  eval.json
  regression.json
  lineage.json
  decision.json
  MANIFEST.sha256
```

The package must be reproducible and immutable. Model inference weights and training-resume state may be separate artifacts, but both must identify the same run and model fingerprint. A missing evaluation or manifest means NOT_PROMOTABLE.

## 9. Implementation order and acceptance

### P0 — unblock real batch-to-batch continuation
- Split checkpoint compatibility metadata from per-batch data lineage.
- Permit a new batch with the same frozen tokenizer/architecture while preserving every batch digest.
- Add an explicit MRKE round-transition contract that pins parent checkpoint and prior ledger without requiring round IDs to remain equal.
- Add a frozen tokenizer artifact load/save path and reject tokenizer fingerprint mismatch.
- Keep 48-layer profile explicit for research runs; retain small test configs.

Acceptance: batch 2 can resume batch 1's exact model/optimizer state with a different corpus digest, while altered tokenizer or architecture is rejected; round 2 can continue only with correct parent checkpoint and ledger lineage.

### P1 — make replay mathematically meaningful
- Add deterministic interleaved replay fraction, task-balanced sampling and actual token/example ratio reporting.
- Add matched-budget replay ablations and resume determinism tests.

Acceptance: replay batches are interspersed, target and achieved ratios are reported, replay never contains validation/test data, and resumed sampling matches uninterrupted sampling.

### P2 — make EWC measurable
- Add Fisher provenance and architecture/data fingerprints.
- Run strength sweep and report old-task retention, new-task learning, penalty and compute overhead.

Acceptance: exact anchor compatibility and reproducible Fisher estimation; no default EWC strength is promoted without measured evidence.

### P3 — make promotion safe
- Add immutable candidate registry, frozen benchmark evaluation, hard regression gates, weighted net-gain report and rollback pointer.

Acceptance: a deliberately regressive candidate is rejected and the previously accepted checkpoint remains loadable byte-for-byte.

## 10. Explicit non-claims

Until the above gates and matched-budget experiments pass, do not claim:
- that the model has learned general language competence from the first small batches;
- that 80:20 is optimal;
- that EWC prevents forgetting in this model;
- that MRKE rounds produce knowledge gain over ordinary epochs;
- that the current checkpoint is production-ready;
- that a green focused workflow proves full repository regression or model quality.
