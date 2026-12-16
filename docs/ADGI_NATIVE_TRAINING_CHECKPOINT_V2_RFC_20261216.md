# ADGI Native Training Checkpoint V2 — Resume Contract RFC

- Status: PROPOSED
- Date: 2026-12-16
- Scope: Native Transformer training runtime, SFT, retrieval SFT, pretraining, continual learning and replay
- Compatibility: preserves the existing epoch-boundary checkpoint path; does not silently reinterpret legacy checkpoints
- Decision requested: accept the short-term inference-only partial-snapshot contract and review the exact-resume V2 design

## 1. Executive decision

ADGI must distinguish three artifacts that were previously too easy to conflate:

1. **Inference checkpoint** — model weights plus tokenizer/model/data provenance; can be loaded for generation/evaluation.
2. **Epoch-boundary resume checkpoint** — inference payload plus optimizer/training state at a completed epoch boundary; resumes at the next epoch.
3. **Exact mid-epoch resume checkpoint** — a consistent snapshot at a declared optimizer-step boundary, with data cursor, RNG, optimizer and all training-side state needed to continue without replaying or skipping examples.

A checkpoint file existing is not proof that it is resumable. global_step and completed_epochs alone do not establish a valid continuation point.

### Immediate contract (A)

A partial snapshot produced when max_steps interrupts an epoch is **inference-only**:

- checkpoint_kind = partial_inference_snapshot
- resume_supported = false
- resume_policy = inference_only
- no optimizer state is serialized
- inference/evaluation loading is allowed
- training resume must reject it before mutating the caller's model or optimizer

This avoids both false epoch completion and the current invalid hybrid of post-update weights plus first-batch replay. Normal epoch-boundary checkpoints retain their existing resume behavior.

### Long-term contract (C)

Implement exact mid-epoch continuation as a separate milestone. Do not claim exact resume until deterministic replay tests demonstrate that the resumed run consumes precisely the next unconsumed batch and matches a reference run under the declared determinism envelope.

## 2. Why the previous partial policy was invalid

The previous fallback saved model weights and optimizer moments after an optimizer update, retained the old completed_epochs, and labelled the artifact restart_incomplete_epoch_from_start. The resume path then restored the post-update state and iterated the loader from its beginning.

That operation is neither:
- a true epoch restart (which requires restoring epoch-start weights and optimizer state), nor
- exact continuation (which requires the next-batch cursor and all relevant state).

It replays already-consumed examples against already-updated weights. A repeated max_steps threshold can also permit another update before the stop condition is observed. Metadata cannot repair this state mismatch; the contract itself must change.

## 3. Checkpoint taxonomy and schema

Every checkpoint must carry a machine-readable checkpoint_kind and resume_supported field. Missing fields on legacy checkpoints are interpreted only through an explicit compatibility policy; they must not be guessed from the presence of optimizer tensors.

| Kind | Model weights | Optimizer | Cursor/RNG | Inference | Resume |
|---|---:|---:|---:|---:|---:|
| inference | yes | no | no | yes | no |
| epoch_boundary_resume | yes | yes | epoch boundary | yes | yes |
| partial_inference_snapshot | yes | no | no | yes | no |
| exact_step_resume | yes | yes | complete | yes | yes |

Required common provenance:
- schema version and checkpoint kind;
- model configuration and state-dict digest;
- tokenizer identity/configuration/digest;
- dataset fingerprint, split identity, sample-manifest digest and preprocessing version;
- training configuration, precision policy and optimizer implementation/version;
- code commit, run ID, host/runtime/PyTorch versions;
- global_step, completed_epochs, and an explicit completion/stop reason.

resume_supported=false must be checked before loading model weights into a caller-owned object when the caller requests a training resume. Inference-only loads remain legal.

## 4. Exact-step resume state

Exact resume is supported only at a committed optimizer-step boundary in V2. The checkpoint must atomically capture:

### Model and optimizer
- model state and model configuration;
- optimizer state, parameter-group ordering and hyperparameters;
- scheduler state and learning-rate progression;
- AMP GradScaler state, if enabled;
- EMA/teacher/target-network state, if used;
- EWC Fisher/anchor state and its digest, if enabled;
- LoRA/adapter trainability manifest and MoE routing/configuration.

### Data progression
- epoch index and next-unconsumed batch index;
- sampler state or a deterministic sampler cursor;
- DataLoader generator state and worker-seed derivation;
- dataset fingerprint, ordered sample IDs or immutable shard manifest;
- packing/bucketing state, token-budget batcher state and any carry-over examples;
- replay-buffer content digest, sample cursor and deterministic replay sampling state.

### Randomness and gradients
- Python RNG state;
- CPU Torch RNG state;
- all CUDA RNG states for the participating devices;
- any explicit NumPy RNG state only when NumPy is actually part of the training path;
- gradient accumulation count;
- pending parameter gradients if checkpoints are ever allowed away from optimizer boundaries.

V2 initially forbids checkpointing with nonzero pending gradient accumulation. This avoids persisting partial gradients and makes the first implementation smaller and more auditable. A future extension may add exact accumulation-window snapshots.

### Distributed training
If distributed training is introduced, exact resume additionally requires world size, rank mapping, per-rank sampler cursor/RNG, sharding topology and collective-safe checkpoint commit. A checkpoint created under one topology must not silently resume under another.

## 5. Atomic save protocol

1. Reach a declared safe boundary (initially after optimizer.step() and zero_grad()).
2. Freeze the training-state manifest and compute all component digests.
3. Write model, optimizer and runtime state to a temporary artifact.
4. Flush/close and atomically rename the artifact.
5. Write/commit the manifest last, binding it to the artifact digest.
6. On load, validate schema, digest, model/optimizer compatibility, dataset identity and cursor bounds before mutating model or optimizer objects.
7. Reject incomplete, mismatched or unsupported state with a specific error.

A failed save must leave the previous committed checkpoint usable. The temporary file must never be treated as a valid checkpoint.

## 6. Deterministic resume acceptance tests

Use a tiny fixed dataset with immutable sample IDs and a deterministic two-or-more-batch loader.

### Test A — uninterrupted reference
Run a full training sequence and record:
- consumed sample IDs in order;
- optimizer-step count;
- model parameter digest after each step;
- optimizer and scheduler state digests;
- final model digest and metrics.

### Test B — interrupt and resume
Run to a chosen optimizer-step boundary, save, terminate the process, construct a fresh process/model/optimizer/loader, restore and continue.

Acceptance:
- no already-consumed sample ID is consumed again;
- no unconsumed sample is skipped;
- the next consumed ID equals the reference run's next ID;
- global_step is monotonic and exact;
- optimizer/scheduler/GradScaler state matches the reference at the boundary;
- final parameter and optimizer digests match within the declared deterministic tolerance;
- model and optimizer objects remain unchanged if preflight validation fails.

### Test C — mismatch and corruption
Reject before mutation when any of these differ:
- dataset digest or sample ordering;
- tokenizer digest;
- model configuration;
- optimizer class/group topology;
- world size/rank topology;
- cursor bounds;
- checkpoint bytes/digest;
- incompatible precision or scheduler policy.

### Test D — negative partial snapshot
Verify that a partial_inference_snapshot:
- loads for inference;
- is rejected for training resume;
- contains no optimizer state;
- does not mutate the target model/optimizer when resume is rejected.

## 7. Implementation phases

- **V2.0-A (current short-term safety):** inference-only partial snapshots; strict resume rejection; retain epoch-boundary resume.
- **V2.1:** deterministic sampler/DataLoader cursor abstraction and immutable sample IDs.
- **V2.2:** atomic exact-step state capture for single-process CPU training.
- **V2.3:** GPU RNG, AMP scaler and hardware-specific deterministic envelope.
- **V2.4:** replay/EWC/LoRA/MoE integration and full mismatch matrix.
- **V2.5:** distributed checkpoint protocol only after single-process correctness is accepted.

## 8. Non-goals and guardrails

- Do not use a partial snapshot to claim that training completed an epoch.
- Do not infer resumability from optimizer-state presence alone.
- Do not silently downgrade an exact-resume request to restart-from-epoch.
- Do not weaken tests to make old checkpoints load if parameter ownership is ambiguous.
- Do not claim bitwise reproducibility across different hardware, kernels or world sizes without evidence.
- Do not equate checkpoint lifecycle correctness with model capability improvement.

## 9. Decision record required

Before V2 exact resume is accepted, the ADR must state:
- the safe checkpoint boundary;
- the supported sampler and loader types;
- whether gradient accumulation is restricted to zero pending count;
- the deterministic envelope and tolerances;
- supported single-node/distributed topologies;
- backward-compatibility policy;
- recovery behavior after interrupted/partial writes;
- exact test evidence and known limitations.

**Current recommendation:** accept A immediately as the safety contract; build C as an isolated runtime milestone. Keep the two contracts explicit in metadata, tests and reports.
