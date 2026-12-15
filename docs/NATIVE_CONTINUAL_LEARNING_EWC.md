# ADGI Native Continual Learning — EWC Baseline

## Why this is a separate research direction

Selective knowledge assimilation decides which information should become durable parameters. Continual learning addresses a second problem: after a new approved learning phase updates those parameters, how do we reduce destructive interference with previously acquired capabilities?

This increment adds an opt-in Elastic Weight Consolidation (EWC) baseline. It is not enabled by default and does not change existing checkpoints or the ordinary Native training path.

## Implemented

- `estimate_diagonal_fisher`: estimates diagonal empirical Fisher importance from per-example loss gradients on an explicitly selected anchor dataset, avoiding cancellation between examples in a batch.
- `capture_parameter_anchor` / `build_ewc_state`: bind the importance tensors to a detached FP32 snapshot of the exact current trainable parameters.
- `ewc_penalty`: computes the weighted quadratic distance from that anchor and validates parameter names, shapes, finiteness and non-negative importance.
- `train_native_transformer(..., ewc_state=..., ewc_strength=...)`: adds the EWC term to the normal causal loss only when explicitly requested. Default strength is zero.
- Training metadata records whether EWC was enabled, its strength and state schema; the corresponding Fisher/anchor tensors are persisted separately from JSON-safe metadata and restored on resume.
- Epoch history reports total `train_loss`, unregularized `language_model_loss`, and the separately averaged `ewc_penalty`, so a lower combined objective cannot be mistaken for better new-task acquisition.
- Checkpoint loading validates Fisher/anchor parameter names and shapes against the target model before mutating model or optimizer state.

## Important boundaries

- Diagonal Fisher is an approximation, not a complete measure of parameter importance.
- Anchor data must be approved, representative and held out from the new task's evaluation.
- EWC Fisher and anchor tensors are stored in the existing versioned checkpoint as an optional tensor-only payload. Old checkpoints remain readable because the field is optional. On resume, an explicitly EWC-enabled run can restore the saved state without asking the caller to reconstruct it. The caller must still explicitly provide a positive `ewc_strength`; EWC is never silently re-enabled. Starting a new EWC run still requires an explicit state.
- A single anchor can bias the model toward one old task. Multiple-task consolidation, online Fisher updates, replay and task-balanced sampling remain future comparisons.
- EWC can preserve old-task loss while harming new-task acquisition. Both must be measured; a lower forgetting score alone is not success.
- This is a training-mechanism implementation and smoke-test target, not evidence that ADGI has achieved continual learning.

## Required experiment before adoption

Compare (same base checkpoint, data budget, optimizer, seeds and compute):
1. sequential fine-tuning without protection;
2. EWC with several strengths selected on development tasks;
3. rehearsal/replay with a bounded approved memory;
4. EWC + replay.

Report old-task retention, new-task acquisition, calibration, parameter drift, compute and memory cost across multiple task orders. Keep a sealed task family for final evaluation.
