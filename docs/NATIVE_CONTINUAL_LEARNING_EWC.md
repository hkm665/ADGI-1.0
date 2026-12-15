# ADGI Native Continual Learning — EWC Baseline

## Why this is a separate research direction

Selective knowledge assimilation decides which information should become durable parameters. Continual learning addresses a second problem: after a new approved learning phase updates those parameters, how do we reduce destructive interference with previously acquired capabilities?

This increment adds an opt-in Elastic Weight Consolidation (EWC) baseline. It is not enabled by default and does not change existing checkpoints or the ordinary Native training path.

## Implemented

- `estimate_diagonal_fisher`: estimates diagonal empirical Fisher importance from per-example loss gradients on an explicitly selected anchor dataset, avoiding cancellation between examples in a batch.
- `capture_parameter_anchor` / `build_ewc_state`: bind the importance tensors to a detached FP32 snapshot of the exact current trainable parameters.
- `ewc_penalty`: computes the weighted quadratic distance from that anchor and validates parameter names, shapes, finiteness and non-negative importance.
- `train_native_transformer(..., ewc_state=..., ewc_strength=...)`: adds the EWC term to the normal causal loss only when explicitly requested. Default strength is zero.
- Training metadata records whether EWC was enabled, its strength and state schema.

## Important boundaries

- Diagonal Fisher is an approximation, not a complete measure of parameter importance.
- Anchor data must be approved, representative and held out from the new task's evaluation.
- The EWC state must be retained and supplied again on resume; this first increment does not yet add EWC tensors to the canonical checkpoint schema.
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
