# Fused block-sparse SwiGLU kernel: implementation contract (research draft)

## Status and purpose

This document specifies what a future fused kernel must prove before it can replace the current Python reference. It is a design contract, not an implementation or performance claim. No kernel is integrated into NativeTransformer.

The current CPU evidence rejects the Python per-position and grouped implementations as performance paths: the fixed-width compact dense baseline is faster in every measured case. A fused dynamic kernel is worth attempting only if it can avoid the costs that dominated those implementations.

## Required semantic contract

Inputs:
- residual: [B, T, W]
- pre-normalized FFN input: [B, T, W]
- gate/up weights: [H, W]
- down weight: [W, H]
- per-position active coordinate indices or block indices, with a documented maximum capacity k_max
- optional explicit mask metadata; do not infer an ordering or coordinate system from tensor contents.

For each position p with selected coordinate set I_p:
1. Read only input coordinates in I_p for gate and up projections.
2. Compute gate and up projections over H, then SiLU(gate) * up.
3. Compute down projection only for output coordinates in I_p.
4. Add the computed delta only to residual coordinates in I_p.
5. Preserve all inactive residual coordinates exactly.
6. Permit a coordinate inactive in one layer to be selected by a later layer.
7. Preserve the distinction between residual and pre-normalized FFN input.

The mathematical branch is:
`delta[p, I_p] = W_down[I_p, :] @ (SiLU(W_gate[:, I_p] @ u[p, I_p]) * (W_up[:, I_p] @ u[p, I_p]))`
and
`r_next[p, I_p] = r[p, I_p] + delta[p, I_p]`,
with `r_next[p, not I_p] = r[p, not I_p]`.

The full-width RMSNorm variant must keep the existing normalization statistics. The active-subspace RMSNorm variant changes model semantics and must remain a separately named experimental mode.

## Execution requirements

A candidate performance kernel must:
- avoid Python loops over individual positions;
- avoid per-call `torch.unique` and host-side mask grouping;
- avoid materializing a dense [B,T,W] masked tensor as the compute input;
- avoid repeatedly gathering full gate/up/down matrices into temporary tensors;
- fuse gate and up loads/computation where practical;
- fuse activation and down projection where practical;
- write only active output coordinates while preserving residual values;
- keep routing/index metadata on device;
- expose a bounded, documented k_max and a defined behavior for empty activity;
- avoid silent dense fallback in performance measurements.

If the implementation uses padding to k_max, it must report padding waste and compare against an exact compact path. A block size is a tunable parameter, not a fixed architectural truth.

## Backward and autograd requirements

The backward implementation must match the derivative of the specified forward equation, including:
- gradients for residual and pre-normalized FFN input;
- gradients for gate, up, and down weights;
- correct accumulation when multiple positions share parameters;
- zero FFN-branch gradient for inactive input coordinates in the isolated branch;
- identity direct residual gradient for inactive output coordinates;
- full-width RMSNorm's indirect cross-coordinate gradient coupling when testing the complete Pre-Norm path;
- deterministic or explicitly documented nondeterministic accumulation behavior.

Forward-only speed is insufficient. Forward and backward must both be measured.

## Required baselines and experimental matrix

At identical W, H, dtype, batch, sequence, and mean active coordinate count, compare:
1. full-width dense SwiGLU;
2. fixed-width compact dense SwiGLU, with a learnable and fair fixed basis for model-quality experiments;
3. current Python per-position reference (correctness oracle only);
4. current Python grouped reference (historical baseline only);
5. fused dynamic block-sparse kernel.

Sweep:
- active fractions and nonuniform per-position capacity distributions;
- block sizes;
- mask diversity and temporal/spatial locality;
- batch and sequence length;
- W/H ratio;
- dtype and device;
- forward and backward;
- routing overhead, memory traffic, temporary storage, peak memory, and end-to-end throughput.

Do not treat a fixed first-k coordinate slice as a quality-equivalent model baseline. For training-quality comparisons, fixed-width models must be allowed to learn their own coordinate basis under a matched parameter/compute budget.

## Acceptance gates

A candidate may advance only if all are satisfied:
1. numerical output and gradient checks pass against the reference over random and adversarial masks;
2. inactive residual coordinates remain unchanged and later reactivation works;
3. no hidden dense materialization or dense fallback occurs in the measured path;
4. complete cost accounting includes routing, index loads, gather/scatter, padding, and kernel launch overhead;
5. repeatable target-GPU forward **and** backward improvements exist against both full-width dense and fixed-width compact baselines in representative regimes;
6. complete-block and training experiments show no unacceptable quality loss or instability;
7. checkpoint, optimizer, and model-shape compatibility are addressed before any default-path integration.

A speedup over full-width dense alone is not sufficient. If the fused dynamic kernel cannot beat the fixed-width alternative at matched average active capacity, it must demonstrate a measurable quality or growth benefit that justifies the additional complexity. Otherwise reject the dynamic FFN efficiency route.

## Known integration boundary

The current Transformer assumes a shared d_model across embeddings, Q/K/V/O projections, RoPE head dimensions, RMSNorm, residual additions, FFN, MoE, LCSI states, KV cache, and output head. This FFN kernel does not solve dynamic width in those components. Even a successful FFN kernel would establish only a local compute primitive, not an expandable Transformer architecture.

Dynamic capacity growth is a separate problem from dynamic activation. It requires explicit policies for new-channel initialization, optimizer state, checkpoint schema/versioning, EWC Fisher/anchor migration, and old-checkpoint restore. Do not combine those questions into the first fused-kernel experiment.

## Current decision

Keep the current reference implementation isolated. Do not add Triton/CUDA dependencies or claim GPU capability until the repository runner and target hardware are confirmed. The next experiment should first establish a supported GPU runner, then implement one minimal fused candidate and run the full acceptance matrix.