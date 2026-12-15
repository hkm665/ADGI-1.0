# LCSI Read-Mechanism Ablation: Pooled State vs Cross-Attention

Status: experimental mechanism comparison. This document and implementation do not claim improved general language capability.

## Motivation

The first LCSI implementation uses masked-mean pooling followed by a gated projection. It is a useful minimal baseline, but it compresses all state records into one vector and broadcasts the same state summary to every token position. This can erase distinctions between state items and prevents token positions from selectively reading different records.

A second implementation arm adds multi-head cross-attention from each token hidden state to the bounded state-vector sequence. It preserves the same Native Transformer backbone and keeps the original pooled path available.

## Modes

- `cognitive_state_mode="pooled"`: existing masked mean + projection + scalar gate.
- `cognitive_state_mode="cross_attention"`: per-token multi-head queries read the masked state-vector sequence through K/V projections, output projection, and a zero-initialized scalar gate.

Both modes are opt-in at call time. Cross-attention does not change causal self-attention, RoPE, or the KV cache. The cognitive state is treated as an externally validated, read-only conditioning sequence and is supplied during prefill and each cached decode step.

## Safety and compatibility

- Both gates initialize to zero, preserving exact baseline logits before training.
- A fully masked state sequence contributes exactly zero.
- State masks are applied to attention keys; invalid padded records cannot be read.
- No state-write capability or business/tool authority is introduced.
- The legacy checkpoint loader recognizes the complete LCSI parameter namespace and only permits the legacy case where all LCSI parameters are absent. Partial LCSI parameter sets remain rejected.
- The cross-attention mode is an ablation, not an automatic replacement for pooled mode.

## Required experiment

Compare:
1. vanilla Native Transformer;
2. typed cognitive prefix;
3. pooled LCSI;
4. cross-attention LCSI;
5. prefix + pooled LCSI;
6. prefix + cross-attention LCSI.

Hold base checkpoint, training data, context/state budget, optimizer steps, decoding and evaluation cases constant. Where possible, report both parameter-matched and compute-matched comparisons.

Include correct-state, removed-state, swapped-state, irrelevant-state, contradictory-state, stale-state, and all-masked interventions. Evaluate CCL long-range constraints, reference resolution, local corrections, retractions, and evidence support/refutation. Report correct state use and wrong state use separately, along with unsupported assertion rate, calibration, latency, memory, and training cost.

## Decision rule

Cross-attention is retained only if it yields reproducible held-out gains over pooled LCSI and prefix-only baselines without unacceptable increases in wrong-state use, unsupported claims, latency, memory, or checkpoint complexity. If it does not, keep the simpler mechanism.
