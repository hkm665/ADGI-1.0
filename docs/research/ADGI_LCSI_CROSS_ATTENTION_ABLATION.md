# LCSI Read-Mechanism Ablation: Pooled State vs Cross-Attention

Status: experimental mechanism comparison. This document and implementation do not claim improved general language capability.

## Motivation

The first LCSI implementation uses masked-mean pooling followed by a gated projection. It is a useful minimal baseline, but it compresses all state records into one vector and broadcasts the same summary to every token position. This can erase distinctions among state items and prevents token positions from selectively reading different records.

The optional cross-attention arm lets each token hidden state query the bounded, typed cognitive-state sequence. It preserves the same Native Transformer backbone and keeps pooled LCSI as the control arm.

## Modes

- `cognitive_state_mode="pooled"`: masked mean + projection + scalar gate.
- `cognitive_state_mode="cross_attention"`: per-token multi-head queries read the masked state-vector sequence through K/V projections, output projection, and a zero-initialized scalar gate.

Both modes are opt-in at call time. Cross-attention does not change causal self-attention, RoPE, or the ordinary token KV cache. The same validated state is supplied during prefill and each cached decode step. Empty state sequences and all-masked state are exact no-ops.

## Compatibility and safety

- Cross-attention parameters are included in the LCSI checkpoint namespace. A legacy checkpoint is accepted only when every LCSI parameter is absent; partial LCSI parameter sets remain rejected.
- Legacy optimizer state is not restored when the model gains LCSI parameters, because positional optimizer parameter mapping is unsafe. The loader explicitly reports this.
- Both gates initialize to zero. State-read projections retain normal trainable initialization, so the gate can learn immediately and projections can learn after gate activation.
- State masks remain boolean and are validated at the model boundary.
- No state-write capability or business/tool authority is introduced.

## Required experiment

Compare:
1. vanilla Native Transformer;
2. typed cognitive-context prefix;
3. pooled LCSI;
4. cross-attention LCSI;
5. prefix + pooled LCSI;
6. prefix + cross-attention LCSI.

Hold base checkpoint, training data, context/state budget, optimizer steps, decoding and evaluation cases constant. Report parameter and compute overhead explicitly; where possible, provide both parameter-matched and compute-matched comparisons.

Include correct-state, removed-state, swapped-state, irrelevant-state, contradictory-state, stale-state, and all-masked interventions. Evaluate CCL long-range constraints, reference resolution, local corrections, retractions, and evidence support/refutation. Report correct state use and wrong-state use separately, along with unsupported assertion rate, calibration, latency, memory, and training cost.

## Decision rule

Cross-attention is retained only if it yields reproducible held-out gains over pooled LCSI and prefix-only baselines without unacceptable increases in wrong-state use, unsupported claims, latency, memory, or checkpoint complexity. If it does not, keep the simpler mechanism.
