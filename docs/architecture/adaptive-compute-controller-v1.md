# ADGI Adaptive Compute Controller v1

**Status:** Research contract; policy unit tests are added, runtime integration and quality calibration are NOT IMPLEMENTED.

## Frozen architecture invariant

- The physical Native Transformer is exactly 48 layers.
- A compute plan may execute a prefix of those existing blocks (candidate boundaries: 16/24/32/40/48).
- No request may change parameter shapes, physical layer count, checkpoint identity, or optimizer state.
- The controller never deletes, summarizes, or retrieval-skips input tokens. Full-context token coverage is an independent invariant.
- This policy emits a plan; it does not itself control the model's forward loop.

## Why depth is adaptive

A fixed 48-layer execution wastes compute on easy, well-evidenced tasks. A shallow pass is unsafe when complexity, uncertainty, source reliability, evidence sufficiency, conflict, distribution shift, or required precision is high.

The controller therefore uses staged evaluation:
1. Execute a stage of the same 48-layer stack.
2. Measure task complexity, prediction uncertainty/stability, representation convergence, evidence sufficiency, answerability, source reliability, risk flags and remaining compute budget.
3. Enforce a minimum depth derived from the maximum of task complexity and prediction uncertainty; risk/evidence gates force the 48-layer floor.
4. Consider early exit only at a stage boundary and only when a calibration record for the exact model fingerprint and frozen benchmark supports that depth.
5. If calibration is absent, mismatched, or shows excessive quality regression, continue to 48 layers.
6. If the hard compute budget is exhausted before the required depth, stop with an explicitly incomplete / abstain-or-qualify result. Never label this as a completed answer.

## Depth policy

Current policy maps normalized demand to a minimum prefix:

| max(task complexity, prediction uncertainty) | Minimum executed layers |
|---:|---:|
| 0.00–0.20 | 16 |
| >0.20–0.40 | 24 |
| >0.40–0.60 | 32 |
| >0.60–0.80 | 40 |
| >0.80–1.00 | 48 |

Any unresolved conflict, out-of-distribution signal, insufficient evidence, low source reliability, low answerability, or high-stakes precision requirement forces the 48-layer minimum.

This is a deterministic initial policy, not a learned optimal controller. Thresholds must be tuned only on a development split and frozen before sealed evaluation.

## Calibration contract

An early-exit calibration record is bound to:
- exact model fingerprint (architecture + weights + tokenizer identity);
- frozen benchmark digest and split identity;
- validation report digest and external attestation digest;
- per-depth conservative lower confidence bounds (not point estimates);
- maximum allowed regression against the 48-layer reference.

A depth is eligible only if its lower bound is within the allowed regression of the 48-layer reference. The calibration loader must verify custody, signature/attestation, benchmark identity, and model fingerprint before constructing the in-memory calibration object. The Python policy's SHA-256 shape checks do not prove authorship or independent custody.

## Compute and quality objective

Do not optimize GPU utilization as an isolated KPI. Optimize quality subject to a compute budget:

\[
\max_{d \in \{16,24,32,40,48\}} Q(d, x)
\quad \text{subject to} \quad C(d, x) \le B
\]

where:
- \(Q(d,x)\) is measured task quality for task class \(x\) at depth \(d\);
- \(C(d,x)\) is measured end-to-end compute cost, including attention, FFN/MoE, latent exchange and memory traffic;
- \(B\) is the task's compute budget.

Report both quality-at-matched-compute and compute-at-matched-quality. A controller that reduces FLOPs but degrades answer quality beyond the frozen tolerance is a regression.

## Required telemetry

Every decision trace must include:
- request/run ID and model/checkpoint fingerprint;
- task signals and their source/calibration;
- current layer, next stage, required minimum depth and reason codes;
- calibration/benchmark/report digests;
- actual executed layers and whether early exit, budget stop or full depth occurred;
- actual accelerator time, peak memory, energy if measurable, tokens processed and full-context token coverage;
- answer quality outcome, abstention/qualification state and downstream correction.

Never log sensitive raw user content as a substitute for these structured measurements.

## Acceptance gates

1. **Policy correctness:** deterministic boundary, risk, missing-calibration, mismatched-model, malformed-calibration and budget-exhaustion tests.
2. **Model integration:** verify that staged execution uses the same block instances and produces checkpoint-compatible gradients; prove no layer weights are duplicated or mutated.
3. **Full-context parity:** all valid tokens are processed exactly once by the configured context path, irrespective of selected reasoning depth. Context chunks cannot be silently dropped.
4. **Calibration validity:** frozen benchmark, independent evaluator, lower confidence bounds, hard regression limits, and sealed test custody.
5. **Matched-compute experiment:** compare 16/24/32/40/48 execution on the same frozen 48-layer checkpoint; include quality, uncertainty calibration, latency, throughput, peak memory and actual FLOPs.
6. **Safety:** conflict, OOD, low evidence, low source reliability and high-stakes precision force full depth; budget exhaustion yields incomplete/qualified output.
7. **Serving gate:** no adaptive early exit in production until gates 1–6 pass and an explicit release decision is recorded.

## Current implementation boundary

- `adgi/adaptive_compute.py`: deterministic staged policy and calibration-bound decision contract.
- `tests/test_adaptive_compute.py`: policy regression tests.
- `FullContextComputer` and Native Transformer staged-forward integration: NOT IMPLEMENTED.
- Calibration artifact loader / independent custody: NOT IMPLEMENTED.
- Hardware profiling and quality-at-matched-compute results: NOT RUN.
- Production early exit: DISABLED.

The policy must not be described as a trained controller or as evidence that 16/24/32/40-layer execution is quality-equivalent to 48 layers.
