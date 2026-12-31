# Direct router-probability VJP contract for compact dynamic-capacity FFN

**Status:** isolated correctness prototype; exact-head cloud CI passed. No GPU speedup or model-quality claim.

## 1. Motivation

The existing compact ST path returns a per-coordinate mask gradient with shape `[B,T,R]`. The router's soft mask is formed from only three capacity probabilities and three nested-prefix masks. Its backward immediately reduces that coordinate gradient to three probability gradients.

For capacity prefixes (c_0=R/4), (c_1=R/2), and (c_2=3R/4), the exact probability gradient is:

[
\frac{\partial L}{\partial p_j}
=
\sum_{r<c_j}\frac{\partial L}{\partial m_r}.
]

There is no requirement to materialize the full `[B,T,R]` mask-gradient tensor if the compact FFN knows this three-level prefix structure.

## 2. Exact chunk aggregation

For each position, split the eligible support into three consecutive chunks of width (R/4). Let:

[
g_r = \bar y_r\,\delta_r + x_r\,v_r,
]

where (ar y) is the upstream output gradient, (delta=W_{down}h), and
(v=W_{gate}^{T}\bar g+W_{up}^{T}\bar u) is the derivative through the masked FFN input.

For chunk (q\in\{0,1,2\}), compute the scalar:

[
s_q=\sum_{r\in q}g_r.
]

Then the exact gradients for the three nested-prefix probabilities are:

[
[\partial L/\partial p_0,\partial L/\partial p_1,\partial L/\partial p_2]
=
[s_0,\ s_0+s_1,\ s_0+s_1+s_2].
]

The returned ([...,3]) probability gradient flows through the router's existing softmax graph, so the temperature and logits derivatives remain those of ordinary autograd. This is algebraic aggregation, not a new gradient estimator.

The active FFN-input gradient is still gathered only at active coordinates. The chunk-local VJP values can be reused to write those active input gradients; no second projection is needed.

## 3. Implementation boundary

New API:
- `compact_router_st_swiglu_residual(..., hard_mask, probabilities)`

It:
- uses `hard_mask` for discrete compact forward;
- accepts the same three softmax probabilities that construct the router's nested-prefix soft mask;
- returns exact gradients directly to those probabilities;
- validates that hard masks are supported nested prefixes;
- does not construct a full-width ST-mask gradient tensor.

The original `compact_st_swiglu_residual(..., hard_mask, st_mask)` remains unchanged as a dense-reference-compatible API. Keep both during the pilot so tests can compare the new direct probability VJP against the old exact path and the dense ST reference.

## 4. Cost and memory claims

The direct probability VJP does **not** reduce the leading linear-projection MAC count: it still needs the exact derivatives over every coordinate eligible under the maximum 3R/4 prefix. It changes the aggregation and intermediate representation:
- removes the per-position ([R]) mask-gradient output from the custom autograd boundary;
- replaces the full support mask-gradient vector with three scalar chunk reductions;
- returns only three probability gradients per position;
- may reduce intermediate storage and autograd graph work.

The current Python implementation performs chunked operations and may be slower due to loop/kernel-launch overhead. A fused GPU kernel is needed to test whether this algebraic form improves runtime. Report measured forward/backward latency, peak allocated memory, and actual kernel counts separately from MAC estimates.

## 5. Acceptance gates

- compare output and gradients for residual, FFN input, gate/up/down weights, and router logits against the dense ST reference in float64;
- include padding, empty/zero capacity, all three capacity levels, and repeated masks;
- reject non-prefix hard masks and malformed probability inputs;
- verify exact-head cloud CI;
- benchmark old exact ST-mask VJP and direct probability VJP on target hardware before making any performance claim.

No NativeTransformer integration, formal training, or checkpoint-schema change is authorized by this prototype.


## 6. Cloud CPU benchmark and grouped-vectorization result (2026-12-31)

The first direct-probability implementation used a per-position Python loop. On the cloud CPU microbenchmark (`B=2,T=8,R=64,H=128`, float32, 15 valid positions, one CPU thread), its forward+backward median was 4.68 ms versus 3.19 ms for the prior compact coordinate-mask VJP and 0.83 ms for the dense ST reference. That version reduced the gradient representation but was slower than both alternatives.

The implementation was then rewritten to group positions by the three active prefix widths and execute batched linear operations. Exact-head Push run [52961251785](https://github.com/hkm665/ADGI-1.0/actions/runs/52961251785) passed on `dc93b793d1e81e00fa6a8584ddf088602e2cba55`:
- compile passed;
- **81/81 focused tests passed** across ten suites;
- direct-probability VJP suite passed dense-reference gradient comparison, empty-capacity identity, probability validation, and prefix validation;
- CPU microbenchmark completed.

Grouped-vectorized forward+backward medians from that run:
- compact coordinate-mask VJP: **2.924 ms**;
- grouped direct-probability VJP: **1.533 ms**;
- dense ST reference: **0.729 ms**.

The grouped direct path is about **47.6% faster than the previous compact coordinate-VJP path** in this small CPU case, but remains about **2.10x slower than dense ST**. Its forward-only median was 0.661 ms versus 0.835 ms for coordinate-VJP compact and 0.377 ms for dense ST. These are one-run CPU microbenchmark results, not GPU evidence or full-model speedups. The old scalar direct path's poor result and the grouped improvement are both retained as evidence; no general performance conclusion is justified.

The next gate is to test larger batch/sequence and width settings, profile peak memory, and run on the target GPU. Until then this remains a correctness/reference implementation; do not integrate it into NativeTransformer or formal training.


## 7. Larger-shape cloud CPU results (exact branch head)

The grouped implementation and unconditional probability validation were tested at exact branch head `a84b31c6e0213f916cc2b9445b3d83093eb10b97`. Push run [52961592207](https://github.com/hkm665/ADGI-1.0/actions/runs/52961592207) and PR run [52961598879](https://github.com/hkm665/ADGI-1.0/actions/runs/52961598879) both passed. Each run compiled the code, passed **81/81 focused tests** across ten suites, and completed both CPU microbenchmarks.

| CPU case | Compact coordinate VJP fwd+bwd | Grouped direct probability VJP fwd+bwd | Dense ST reference fwd+bwd |
|---|---:|---:|---:|
| B=2, T=8, R=64, H=128; 15 valid | 4.475 ms | 2.287 ms | 0.915 ms |
| B=2, T=32, R=128, H=256; 63 valid | 21.739 ms | 3.549 ms | 1.692 ms |

In these two cases, grouped direct VJP was respectively 48.9% and 83.7% faster than the prior per-position compact coordinate-VJP reference, but remained about 2.50x and 2.10x slower than the dense ST reference. The large-case result shows that grouping removes substantial Python per-position overhead; it does not establish an accelerator advantage. These are small CPU microbenchmarks on one runner and must not be generalized to GPU or full-model throughput.

For float32, the router-mask-gradient boundary shrinks from R elements per position to three probability-gradient elements per position: at R=128, 512 bytes to 12 bytes per position (97.66% fewer returned gradient elements). This is a structural intermediate-size reduction, not a measured peak-memory reduction; the full FFN-input gradient may still be materialized when requested.

**Current conclusion:** retain the grouped direct-probability VJP as the more promising correctness/reference implementation than the Python per-position compact variant, but do not integrate it. Dense kernels still win in these CPU cases. Next require target-GPU profiling, peak-memory measurement, and fused-kernel comparison before judging practical value.


## 8. Repeat cloud run after validation hardening

A repeat exact-head run on `0d6328c4c013beeacd8c166dc8f5d6846a96b43f`, Push/PR run [52961850106](https://github.com/hkm665/ADGI-1.0/actions/runs/52961850106), also passed compile and **81/81 focused tests**. Both benchmark sizes completed.

Repeat forward+backward medians:
- `B=2,T=8,R=64,H=128`: coordinate VJP 1.959 ms; grouped probability VJP 1.025 ms; dense ST 0.475 ms.
- `B=2,T=32,R=128,H=256`: coordinate VJP 9.917 ms; grouped probability VJP 1.732 ms; dense ST 1.006 ms.

The ratios vary materially from the immediately preceding runner result, indicating runner load / CPU timing noise. Across both runs, grouped probability VJP is consistently faster than the Python per-position coordinate-VJP reference, while dense ST remains faster than both compact reference paths on CPU. Do not treat the observed ratios as stable performance factors. The structural mask-gradient buffer reduction is deterministic by shape, but peak memory is still unmeasured.


## 9. Matched grouped-coordinate control: isolate representation from batching

The earlier CPU comparisons against `compact_coordinate_vjp` were confounded: that baseline uses a Python loop over every position, while the direct-probability implementation groups positions by capacity. A new `compact_grouped_coordinate_vjp_swiglu_residual` control uses the same grouped forward/backward matrix operations but materializes the full `[B,T,R]` coordinate-mask gradient and lets the ordinary router graph reduce it to three probabilities. This isolates the effect of gradient representation.

Exact-head Push run [52962475150](https://github.com/hkm665/ADGI-1.0/actions/runs/52962475150) passed on `182417272fde507a054bb271fdae47be605f6834`:
- compile passed;
- **82/82 focused tests passed** across ten suites;
- grouped-coordinate gradients matched direct-probability gradients and the dense ST reference for residual, input, all FFN weights, and router logits;
- both benchmark sizes and the existing sparse-mask benchmark completed.

Matched CPU forward+backward medians from that run:

| CPU case | Per-position coordinate VJP | Grouped coordinate VJP | Grouped direct probability VJP | Dense ST |
|---|---:|---:|---:|---:|
| B=2,T=8,R=64,H=128; 15 valid | 3.006 ms | 1.220 ms | 1.464 ms | 0.639 ms |
| B=2,T=32,R=128,H=256; 63 valid | 14.902 ms | 2.165 ms | 2.413 ms | 1.306 ms |

This corrects the earlier interpretation:
- grouping alone reduces the per-position reference time substantially;
- when grouping is held constant, direct probability VJP is about **20.0% slower** in the small case and **11.5% slower** in the larger case than grouped coordinate VJP;
- dense ST remains fastest in both cases.

Therefore the direct probability path has **not** demonstrated a speed benefit over its matched grouped-coordinate control. Its potential advantage is the smaller saved router-gradient representation, not lower runtime. Keep it experimental; peak memory and target-GPU performance remain unmeasured.

## 10. Saved-autograd-tensor accounting and exact-head validation

A test uses `torch.autograd.graph.saved_tensors_hooks` to count bytes retained by autograd for the original coordinate-mask and direct-probability custom Functions. On the float64 fixture (`B=2,T=5,R=16`), the measured saved-tensor byte difference was **3,600 bytes** in favor of direct-probability VJP. A lower-bound shape estimate from removing the residual and full ST-mask saves is 2,560 bytes; the hook accounting includes additional autograd-saved values, so the test asserts a net reduction of at least 2,560 bytes rather than assuming an exact delta. This is saved-tensor accounting, not a peak allocator measurement.

Exact-head Push run [52962732715](https://github.com/hkm665/ADGI-1.0/actions/runs/52962732715) on `483e353d72d670721183cc30121f672e450483c8` and PR run [52962740181](https://github.com/hkm665/ADGI-1.0/actions/runs/52962740181) on `874624574d57bd38a88e9219d99281dd40dc6557` both passed:
- compile passed;
- **83/83 focused tests passed** across ten suites (compact FFN suite: 12/12);
- grouped coordinate/direct/dense gradient equivalence passed;
- saved-tensor footprint regression passed;
- both CPU benchmark sizes and the existing sparse-mask benchmark completed.

Latest matched-control medians (Push run):

| CPU case | Per-position coordinate VJP | Grouped coordinate VJP | Grouped direct probability VJP | Dense ST |
|---|---:|---:|---:|---:|
| B=2,T=8,R=64,H=128; 15 valid | 2.960 ms | 1.220 ms | 1.463 ms | 0.636 ms |
| B=2,T=32,R=128,H=256; 63 valid | 15.197 ms | 2.174 ms | 2.418 ms | 1.306 ms |

The grouped coordinate VJP is faster than grouped direct-probability VJP in both CPU cases, despite retaining a larger coordinate-gradient representation. This shows that reducing saved tensor bytes / gradient dimensionality does not guarantee faster execution. Dense ST remains fastest. These are small CPU microbenchmarks, not target-GPU or full-model evidence.

**Updated decision:** retain both grouped implementations as research controls. Do not claim direct-probability VJP is the fastest compact variant; its demonstrated value is fewer saved autograd tensor bytes and a smaller returned router-gradient representation. Next compare peak memory and target-GPU fused kernels before considering integration.


## 10. Revalidation at current branch/PR head

After the research note and PR summary were updated, exact current branch/PR head `02bd083d2fb1fa9289090e0b7371df067ff9d6b8` passed PR run [52963037930](https://github.com/hkm665/ADGI-1.0/actions/runs/52963037930):
- compile passed;
- **83/83 focused tests passed** across ten suites;
- all four CPU benchmark variants completed.

Repeat forward+backward medians on that run:
- `B=2,T=8,R=64,H=128`: coordinate 5.498 ms; grouped coordinate 1.889 ms; direct probability 2.534 ms; dense ST 1.003 ms.
- `B=2,T=32,R=128,H=256`: coordinate 23.906 ms; grouped coordinate 3.256 ms; direct probability 3.698 ms; dense ST 1.667 ms.

Timing levels vary substantially across runner snapshots, but the ordering was unchanged: grouped coordinate was the fastest compact reference, direct probability was slower than grouped coordinate, and dense ST remained fastest. The saved-tensor accounting test passed. No peak-memory or GPU claim is added.


## 11. Single-support-projection refinement and current evidence

The direct-probability backward originally performed three separate chunk projections for the three R/4 chunks. It now performs one projection over the full eligible 3R/4 support, computes the coordinate contribution in that support tensor, and reduces it into three chunk sums. This preserves the exact probability VJP while reducing repeated small matrix-operation launches. It still materializes support-sized `delta` and `vjp` intermediates; it does not materialize the full coordinate-mask gradient.

Exact code-head Push run [52963422386](https://github.com/hkm665/ADGI-1.0/actions/runs/52963422386) and PR run [52963431266](https://github.com/hkm665/ADGI-1.0/actions/runs/52963431266) passed compile and **83/83 focused tests** across ten suites. Both benchmark sizes and the preliminary sparse benchmark completed.

Forward+backward medians from that Push run:

| CPU case | Per-position coordinate | Grouped coordinate | Direct probability | Dense ST |
|---|---:|---:|---:|---:|
| B=2,T=8,R=64,H=128 | 3.018 ms | 1.234 ms | 1.331 ms | 0.644 ms |
| B=2,T=32,R=128,H=256 | 14.948 ms | 2.168 ms | 2.240 ms | 1.305 ms |

The single-support projection narrows the direct-probability gap to grouped coordinate VJP in these two CPU cases (about 7.9% and 3.3% slower respectively), but dense ST remains faster. Runner variation is material; these are not stable speed ratios. Keep direct probability VJP as a memory-representation alternative, not as the fastest path.

The saved-tensor-hook fixture measured **3,600 bytes fewer saved autograd tensor bytes** for direct probability VJP than the coordinate-mask API (with a regression lower bound of 2,560 bytes). This is not a peak-memory measurement. No target-GPU or full-model speedup claim is established.


## 12. Reproducible memory-profile harness

Added `scripts/benchmark_compact_router_vjp_memory.py`. It compares the four exact-gradient arms (dense ST, compact coordinate VJP, grouped coordinate VJP, direct probability VJP), first checking outputs and all requested gradients against the dense ST reference. It then reports:
- median forward+backward wall time;
- `saved_autograd_tensor_bytes` from `saved_tensors_hooks`;
- CUDA peak allocated and reserved deltas when run on CUDA.

The CUDA allocator measurements are isolated per variant after warm-up and cache clearing; the harness reports allocator deltas separately from saved-autograd tensor accounting. On CPU, CUDA peak fields are explicitly `null`; the harness does not fabricate a peak-memory estimate.

Current GitHub prototype workflow uses `ubuntu-latest` and explicitly installs CPU-only PyTorch. It can validate the harness and saved-tensor accounting but cannot provide target-GPU peak-memory or kernel-performance evidence. To obtain those measurements, run the same committed script on a CUDA host, for example:

```bash
PYTHONPATH=. python scripts/benchmark_compact_router_vjp_memory.py --device cuda --batch 2 --sequence 32 --width 128 --ffn-width 256 --warmup 5 --iterations 20
```

The CPU CI smoke is added; exact-head validation is pending. No GPU profile has been run, and no peak-memory reduction claim is made.


### CPU harness smoke result (exact code head)

The new harness passed on exact code head `3e7f612332f16ca1dba9a0b300fd755920ce11f9`, Push run [52964035717](https://github.com/hkm665/ADGI-1.0/actions/runs/52964035717):
- compile passed;
- all ten focused suites passed (**83/83 tests**);
- exact output and gradient checks passed for all four methods;
- CUDA was unavailable, correctly reported as `cuda_available=false`, with both peak allocator fields `null`.

For the deliberately small CPU smoke shape (`B=2,T=4,R=16,H=32`), saved autograd tensor bytes were:
- dense ST: 22,044 bytes;
- compact coordinate VJP: 16,540 bytes;
- grouped coordinate VJP: 15,516 bytes;
- direct probability VJP: 15,100 bytes.

These values validate the reporting path and show the expected ordering in this small fixture; they are not peak memory, not representative of a large training batch, and not CUDA measurements. The run does not satisfy the target-GPU acceptance gate.


### Exact current-head revalidation

Current branch/PR code+documentation head before this evidence-only note update, `94f7c68e16240e8fb2e3211a4d0b7ffb12a5ad7c`, passed PR run [52964255562](https://github.com/hkm665/ADGI-1.0/actions/runs/52964255562):
- compile passed;
- **83/83 focused tests passed** across ten suites;
- memory harness exact output/gradient checks passed;
- both router VJP benchmark shapes and all three sparse mask-diversity benchmark configurations completed.

Repeat CPU router+FFN forward+backward medians:
- `B=2,T=8,R=64,H=128`: coordinate 1.978 ms; grouped coordinate 0.885 ms; direct probability 0.947 ms; dense ST 0.477 ms.
- `B=2,T=32,R=128,H=256`: coordinate 10.088 ms; grouped coordinate 1.619 ms; direct probability 1.628 ms; dense ST 1.024 ms.

For the memory harness smoke (`B=2,T=4,R=16,H=32`), saved tensor bytes repeated exactly: dense 22,044; coordinate 16,540; grouped coordinate 15,516; direct probability 15,100. CUDA unavailable; peak allocated/reserved deltas were null as designed. These CPU results still show dense ST fastest, and direct probability only marginally different from grouped coordinate at larger shape. No target-GPU or full-model result.
