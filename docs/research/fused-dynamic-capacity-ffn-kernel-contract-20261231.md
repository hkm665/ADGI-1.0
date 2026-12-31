# Fused Dynamic-Capacity FFN Kernel Contract (2026-12-31)

## Status and scope

Research contract only. This document does not add a CUDA/Triton implementation, change NativeTransformer, or authorize training/integration.

The first accelerator target is the existing three-level nested-prefix dynamic-capacity SwiGLU FFN. Keep the surrounding Transformer residual width, attention, RoPE, RMSNorm, KV cache, embeddings, and output head fixed. This isolates the kernel question from the separate architectural question of changing the full residual stream.

## Frozen mathematical contract

For each valid token position i:

- Shared maximum representation width: R, divisible by four.
- FFN intermediate width: H.
- Router probabilities: p_i in R^3, produced by the existing softmax.
- Hard capacity level selects k_i in {R/4, R/2, 3R/4}; active coordinates are the nested prefix [0, k_i).
- Padding positions have k_i=0 and contribute no router gradient.
- The forward FFN is SwiGLU on the selected prefix:
  - g_i = W_g[:, :k_i] x_i[:k_i]
  - u_i = W_u[:, :k_i] x_i[:k_i]
  - h_i = SiLU(g_i) * u_i
  - delta_i = W_d[:k_i, :] h_i
  - y_i = residual_i + scatter_prefix(delta_i)
- Coordinates outside the active prefix are unchanged residual coordinates.
- The hard route determines forward execution. The straight-through soft route determines the router VJP.
- The direct-probability VJP must match the dense ST reference, including gradients for residual, FFN input, all three FFN matrices, and router logits/probabilities.

This is a first-order VJP contract. Higher-order gradients are out of scope unless separately specified and tested.

## Kernel decomposition to investigate

Do not assume one monolithic kernel is optimal. Benchmark these decompositions on the target GPU:

1. **Capacity bucketing:** compact valid rows into three stable buckets by k_i. Retain an inverse row map and padding mask. Bucket construction cost must be timed and included.
2. **Forward grouped projections:** for each non-empty bucket, execute batched gate/up projections over its prefix width, fused SiLU-multiply, then down projection. Fuse residual writeback where occupancy and register pressure permit.
3. **Backward active-path VJP:** compute gate/up/down parameter gradients and active FFN-input gradients from saved or recomputed intermediates. Compare save-versus-recompute; report saved activation bytes and total peak memory.
4. **Router VJP reduction:** use the nested-prefix identity. If q=R/4 and coordinate contribution is c_r, compute s0=sum(c[0:q]), s1=sum(c[q:2q]), s2=sum(c[2q:3q]); return [s0, s0+s1, s0+s1+s2] per position. Do not materialize a full [B,T,R] mask-gradient tensor in the direct-probability variant.
5. **Scatter / inverse mapping:** write outputs in original token order. Any permutation, inverse map, gather, scatter, or scratch-buffer traffic is part of the measured cost.

The first implementation should use a small number of launches and stable capacity buckets. A fully fused single-kernel design is only a candidate if it does not create unacceptable register pressure, occupancy loss, or redundant padded work.

## Required baselines

Every target-GPU run must compare the same shapes, dtype, inputs, valid-token mask, initialization, and upstream loss:

- D0: dense ST reference at width R.
- D1: fixed compact width R/2, with the same shared FFN parameterization and a fixed prefix.
- D2: dynamic three-level compact implementation, grouped coordinate-mask VJP.
- D3: dynamic three-level compact implementation, direct probability VJP.
- D4: capacity-bucketed fused candidate.

D1 is essential: a dynamic implementation must not be presented as useful merely because it beats full-width dense execution. Compare it against a fixed-width compact model with equivalent average active capacity. Report both FFN-body MACs and total measured costs, including router, bucket formation, sorting, indexing, gather/scatter, temporary buffers, and launch overhead.

The current capacity allocator enforces a batch-average R/2 active width. If a benchmark uses another allocation distribution, record the exact histogram and do not describe it as budget-matched.

## Correctness gates

Before timing a candidate, compare outputs and first-order gradients against D0 in float64 on small cases and float32 on accelerator cases. Required coverage:

- all three capacity levels in one batch;
- each level as the only non-padding level;
- repeated and maximally diverse capacity patterns;
- padding mixed with valid positions;
- empty batch rows and zero valid positions;
- non-contiguous inputs where the public API claims support;
- deterministic inverse permutation and original row ordering;
- gradients for residual, FFN input, gate/up/down weights, and router logits;
- finite outputs and gradients under the documented numeric range;
- exact identity on inactive residual coordinates;
- no gradient contribution from padding;
- deterministic behavior under fixed seeds where deterministic mode is promised.

Numerical tolerances must be declared per dtype and device. Do not silently relax tolerances to accommodate a candidate.

## Performance and memory measurements

For each method and shape, record:

- warmup and measured iteration counts;
- median and P10/P90 forward latency;
- backward latency and combined forward+backward latency;
- end-to-end step latency including route/bucket construction;
- tokens/sec and valid tokens/sec;
- CUDA peak allocated and peak reserved deltas;
- persistent parameter bytes, saved activation bytes, temporary workspace bytes;
- kernel launch count and kernel names;
- achieved occupancy / relevant profiler counters where available;
- dtype, GPU model, driver, CUDA and PyTorch versions;
- correctness result and maximum absolute/relative error.

Use CUDA events or an equivalent synchronized device timer. Reset peak-memory statistics for each variant after warmup and a documented allocator baseline. Report both allocated and reserved peaks; neither alone is total device memory consumption. Repeat runs and report dispersion. CPU-only CI is correctness/smoke evidence, not GPU performance evidence.

## Acceptance gates for a fused candidate

A fused candidate is eligible for a larger controlled training pilot only if:

1. All correctness gates pass.
2. It beats D1 or provides a clearly quantified memory benefit at matched average active capacity; beating D0 alone is insufficient.
3. End-to-end forward+backward improves after all router, bucketing, indexing, and launch costs are included, or peak memory improves materially without unacceptable throughput loss.
4. Results repeat across at least two representative shapes and multiple runs on the intended accelerator.
5. No hidden dense fallback executes on the critical path.
6. The implementation has a CPU/reference fallback and explicit device/dtype capability checks.
7. Failure, unsupported layouts, and deterministic-mode behavior are explicit.

If dynamic capacity loses to fixed compact at matched budget, keep the fixed compact result as the baseline and investigate whether the learned allocation provides a quality gain large enough to justify its overhead. Do not redefine the benchmark after observing results.

## Known limitations

- Existing Python implementations are correctness references, not fused kernels.
- Existing CI uses CPU-only PyTorch. CUDA peak fields are null in those runs by design.
- Saved-autograd-tensor bytes are not peak allocator memory.
- Analytical MAC estimates do not include all indexing, memory traffic, kernel launch, or hardware effects.
- No target-GPU speedup, full-Transformer efficiency gain, language-quality gain, or NativeTransformer integration has been demonstrated.
