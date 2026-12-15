# ADGI Accelerator Utilization and Full-Context Compute Plan

**Status:** engineering plan; no performance result is claimed by this document.  
**Scope:** the 80-layer Native Transformer and the 600 KiB+ request-context path in PR #67, with lossless intake supplied by PR #68.

## 1. Non-negotiable semantics

1. Every valid source token in an accepted request must be processed by the shared 80-layer Transformer backbone. Query retrieval may add evidence, but must never decide which source chunks are omitted from the full-context path.
2. Source bytes, token IDs, chunk offsets, and source spans remain traceable. Latent summaries are learned conditioning signals, not a replacement for source evidence.
3. The ordinary short-prompt path remains valid. 600 KiB is a supported capacity target, not a per-request minimum.
4. Memory limits must be explicit. No silent truncation, token dropping, overflow routing, or hidden fallback to retrieval-only behavior.
5. Optimization is accepted only when numerical parity, gradient correctness, full-token coverage, and quality are measured. Throughput alone is not a promotion criterion.

## 2. Baseline workload and cost model

The current reference profile is 80 layers, d_model=256, 8 query heads, 4 KV heads, d_ff=704, SwiGLU, and 2,048-token chunk windows. The 600 KiB engineering target is 614,400 UTF-8 bytes. With the current byte tokenizer, the worst-case token count is also 614,400; a future learned tokenizer must report its actual token count rather than reuse the byte count.

At N=614,400, C=2,048, L=80, D=256:

- Number of chunks: ceil(N/C) = 300.
- Local attention pair positions per layer, summed over heads: approximately H × sum(C_i²). For 300 full windows this is 8 × 300 × 2,048² = 10.066 billion query-key positions per layer.
- Across 80 layers: approximately 805.3 billion query-key positions. The corresponding score and value interaction MAC estimate is approximately 2 × L × N × C × D = 51.54 trillion MAC.
- Three SwiGLU linear maps contribute approximately 3 × L × N × D × D_ff = 26.59 trillion MAC.
- Q/K/V/O projection estimate with the current 8-query/4-KV GQA layout is approximately 9.66 trillion MAC.
- The above subtotal is approximately 87.8 trillion MAC, excluding normalization, RoPE, residuals, latent fusion, tokenizer, memory movement, and other overhead.

These are operation-count estimates, not measured FLOPs, latency, energy, or proof of deployability. Actual sequence lengths, padding, backend kernels, dtype, batch size, and hardware alter realized cost.

## 3. Highest-value optimization sequence

### P0 — Make the current baseline measurable and safe

- Run exact-head CI for PR #67 and PR #68; keep queued/pending distinct from pass.
- Run the benchmark on the intended accelerator and record device model, driver, PyTorch/CUDA versions, dtype, attention backend, seed, warm-up count, timed iterations, and peak allocated/reserved memory.
- Report per-stage time: intake/tokenization, chunk scheduling, Transformer encoding, global latent fusion, normal reasoning pass, and generation.
- Report useful-token throughput as valid source tokens processed per second, not padded tensor positions per second.
- Record every chunk's valid-token count and prove total processed-token count equals the tokenizer output count for each request.

### P1 — Reduce padding and scheduling waste

The current chunk microbatch packs independent windows into a batch. Keep this as the reference, then compare:

- Fixed-size padded windows versus length-bucketed windows.
- Per-request packing versus cross-request packing, while preserving request IDs, masks, order, and isolation.
- Chunk microbatch sizes 1, 2, 4, and 8, subject to peak-memory caps.
- A scheduler that groups windows by similar valid length and emits a reversible mapping to original request/chunk order.

Acceptance: identical valid-token coverage; no cross-request attention or latent mixing; output parity within a declared dtype-specific tolerance; lower wall time or memory on repeated target-hardware trials. Never improve throughput by dropping valid tokens.

### P2 — Optimize the attention kernel without changing semantics

- Preserve causal masking and per-example key padding semantics.
- Benchmark PyTorch SDPA backends, including Flash and memory-efficient kernels where supported.
- Evaluate grouped-query attention without materializing repeated K/V heads, using a backend-supported GQA path only when its output and gradient parity are established.
- Keep a safe fallback for unsupported devices/dtypes and expose which backend actually ran.
- Test left padding, right padding, internal padding, all-padding windows, mixed precision, long sequences, and cached decoding.

Acceptance: logits/gradients match the reference within declared tolerances; no NaN/Inf; no mask leakage; benchmark records the actual selected kernel.

### P3 — Control activation memory and improve device occupancy

- Retain activation checkpointing as a training memory control; benchmark checkpoint granularity rather than assuming checkpointing is always faster.
- Sweep chunk microbatch size against peak allocated and reserved memory.
- Evaluate BF16/FP16 only with finite-value, loss, gradient, and held-out quality checks. Keep FP32 master parameters/optimizer state where required.
- Consider torch.compile or graph capture only after eager-mode correctness is stable; measure compilation overhead separately from steady-state throughput.
- Avoid CPU↔GPU transfers inside the per-chunk/per-layer hot path. Pin and stage only bounded input batches; keep scheduling metadata compact.

Acceptance: report training and inference separately; report peak memory and end-to-end latency, not only kernel time.

### P4 — Reduce repeated computation only when quality survives

Potential research directions, not current implemented behavior:

- Periodic inter-chunk latent exchange every 4 or 8 layers, compared against post-encoding-only fusion.
- Recurrent latent state updates with bounded communication cost.
- Layer-wise adaptive compute or early-exit only for explicitly optional paths; the mandatory full-context baseline must still process every token through all 80 layers.
- Shared projections or low-rank adapters only where parameter and activation savings are measured and quality is not degraded.

The periodic-exchange experiment must compare at least: post-encoding fusion; exchange every 8 layers; exchange every 4 layers; and a no-exchange control. It must test order sensitivity, long-range dependency recovery, state swaps, adversarial distractors, and exact evidence retrieval. No option is promoted based on synthetic unit tests alone.

## 4. Cross-chunk communication design

The current baseline runs each chunk through the shared Transformer stack independently, then fuses chunk summaries into a learned latent bank. This guarantees that every token is encoded, but cross-chunk token interaction occurs only after chunk encoding; mean pooling is a lossy bottleneck.

A periodic-exchange candidate should maintain a bounded latent memory M for each request:

1. Split the complete token sequence into contiguous windows, preserving source offsets.
2. At each exchange boundary (candidate intervals: 4 or 8 layers), each chunk updates its local hidden states using the current request-level latent memory.
3. Each chunk emits a masked summary/update. A request-level reducer aggregates updates with chunk-position information and updates M.
4. The next block interval consumes the updated M. Request boundaries are hard isolation boundaries.
5. Final M is passed through the existing LCSI path to the normal reasoning/generation pass; exact source spans remain independently retrievable.

The experiment must state whether local chunk hidden states are retained across intervals or recomputed. Retaining them increases activation memory; recomputation increases FLOPs. This is a measured trade-off, not an implementation detail to hide.

Complexity target: keep communication proportional to chunk count × latent count × hidden width, not to all-pairs interaction across all source tokens. Report communication MACs and bytes moved separately from Transformer MACs.

## 5. Correctness and acceptance matrix

| Dimension | Required evidence |
|---|---|
| Full coverage | Every valid token ID is consumed by all 80 blocks; exact count and per-chunk trace |
| Source integrity | PR #68 manifest verification; byte/token offset mapping; exact-span round trip |
| Mask safety | Left/right/internal padding, all-padding chunk, mixed request lengths, no cross-request leakage |
| Gradient path | Gradients reach tokens in every chunk, shared backbone, latent reducer, and LCSI reader |
| Numerical stability | FP32 reference plus BF16/FP16 comparisons; no NaN/Inf |
| Long-range behavior | Held-out dependencies crossing chunk boundaries, distractor and order-swap tests |
| Resource use | Peak allocated/reserved memory, tokens/s, p50/p95 latency, energy if available |
| Quality | Paired held-out evaluation against vanilla, prefix, current post-encoding LCSI, and periodic-exchange arms |
| Reproducibility | Exact commit, config, seed, hardware/software manifest, raw machine-readable results |

Promotion requires all correctness gates plus a statistically supported quality/resource trade-off. A faster system that loses source coverage or long-range information fails.

## 6. Benchmark protocol

For each configuration, run warm-up separately, then at least 5 timed repetitions after synchronization. Report median and p95 latency, valid tokens/s, peak allocated/reserved memory, model parameter count, and exact config. Repeat with batch size 1 and the largest safe microbatch. Keep model initialization and input corpus fixed across arms.

Required sweeps:

- Layers: 40 / 60 / 80.
- Chunk size: 512 / 1,024 / 2,048 / 4,096, bounded by model max_seq_len.
- Chunk microbatch: 1 / 2 / 4 / 8, bounded by memory.
- Dtype: FP32 reference and supported BF16/FP16.
- Attention backend: actual selected SDPA backend.
- Fusion: post-encoding / exchange-every-8 / exchange-every-4.

Run both a 600 KiB byte-tokenizer case and realistic multilingual/code/JSON/table corpora. Keep the same source content and report actual token counts for every tokenizer.

## 7. Current implementation boundary

The current PR #67 implementation is a differentiable full-context baseline: every valid chunk is sent through the shared configured Transformer stack; chunk summaries are fused into request-level latents; optional LCSI gates connect those latents to the normal reasoning pass. The current implementation does not yet provide periodic inter-chunk exchange, production-grade throughput, a trained latent bottleneck, or measured reasoning-quality improvement.

PR #68 supplies lossless request-local intake and byte-span integrity. It does not by itself make all tokens active in the Transformer. The full-context compute path and lossless intake must remain separately testable and then be integrated end to end.

**Decision rule:** optimize the implementation aggressively, but never trade away the user's hard requirement that the complete accepted context genuinely participates in the 80-layer computation.
