# ADGI Full-Context Computation Contract

## Purpose

A 600 KiB+ request must participate in model computation, not merely be stored,
indexed, summarized, or selectively retrieved. The request context is a
request-local computational input. Every valid token must have a differentiable
path into the context representation consumed by the reasoning model.

## Implemented first computational baseline

`adgi/full_context_compute.py` provides
`FullContextComputer`:

1. Split the complete token sequence into deterministic contiguous windows.
2. Run every window through the same complete Native Transformer stack.
   No query-based chunk dropping is performed.
3. Masked-pool each encoded window into one chunk state and add a chunk-order
   positional signal.
4. Let a learned latent bank attend over every valid chunk state.
5. Return latent vectors and masks for the model's existing
   `cognitive_state_mode="cross_attention"` path.
6. The normal reasoning pass can then consume those full-context latents at
   every Transformer layer through LCSI cross-attention.

Gradient checkpointing is enabled by default during training to reduce
activation memory. The module returns processed token/chunk counts so callers
can audit that the full request was traversed.

## Complexity and resource behavior

Let N be the token count after tokenization, C the chunk size, D the hidden
width, L the number of Transformer layers, and K the number of context latents.

- Dense global self-attention over the entire request scales as
  O(L * N^2 * D).
- This chunked baseline's local attention scales as O(L * N * C * D).
- The global latent fusion scales approximately as O(K * (N/C) * D).
- The feed-forward stack remains O(L * N * D * D_ff); chunking does not make
  token-wise feed-forward work disappear.

For N=614,400 and C=2,048, the request is processed as 300 chunks. The
attention interaction count is reduced by approximately N/C=300x relative
to dense attention over the same N tokens, before accounting for kernel and
hardware effects. This is a complexity comparison, not a measured speedup.
The 80-layer requirement still multiplies the per-token stack work by 80.

## Important limitations

- This is a real full-context computation path, but it is a first baseline:
  chunks exchange information through global latents after their local
  Transformer passes. Periodic inter-chunk communication between intermediate
  layers remains a research extension.
- It does not yet establish production throughput for 600 KiB on a specified
  accelerator. Benchmark memory, tokens/sec, latency, and quality at 40/60/80
  layers and multiple chunk sizes.
- ByteTokenizer can approach one token per UTF-8 byte. Real token counts must
  be measured for Chinese, English, source code, and JSON separately.
- LCSI cross-attention gates are zero-initialized to preserve the original
  model baseline. The context encoder computes all inputs from step one, but
  the downstream effect on logits becomes active as those gates are trained.
  Tests explicitly open gates to prove that changing a context token changes
  logits.
- This does not replace lossless byte intake and exact source-span provenance.
  The request manifest remains the byte-level source of truth.

## Acceptance tests

- Every chunk is counted and encoded; no query-dependent dropping.
- Changing a token in any chunk changes the fused context representation.
- Gradients reach token embeddings for tokens in every chunk.
- With trained/open LCSI gates, changing a context token changes target logits.
- Padding-only chunks are masked from global fusion.
- 600 KiB and 1 MiB end-to-end requests preserve byte digest and expose
  token/chunk counts; no silent truncation.
- Exact-span citations and contradiction handling are evaluated separately
  from the numerical full-context computation path.


## End-to-end manifest bridge

`compute_manifest_context()` verifies the lossless byte manifest, reconstructs
and tokenizes the complete source in one tokenizer call (so BPE merges are not
reset at chunk boundaries), then sends the complete token stream through
`FullContextComputer`. It rejects a tokenizer/model vocabulary mismatch and
asserts that the number of processed tokens equals the tokenized input length.
The 600 KiB integration test uses a lightweight counting model to verify the
full ingress-to-compute contract and exact token coverage; it is not a
throughput benchmark or proof of 80-layer quality. The production 80-layer
profile remains separately configured and must be benchmarked on target
accelerator hardware.


## Normal generation handoff

`generate_with_manifest_context()` is the request-level inference adapter. It
verifies and tokenizes the full manifest, computes all context tokens, and
passes the resulting cognitive-state vectors and mask to the existing
`model.generate(..., cognitive_state_mode="cross_attention")` path. It returns
the generated token IDs together with source digest, byte/token counts and
processed chunk counts. This closes the API path from a verified request
manifest to ordinary autoregressive generation; it does not claim that the
untrained model has learned to use the context accurately.


## Operation-count estimator

`estimate_full_context_compute()` reports exact chunk counts and attention
score-position counts for the selected chunking plan, plus a deliberately
partial SwiGLU/MoE feed-forward MAC estimate. For a 614,400-token worst-case
byte-tokenized request with 2,048-token chunks, there are 300 chunks and the
local self-attention score-position count is 1/300 of dense full-sequence
attention. This is **not** a 300x total-compute speedup: the 80-layer
feed-forward path still evaluates all 614,400 tokens. With the default
80-layer profile (d_model=256, d_ff=704, dense SwiGLU), the three SwiGLU linear
maps alone account for 26,575,110,144,000 MACs per request; use the returned exact
integer rather than treating this partial count as total FLOPs. MoE with
identical expert width multiplies these expert MACs by top-k; it is not
automatically cheaper than dense SwiGLU. The estimator explicitly excludes
attention projections, memory traffic, optimizer work and hardware/kernel
costs, and must not be presented as measured latency.


## Accelerator utilization and tuning

The current implementation packs multiple independent windows into the model
batch dimension using `chunk_batch_size` (default 4). This reduces the number
of sequential model invocations from one per chunk to approximately
`ceil(chunk_count / chunk_batch_size)`, while preserving per-chunk outputs
and the same shared model weights. The final partial window is padded with a
false attention mask and excluded from masked pooling. The tuning parameter
must be swept against peak memory; larger is not always faster once memory
pressure or bandwidth contention rises.

Use `benchmarks/benchmark_full_context_compute.py` to sweep layer counts,
chunk sizes and chunk micro-batch sizes on the actual target device. Run
separate inference and training profiles. Record at minimum:
- tokens/second and end-to-end latency;
- peak allocated and reserved device memory;
- achieved device utilization, memory bandwidth and power from vendor tools;
- kernel time breakdown and launch count;
- exact processed-token/chunk counts;
- output quality against a fixed held-out suite.

Optimization order:
1. Establish a reproducible baseline and hardware inventory.
2. Sweep chunk size and chunk micro-batch size to find the throughput/memory
   frontier rather than guessing a universal setting.
3. Use BF16 where the accelerator supports it; validate numerical stability
   against FP32. Do not silently cast unsupported hardware.
4. Keep PyTorch scaled-dot-product attention on its fused backend where the
   hardware and mask shape support it; verify the selected kernel rather than
   assuming FlashAttention is active.
5. Profile `torch.compile` and fused linear/normalization/MLP kernels after
   shapes are stable; keep eager fallback and compare quality.
6. For training, benchmark activation checkpoint policies, optimizer-state
   sharding, gradient accumulation and fused optimizers separately from
   inference. For multi-GPU, test tensor/pipeline/context parallelism only
   after single-device bottlenecks are measured.
7. Overlap CPU tokenization, pinned-memory transfer and GPU execution with
   bounded queues; avoid oversubscribing CPU threads or duplicating full
   request buffers.

Never optimize only for nominal GPU utilization. A valid configuration must
maximize useful tokens/second subject to memory, latency and quality limits.
