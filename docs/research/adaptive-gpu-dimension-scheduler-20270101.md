# Adaptive GPU dimension-window scheduling (research prototype)

## Objective

Keep the model's logical representation width independent from the number of
dimension windows executed concurrently. At runtime, measure both (1) the
largest tested feasible concurrency under a memory reserve and (2) the concurrency
that maximizes measured useful windows/second. These are different quantities.

## Runtime policy

1. Enumerate candidate parallel window counts (default powers of two plus the
   requested logical width).
2. Warm up and replay an equivalent representative training step for each
   candidate. The caller must restore model, optimizer, gradients, and RNG
   state between trials; benchmarking mutating steps without restoration is
   invalid.
3. Synchronize accelerator work around timing. Record median latency, peak
   allocated/reserved memory, and useful windows/second.
4. Reject CUDA OOM and candidates exceeding the configured free-memory reserve.
5. Select the highest measured throughput among feasible candidates. Report
   the largest tested feasible concurrency separately; this is not a proof of
   the absolute hardware limit unless the candidate sweep covers that boundary.
6. Split the logical window range into contiguous slices. Accumulate normalized
   micro-chunk losses and perform exactly one optimizer update after all chunks.

## Important semantic boundary

This module is a scheduler/planner and micro-chunk gradient utility, not yet an
integrated replacement for the dynamic-capacity FFN kernel. A dimension split
is mathematically valid only if the operator preserves cross-window reductions
and dependencies. For SwiGLU, splitting input coordinates requires accumulating
the gate/up projection partial sums before applying SiLU and the product; it is
incorrect to independently run the nonlinearity on each input chunk. Output
coordinate chunks can be computed after the complete hidden activation. Router
VJP reductions must likewise be accumulated across chunks before applying the
router Jacobian.

Do not call optimizer.step() between chunks. Normalize each micro-chunk loss by
the whole logical batch/window count, accumulate gradients, then update once.
If optimizer states or parameters are offloaded, their transfer cost and host
memory use must be included in the benchmark.

## Efficiency objective

The scheduler does not maximize occupancy as a proxy for speed. It measures
end-to-end representative-step throughput because CUDA occupancy, memory
bandwidth, instruction throughput, launch overhead, and synchronization can
compete. The benchmark must include the real gather/index/scatter, router,
forward, backward, optimizer, and cache/offload costs that the selected path
will incur.

## Current evidence and limitations

- CPU unit tests can verify selection logic, chunk slicing, and gradient
  accumulation equivalence, but cannot establish GPU memory capacity or speed.
- GPU autotuning is enabled only when a CUDA device is present and the caller
  supplies a valid replayable trial callback.
- The current PR #377 sparse FFN reference is not automatically chunked by this
  planner. No claim is made yet that low-memory GPUs can train a full high-
  capacity ADGI model; weight/gradient/optimizer-state residency remains a
  separate memory problem.
- No OASST1, external pretrained weights, NativeTransformer integration,
  default-path change, merge, or deployment is included.

## Exact dimension-chunked SwiGLU reference

The branch now also contains `adgi/chunked_dynamic_capacity_ffn.py`.
It groups rows by the supported nested-prefix capacity, chunks the input
projection coordinates, sums each partial gate/up projection across the full
active input width, then applies SiLU and the gate/up product exactly once.
Only after the complete hidden state exists does it chunk the down-projection
output coordinates. This ordering preserves cross-window interactions and
the ordinary autograd gradient graph.

The reference can optionally checkpoint each input-projection partial to trade
recomputation for fewer saved intermediates. This is distinct from parameter
offload: all model weights remain resident on their current device. It bounds
projection workspace but does not solve weight/gradient/optimizer-state
residency. Dense-vs-chunked tests compare forward outputs and gradients for
residual, input, gate/up/down weights, and the straight-through mask, including
the checkpointed path. These are CPU correctness tests, not GPU speed claims.


## CPU-resident optimizer-state reference

The branch adds `adgi/cpu_state_adamw.py` with `CPUStateAdamW`. It retains
Adam first/second moments on CPU while model parameters remain on their
original device. Each update copies the gradient and parameter to CPU, applies
decoupled AdamW, then copies the parameter back. The reference is tested
against PyTorch AdamW over multiple steps, including CPU-state placement.

This is deliberately a narrow first stage: it lowers GPU moment residency,
but parameters and gradients still occupy GPU memory during forward/backward.
It also incurs host-device transfers and temporary CPU parameter/gradient
copies. It is not a claim of faster training or a complete low-VRAM solution.
The next experiment must profile total peak GPU memory, host RAM, transfer
volume, and end-to-end step time against ordinary AdamW. Parameter paging or
window-wise residency should only follow if this controlled comparison shows
a useful capacity/performance tradeoff.
