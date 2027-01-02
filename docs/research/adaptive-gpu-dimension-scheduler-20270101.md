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

The scheduler remains a planner and micro-chunk gradient utility. The experimental
FFN entry point has now been changed to call a grouped sparse operator with
hidden-dimension windows; it is still not wired into NativeTransformer. A dimension split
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

### Sparse active-prefix and hidden-window FFN

`adgi/chunked_dynamic_capacity_ffn.py` is now the experimental public entry
point and delegates to `adgi/hidden_window_sparse_ffn.py`. It groups token
positions by hard prefix capacity (R/4, R/2, 3R/4), gathers only active input
coordinates, and computes only the corresponding active output coordinates.
The hidden dimension is traversed in configurable windows. Forward accumulates
down-projection partials across hidden windows; backward recomputes each hidden
window and accumulates exact gate/up/down parameter gradients.

The router VJP is accumulated over the full eligible 3R/4 support, including
hard-inactive coordinates. This is required for capacity growth; pruning that
term would create a dead router. Tests compare output, input/parameter
gradients, and router-logit gradients against the dense reference for several
hidden-window sizes. The implementation still allocates full parameter-gradient
tensors and keeps all weights resident. It bounds hidden activation workspace
and reduces FFN arithmetic for low active capacities, but no GPU speed or
end-to-end VRAM claim is established. NativeTransformer integration and
parameter/optimizer-state paging remain outstanding.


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


## CPU-master paged sparse FFN

A further experimental path, `adgi/cpu_paged_dynamic_capacity_ffn.py`, keeps
FFN gate/up/down master weights on CPU. It transfers only the active prefix
and one hidden window to the compute device during forward. Backward recomputes
that window, accumulates the input/router VJPs on the compute device, and
writes gate/up/down gradient windows back to CPU. This allows ordinary CPU
AdamW to keep both FFN gradients and optimizer moments on the host, rather than
allocating them on the GPU.

The implementation is correctness-first: transfers are currently sequential,
there is no double-buffer overlap, and host RAM must hold master weights,
grads, and optimizer states. CPU tests compare all gradients against the dense
reference and verify CPU optimizer-state placement. The CI runner is CPU-only,
so this does not yet establish CUDA transfer correctness, VRAM reduction, or
end-to-end speed. The next validation is an accelerator run with peak VRAM,
host RAM, transfer volume, and step latency recorded together.


## CUDA paging validation harness

Added `scripts/benchmark_cpu_paged_dynamic_capacity_ffn.py` to compare a
GPU-resident dense FFN and the CPU-master paged sparse FFN on a CUDA worker.
It measures full forward/backward/AdamW step latency, peak allocated and
reserved GPU memory, CPU master/optimizer-state tensor bytes, and estimated
host-to-device weight traffic. Use identical shape arguments across runs and
record the GPU model and whether pinned CPU memory is enabled. The harness is
not a performance claim; the data must be collected on an actual CUDA worker.

Added `tests/test_cpu_paged_dynamic_capacity_ffn_cuda.py` to compare CUDA
forward outputs and input, router-logit, and CPU parameter gradients against
a dense GPU reference. The standard GitHub-hosted CPU workflow compiles this
test and skips its CUDA case when no accelerator is present. Thus current CI
success proves CPU correctness and test compilation, not CUDA execution.


## Opt-in Native Transformer adapter

Added `adgi/native_cpu_paged_swiglu.py` as an explicit experimental adapter.
Calling `replace_native_swiglu_with_cpu_paged(model, hidden_chunk_size=...)`
replaces dense SwiGLU FFNs in the supplied Native Transformer; MoE layers are
left untouched. The default NativeTransformerConfig and default model path are
unchanged. The adapter owns CPU master gate/up/down matrices and a learned
three-level router on the model device. Its forward returns only the FFN delta,
leaving the TransformerBlock's existing residual addition intact.

The adapter overrides module device conversion so `model.to(cuda)` moves the
router and ordinary model parameters but leaves the large FFN master matrices
on CPU; dtype conversions are propagated to those CPU matrices. Because the
master matrices are registered parameters, the standard AdamW optimizer can
keep their gradients and optimizer state on CPU while other model parameters
remain on the accelerator. This mixed-device training path is opt-in and must
be validated for checkpoint save/resume, gradient clipping, and actual CUDA
execution before being considered stable. New integration tests cover CPU
forward/backward, optimizer-state residency, padding, and dtype/device
conversion. CPU CI cannot validate CUDA transfers or memory/throughput.


## Runtime scheduler connection to Native CPU-paged FFN

Added `autotune_native_cpu_paged_swiglu(model, run_trial, ...)` to the opt-in
Native adapter. It maps scheduler candidate window counts to actual hidden
chunk widths (multiples of `base_window_size`), applies each candidate to all
paged SwiGLU layers, and profiles the caller-supplied representative workload.
The measured best-throughput candidate is selected subject to the scheduler's
memory reserve gate; the largest feasible candidate remains reported separately
in the returned execution plan. The selected chunk width is then applied to
the model's adapters.

The caller-provided `run_trial(model, chunk_size)` is deliberately responsible
for replaying an equivalent forward/backward/update workload and restoring
model, optimizer, gradient, and RNG state between trials. The scheduler does
not silently benchmark by mutating the live training state. This keeps tuning
safe to integrate with existing training, but it is not automatic: the training
owner must supply a controlled calibration callback. CPU CI tests validate
candidate-to-chunk mapping and selected-width application only; they do not
validate CUDA memory behaviour or performance.
