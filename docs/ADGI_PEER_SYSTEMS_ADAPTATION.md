# ADGI Peer Systems Techniques — Adaptation Notes

> **Current decision notice (2026-12-25): historical PR #71 research scope.** The 80-layer / 600 KiB+ path described below is not the current bootstrap architecture. The current natural-language baseline is 12 layers, with 16 layers as a comparison; 48/80-layer scaling and large-request context execution are later-stage research. The 600 KiB figure is not a pretraining data target or mandatory training-context minimum.


**Status:** engineering research baseline for PR #71.  
**Scope:** adopt proven principles where they fit ADGI's 80-layer, 600 KiB+ full-context path; do not copy a distributed training system into a single-device runtime without evidence.

## 1. Executive decision

ADGI should borrow the *principles* of established systems, not assume their headline speedups transfer to our model or hardware.

| Peer technique | Proven principle | ADGI decision | What must be measured |
|---|---|---|---|
| FlashAttention / FlashAttention-2 | IO-aware tiled attention avoids materializing large attention matrices and reduces HBM traffic | Keep PyTorch SDPA as the current attention API; profile which kernel is actually selected; add backend-specific kernels only if the profiler shows a bottleneck | kernel name, HBM bytes, achieved bandwidth, TFLOP/s, peak memory, end-to-end tokens/s |
| DeepSpeed Ulysses | Sequence parallelism plus all-to-all redistributes sequence/head work across devices | Defer until multi-GPU support is an explicit target; single-device chunk microbatching is not Ulysses | communication bytes, collective latency, scaling efficiency, per-device memory |
| Ring Attention | Blockwise attention can overlap K/V communication with computation across devices | Treat as a distributed execution backend, not a local replacement for PICE | communication/computation overlap, link utilization, scaling, exact attention parity |
| Mixture-of-Depths | A fixed per-layer token budget enables predictable dynamic compute allocation | Research after full-depth PICE baseline; retain a mandatory full-token/full-layer control and measure quality vs FLOPs | token keep-rate by layer, routing overhead, dropped-token recovery, quality at matched compute |
| Arctic Long Sequence Training / tiled MLP | Long-sequence training needs more than attention optimization: activation offload, tiled MLP and allocator tuning matter | Add MLP tiling/offload only when profiling identifies FFN or activation memory as the limiter | FFN kernel efficiency, host-device transfer time, activation memory, step time |

## 2. Important lessons from peer implementations

### 2.1 Arithmetic is not the same as runtime

FlashAttention's central lesson is IO awareness: fewer high-bandwidth-memory reads/writes can matter as much as fewer arithmetic operations. A theoretically cheaper attention algorithm can still be slower if it creates irregular gathers, tiny kernels, synchronization, or extra launches.

ADGI consequence:
- Do not promote an optimization from MAC estimates alone.
- Record allocated *and reserved* VRAM, host RAM, kernel launch count where available, and end-to-end latency.
- Preserve SDPA as a stable interface and use the PyTorch profiler / Nsight to determine the selected implementation. The current benchmark correctly says "automatic dispatch"; it must not claim FlashAttention is active without evidence.

### 2.2 Parallelism has a communication price

Ulysses and Ring Attention target multi-device long-sequence computation. Their benefits rely on sequence partitioning, optimized collectives, and communication overlap. On one GPU, adding distributed abstractions can create overhead without increasing useful compute.

ADGI consequence:
- Current chunk microbatching is a local kernel-occupancy strategy, not distributed sequence parallelism.
- Add Ulysses/Ring backends only behind a device mesh abstraction and only when multiple accelerators are available.
- Measure all-to-all/ring bytes and latency separately from Transformer MACs.

### 2.3 Dynamic depth must be budgeted, trained and evaluated

Mixture-of-Depths shows how fixed-capacity top-k routing can make compute allocation dynamic while keeping tensor shapes predictable. But skipping token computation changes the mandatory full-token/full-layer property.

ADGI consequence:
- Keep the current 80-layer full-coverage path as the correctness and quality control.
- Prototype dynamic depth as a separate opt-in arm with a hard compute budget, explicit residual/bypass path, and token-level route telemetry.
- Do not silently drop tokens from the 600 KiB intake or claim that retrieval is equivalent to full-context computation.
- Promotion requires paired long-range dependency tests and held-out quality at matched compute.

## 3. ADGI implementation sequence

1. **Layer-range execution primitive** — implemented as `ADGINativeTransformer.forward_layer_range()`. It consumes embedded hidden states and executes a half-open range without changing the existing `forward()` API. Intermediate ranges return pre-final-norm states; the final range applies `final_norm`. It intentionally does not handle KV cache or LM logits.
2. **PICE adapter/reducer** — implemented as a request-local latent reducer with gated residual updates, strict batch-row isolation, and padding-safe chunk-latent masks.
3. **PICE strategy A** — an opt-in retained-hidden-state prototype now executes layer ranges, lets every chunk read the current request-local latent bank through LCSI, recompresses each chunk to local latents at each exchange boundary, and updates global latents. `exchange_interval=0` remains the A0 final-fusion baseline; compare 8/4/2-layer intervals before promotion.
4. **IO profiling** — verify SDPA backend selection and memory traffic before introducing custom FlashAttention kernels.
5. **Dynamic depth** — prototype fixed-capacity token routing only after PICE control is stable.
6. **Distributed sequence parallelism** — Ulysses/Ring only when multi-GPU deployment is in scope.
7. **FFN and activation-memory optimization** — profile first; then consider tiled MLP, checkpointing and offload.

## 4. Promotion gates

No peer paper's reported speedup is an ADGI performance claim. Every proposed optimization must be tested on identical model weights, tokenization, data, masks, dtype and hardware, and report:
- exact commit/config/seed;
- valid tokens/s and end-to-end p50/p95;
- peak allocated/reserved device memory and host RAM;
- stage-level latency and selected attention backend where observable;
- estimated and, where possible, profiler-derived compute/communication costs;
- task quality and confidence intervals;
- correctness, request isolation, padding and gradient parity.

GPU occupancy is diagnostic, not the objective. The objective is more correct task quality per second, joule and byte transferred.

## 5. Public references

- Tri Dao et al., [FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness](https://arxiv.org/abs/2205.14135), NeurIPS 2022.
- Tri Dao, [FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning](https://arxiv.org/abs/2307.08691), 2023.
- Sam Ade Jacobs et al., [DeepSpeed-Ulysses: System Optimizations for Enabling Training of Extreme Long Sequence Transformer Models](https://arxiv.org/abs/2309.14509), 2023.
- Hao Liu et al., [Ring Attention with Blockwise Transformers for Near-Infinite Context](https://arxiv.org/abs/2310.01889), ICLR 2024.
- David Raposo et al., [Mixture-of-Depths: Dynamically allocating compute in transformer-based language models](https://arxiv.org/abs/2404.02258), 2024.
- DeepSpeed, [Arctic Long Sequence Training integration notes](https://www.deepspeed.ai/tutorials/ulysses-alst-sequence-parallelism/), long-sequence training techniques.
