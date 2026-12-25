# ADGI Periodic Inter-Chunk Exchange (PICE) — Research and Implementation Contract

> **Status: historical architecture RFC (2026-12-25).** This RFC targets the earlier 80-layer, 600 KiB+ full-context proposal. It is not part of the current 12-layer natural-language bootstrap baseline and is not a prerequisite for its pretraining work.


**Status:** implemented opt-in research prototype for a historical long-context research track; performance/quality promotion gates remain open.  
**Historical target:** PR #71, 80-layer shared Transformer, lossless 600 KiB+ request intake; not the current 12-layer pretraining baseline.  
**Purpose:** allow distant chunks to exchange learned global information during depth, without dense token-to-token attention across the complete request.

## 1. Why this is needed

The default `FullContextComputer(exchange_interval=0)` sends every valid chunk through the complete shared Transformer stack, compresses each chunk into multiple learned local latents, and then performs global latent fusion. This proves full-token/full-depth processing, but chunks cannot condition their intermediate representations on other chunks while traversing the stack.

PICE tests whether periodic latent exchange improves long-range reasoning while keeping communication bounded. It must not replace the current implementation until paired quality and resource results justify promotion.

## 2. Proposed computation

Let:
- (B): request batch size;
- (N): valid tokens per request (variable by row);
- (C): local chunk window;
- (M=lceil N/Cceil): chunk count;
- (D): hidden width;
- (K): global latent count;
- (L): Transformer layers;
- (S): exchange interval (candidate 4 or 8 layers).

Maintain request-local global memory (G^{(s)}inmathbb{R}^{B	imes K	imes D}). It is never shared across requests or tenants.

1. Tokenize the complete source once, then partition the resulting token stream into contiguous windows. Preserve the source manifest and token/byte alignment separately.
2. Initialize (G^{(0)}) from learned latent queries plus a learned initialization transform.
3. For each interval of (S) layers, run every chunk through the same corresponding layer range. At each layer, each chunk's hidden states may read the current (G^{(s)}) through a small cross-attention adapter. Do not mix request rows.
4. At the interval boundary, each chunk's current hidden states are read by a learned local query bank to produce (K_c) masked, position-aware latents. A request-local reducer attends over the ordered (M K_c) valid local latents and updates (G^{(s+1)}) using a gated residual update.
5. Continue until all (L) layers have executed for every valid token.
6. Return final global memory to the ordinary LCSI-conditioned reasoning/generation path. Keep exact source spans available for evidence verification.

The update must be permutation-sensitive to chunk order and position-aware. All-padding chunk rows are excluded from both summary reduction and memory updates. A request row with no valid source tokens is rejected before entering the model.

## 3. Two execution strategies; measure both

### A. Retain hidden states between exchange boundaries

Keep each chunk's current hidden tensor resident while the model advances through intervals. This avoids repeating completed layers, but activation memory scales with the total number of chunk tokens and retained layers/graph state.

Use activation checkpointing at interval boundaries. Measure allocated and reserved memory, not only parameter memory. This option is likely to be the faster training path when memory permits.

### B. Recompute chunk hidden states from checkpoints

Retain only bounded checkpoint inputs and the compact global memory; recompute local hidden states when needed for subsequent intervals. This can reduce activation residency but increases FLOPs and may repeat local layer work.

Do not describe this as free memory savings: record recompute MACs and wall time. Compare it with strategy A at identical model weights, source, masks, and random seeds.

The current prototype implements strategy A (retaining per-chunk hidden states between layer ranges). Strategy B remains a measured follow-up, not a hidden fallback.

## 4. Communication cost and limits

A latent read/update has approximate interaction cost proportional to (Bcdot Mcdot Kcdot D) per exchange boundary, with adapter projections adding terms proportional to (Bcdot Mcdot (K+ C)cdot D^2) depending on the exact implementation.

The local chunk compressor costs approximately (O(Bcdot M K_c Ccdot D)) per boundary; the reducer over chunk latents costs approximately (O(Bcdot Kcdot M K_c cdot D)) per boundary. With (L/S) boundaries, total communication must be reported separately from local Transformer attention and FFN MACs.

The design must not create (N	imes N) global token attention. It must not concatenate every chunk's token states into one global sequence. Communication remains through (K) bounded latents per request.

## 5. Correctness invariants

- Every valid token is processed by all (L) shared Transformer layers; report exact per-row token coverage.
- Every chunk participates in every layer interval; no query-based pruning or early exit in the mandatory baseline.
- A chunk can receive information from other chunks only through the request-local global memory; no cross-request or cross-tenant mixing.
- Masks are applied before summary pooling and at latent reads; all-padding rows cannot produce NaNs or update global memory.
- Chunk order and source offsets are preserved; changing chunk order must change position-aware global state where the input differs.
- Gradients must reach token embeddings in every chunk, all shared Transformer layers, latent initialization, exchange adapters, reducer, and final LCSI reader.
- MoE auxiliary loss and router statistics must be aggregated with explicit valid-token weighting, not averaged equally across differently sized microbatches.
- Checkpointed and non-checkpointed variants must have matching outputs and gradients within declared dtype tolerances.
- The current post-encoding fusion path remains available as a control and safe fallback.

## 6. Required experiment arms

Run the same held-out examples and model initialization across:

1. **A0 — no global exchange:** local full-depth chunks, final fusion only (baseline within this historical PICE comparison).
2. **A1 — exchange every 8 layers.**
3. **A2 — exchange every 4 layers.**
4. **A3 — exchange every 2 layers** (optional cost/quality frontier).
5. **A4 — dense short-context control:** ordinary full-sequence attention on examples small enough to fit, used only to estimate the quality gap caused by chunking.

Evaluate:
- dependencies deliberately placed across chunk boundaries at multiple distances;
- facts in early chunks required to interpret late chunks and vice versa;
- contradictions split across chunks;
- distractor-heavy long contexts and repeated near-duplicate statements;
- chunk-order swaps and padding-layout invariance;
- exact evidence span selection and answer faithfulness;
- ordinary short prompts to ensure no regression.

Report paired accuracy/quality with confidence intervals, not only synthetic unit-test pass rates.

## 7. Resource benchmark protocol

For every arm and each target device, record:
- exact commit, config, seed, tokenizer and source digest;
- GPU model, compute capability, driver, CUDA, PyTorch, dtype and selected attention backend where observable;
- valid tokens/s, end-to-end p50/p95 latency, per-stage latency;
- peak allocated and reserved VRAM, host RAM, and OOM frontier;
- local attention MACs, FFN MACs, exchange MACs, bytes communicated, and recomputation MACs;
- training step time and optimizer memory separately from inference;
- number of executed token-layer evaluations (must equal valid tokens × L per request row).

Warm up separately, synchronize before and after timed CUDA regions, and use at least five measured repetitions for smoke profiling; use a larger sample for stable p95. Report failed and OOM configurations instead of omitting them.

### Checkpoint-boundary memory lower bound (analytical, not measured)

The current retained-hidden-state PICE training path checkpoints each layer-range input. For a request with N=614,400 valid tokens, D=256 hidden width and BF16 (2 bytes/value), one full-request hidden boundary is:

`N × D × 2 = 314,572,800 bytes = 300 MiB`.

If every interval boundary retains one such full-request input, the approximate checkpoint-input lower bound is:

| Exchange interval | Layer ranges for 80 layers | Boundary-input lower bound |
|---:|---:|---:|
| 8 | 10 | 2.93 GiB |
| 4 | 20 | 5.86 GiB |
| 2 | 40 | 11.72 GiB |

FP32 doubles these figures. These are lower bounds for retained checkpoint inputs only: they exclude model weights, latent banks, masks, autograd metadata, attention/FFN workspaces, optimizer state, allocator fragmentation and temporary chunk microbatch tensors. They are not peak-VRAM measurements. Inference under `torch.inference_mode()` does not retain autograd checkpoint boundaries, but its peak memory must still be measured independently.

The benchmark report must therefore distinguish (a) this analytical boundary-input estimate, (b) measured CUDA peak allocated/reserved memory, and (c) host-memory usage. Do not infer deployability from the lower bound alone.

## 8. Promotion gates

PICE is promoted only if:
1. all correctness invariants pass;
2. full-token/full-layer coverage is exact;
3. no request isolation, padding, mask, or gradient defects remain;
4. paired held-out long-context quality improves over A0, or quality is statistically non-inferior with a material resource improvement;
5. the gain reproduces on at least two representative hardware configurations or the deployment target;
6. end-to-end latency and memory are better or the quality gain justifies the cost.

GPU utilization percentage alone is not an objective. Maximize useful, correct work per unit time and energy, not occupancy for its own sake.

## 9. Implementation sequencing

- Phase 0: add layer-range execution support to the Native Transformer without changing the existing `forward` contract; test cache, masks, MoE loss and router stats. **Initial primitive implemented** as `ADGINativeTransformer.forward_layer_range()`; it accepts already embedded hidden states, executes a half-open layer range, returns pre-final-norm states for intermediate ranges, and applies `final_norm` only when the range reaches `n_layers`. It does not expose KV cache or logits. Regression coverage compares sequential ranges against ordinary full forward and checks gradients, LCSI state reads, invalid bounds, and MoE auxiliary/router outputs. This completes the layer-range execution primitive. The periodic schedule and reducer integration are described in the later Phase 1/2 status below; do not read this historical phase note as the current implementation state.
- Phase 1: add a small exchange adapter and reducer with request-batch isolation tests. **Reducer primitive implemented** as `RequestLocalLatentReducer` in `adgi/inter_chunk_exchange.py`: learned request-local latent queries, optional prior latent state, masked chunk-summary attention, gated residual update, and strict per-row valid-chunk requirement. Tests cover batched-vs-independent request parity, padding-summary invariance, previous-state and learned-query gradients, and invalid masks. This completes the reducer primitive. The periodic schedule and `FullContextComputer` integration have since been implemented as the opt-in Phase 2 strategy-A prototype described below.
- Phase 2: add PICE strategy A to `FullContextComputer`, behind an explicit `exchange_interval` option; default remains disabled. **Initial strategy-A prototype implemented**: `exchange_interval=0` preserves the post-encoding fusion baseline; positive intervals retain each chunk's hidden states, execute shared layer ranges over chunk microbatches, expose the current request-local latents through LCSI cross-attention during each range, then update latents from position-aware masked chunk summaries. The implementation uses the request-local reducer from Phase 1, keeps every valid token in every layer, and returns executed token-layer evaluation counts plus exchange telemetry. The benchmark now sweeps intervals `0,2,4,8`. This is an opt-in research prototype, not a promoted default; numerical parity, quality, memory and hardware performance gates remain open.
- Phase 3: add parity/gradient/checkpoint tests and benchmark arms A0/A1/A2.
- Phase 4: run long-context held-out evaluation and target-hardware profiling.
- Phase 5: only then decide whether PICE becomes the default.

**Historical design boundary:** within this PICE proposal, exchange is an information-flow enhancement, not a shortcut around full-context computation. The 80-layer requirement belongs to that research track, not the current native-language bootstrap.


### PICE implementation accounting update

The opt-in prototype now retains the existing two-level compression contract: each chunk is compressed to `chunk_latent_count` local latents at every exchange boundary; the request-local reducer consumes the flattened valid chunk-latent bank and updates `latent_count` global latents. The normal `exchange_interval=0` path remains unchanged.

`estimate_full_context_compute(..., exchange_interval=S)` now reports:
- `pice_exchange_count = ceil(n_layers / S)`;
- per-layer token-to-global-latent reader projection and score/value MACs;
- per-boundary local chunk-latent compression MACs;
- per-boundary global reducer projection and score/value MACs;
- `estimated_pice_exchange_macs` and `estimated_pice_total_included_macs`.

The estimator models the current implementation's repeated latent K/V projections per chunk and per layer. It remains a mathematical MAC estimate, not a measured runtime model; norms, elementwise gates, memory traffic, kernel launches and synchronization are not included.


## 9. Current code status

The opt-in path is implemented in `FullContextComputer(exchange_interval=S)`:
- `S=0` preserves the post-encoding multi-latent baseline;
- `S>0` runs all chunks through shared layer ranges, lets each chunk read request-local global latents, compresses each chunk to `chunk_latent_count` local latents at each boundary, and updates global memory with `RequestLocalLatentReducer`;
- every valid token still traverses all configured Transformer layers;
- detached router telemetry is retained per stage while differentiable MoE auxiliary loss is weighted by valid token-layer count;
- the benchmark sweeps exchange intervals and records device/memory/latency metadata.

The estimator separately accounts for per-layer latent reader work, per-boundary local chunk compression, and per-boundary global reducer work. Exact-head CI and target-device performance/quality results remain mandatory before any default change.
