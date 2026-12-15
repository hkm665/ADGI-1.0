# ADGI Unified Technical Route Proposal — ChatGPT Independent Proposal

- Author: ChatGPT, independent proposal
- Version: 0.1 — 2026-12-16
- Status: submitted for peer review; not an approved architecture decision
- Scope: Native Transformer, 600 KiB+ context, LCSI, PICE, HCCP, MoE, exact evidence, resource optimization and governed memory.
- Decision rule: compare this proposal with Doubao's independent proposal and other submissions. Existing code or prior investment does not automatically win.

## 0. Executive recommendation

Build ADGI around a shared 80-layer Transformer cognitive backbone, but do not force one execution path to provide both perfect source fidelity and minimum compute.

Maintain two explicitly named sequence paths:

1. **Full-resolution reference path.** Every valid original token traverses every shared Transformer layer. Use contiguous token chunks, bounded local attention, chunk micro-batching, multi-latent chunk summaries and optional request-local cross-chunk communication. This is the correctness control and the default for exact-detail/high-risk tasks.
2. **Learned-compression path.** A causal, trainable, multi-rate compressor reduces sequence length before the deep backbone. Start with 2x compression, trained using continuation, reconstruction and teacher alignment. This is a separate efficiency candidate: compressed slots entering the backbone do not mean every original token traversed all 80 layers.

Both paths retain a separate **exact evidence plane** containing original UTF-8 bytes, manifest, tokenizer offsets and exact-span retrieval. Latent states must never become the only copy of code, numbers, JSON, dates, negation or source wording.

LCSI is the common interface for compact cognitive state. PICE is an optional mechanism for periodic request-local cross-chunk information exchange. Durable memory is a separately governed persistence system with ACL, provenance and versioning. KV compression, MoE, quantization, sparsity and checkpointing are independent optimization axes, not one combined compression ratio.

## 1. Goals and non-goals

### Goals
- Develop a general-purpose ADGI language model, not merely a retrieval/tool wrapper.
- Use 80 layers as the initial depth target; treat width, head count, GQA ratio, FFN expansion, MoE placement and parameter count as empirical variables.
- Support at least 600 KiB of UTF-8 source bytes, with a configurable larger intake ceiling.
- Ensure long-context information participates in model computation, not only retrieval metadata.
- Optimize useful correct work per second and per joule, not GPU occupancy percentage alone.
- Preserve exact source evidence, causal correctness and reproducible comparisons.

### Non-goals
- Equating 600 KiB with a fixed token count.
- Equating storage, embedding, retrieval or latent pooling with full-token computation.
- Claiming the compressed path sends every original token through all 80 layers.
- Promoting PICE, HCCP, MoE, low-bit quantization or sparse weights on theoretical MAC reduction alone.
- Replacing the existing ADGI architecture wholesale before controlled comparisons.

## 2. Architecture: five separate planes

| Plane | Responsibility | Representation | Boundary |
|---|---|---|---|
| Source fidelity | Preserve original content and provenance | UTF-8 bytes, manifest, byte/token offsets, hashes | Not model context |
| Token computation | Learn representations and generate language | Token states through shared Transformer | Not search results |
| Cognitive communication | Transfer bounded global information | LCSI latents, optional PICE state | Not lossless storage |
| Long-term memory | Persist governed reusable entities | Versioned records, ACL, provenance | Not request-local latent state |
| Resource optimization | Reduce memory/time/energy | KV, activation, parameter and kernel optimizations | No single global compression ratio |

Data flow:

Original bytes → strict validation and immutable request manifest → tokenize the reconstructed complete source once → split the token stream into contiguous windows.

Then branch:
- Reference: all valid token chunks → shared 80-layer trunk → per-chunk multi-latents → final global fusion; optionally PICE between layer ranges.
- Efficient: causal sequence compressor → shorter sequence → same or separately trained shared backbone → continuation/reconstruction/teacher-alignment objectives.

Both feed LCSI-conditioned reasoning/generation. Exact source spans remain available for evidence verification. Durable memory is optional, separately ACL-checked and never silently treated as shared model context.

## 3. Backbone and full-resolution long-context path

### 3.1 Native Transformer
- Use a conventional pre-norm residual Transformer block with tested normalization, attention, gated FFN and residual behavior.
- Keep 80 layers as the target profile. Do not treat a small smoke-test width (for example D=256) as a production capacity decision.
- Prefer GQA/MQA only after query/key/value projection widths and actual MACs are accounted for.
- Use fused scaled-dot-product attention where the backend supports the required masks and dtypes.
- Keep ordinary forward as the stable public model contract. Layer-range execution is an internal primitive and must be parity-tested against full forward.

### 3.2 Reference path
Let N be valid tokens, W local attention window, M=ceil(N/W) chunks, D hidden width, L=80.

- Tokenize the complete reconstructed source once, before chunking; do not reset BPE/tokenizer state at byte chunk boundaries.
- Partition token IDs into contiguous, non-overlapping windows and preserve global token positions and byte alignment.
- Every valid token must be evaluated by every shared layer. Padding is excluded from attention, pooling, router statistics and losses.
- Use bounded local attention, not an N×N dense attention matrix at the 600 KiB target.
- Each chunk emits multiple learned local latents. A request-local reducer fuses ordered chunk latents into a bounded global state.
- Optional PICE lets chunks read/update request-local global latents at layer-range boundaries. Keep it as an ablation, not an assumed default.

Approximate local attention interaction work is O(L N W D), rather than dense O(L N² D), before projection/FFN terms. This is not a FLOPs or wall-time prediction; exact MACs depend on GQA dimensions, projections, FFN topology, padding and kernel implementation.

### 3.3 Cross-chunk communication arms
- C0: final latent fusion only, no intermediate exchange.
- C1: exchange every 8 layers.
- C2: exchange every 4 layers.

Start with these controlled arms. Test every 2 layers only if the first sweep demonstrates a quality/resource reason. Keep latent count bounded and request-local; chunk order and absolute position must affect state. All-padding chunk rows must be excluded safely.

Recommendation: C0 remains the stable reference. C1/C2 cannot become default until paired long-context quality, gradient, memory and hardware benchmarks pass.

## 4. Learned sequence compression (HCCP)

### 4.1 Why a separate path
Chunking bounds attention span but leaves token-wise FFN and projection work approximately linear in N. A learned compressor can reduce positions entering the deep trunk, but it changes the information available to those layers. Therefore it is an efficiency model, not the same semantic contract as the full-resolution reference.

### 4.2 First algorithm: causal, boundary-aligned 2x
- Embed the full token stream.
- Group adjacent tokens into pairs and use a learned projection/gated pooling to create one compressed state per pair.
- A compressed state sourced from token interval [2i, 2i+2) may condition only targets strictly after that interval. It must not predict either token from its own source pair.
- Preserve source token ranges and byte spans for each compressed state.
- Train with next-token continuation at valid causal boundaries, source reconstruction and teacher alignment to full-resolution hidden states/logits.
- Introduce 4x/8x only after 2x passes quality and stability gates. Partial-block states require proof that every target is supervised exactly once and no future token enters its conditioning state.

Possible objective:

L = λc Lcontinuation + λr Lreconstruction + λd Ldistillation + λa Lalignment

Weights are experimental variables; do not choose them by intuition alone. Report each loss independently.

### 4.3 Promotion
The compressed path becomes a routing option only after statistically supported non-inferiority on exact-detail, reasoning and long-context tasks at a material end-to-end resource reduction. High-risk or unsupported tasks remain on the reference path.

## 5. LCSI, PICE and durable memory

- LCSI is the shared interface for compact cognitive state supplied to target-side reasoning/generation.
- State must carry explicit masks and source/provenance identifiers; version pins are required when state references durable records.
- PICE updates request-local global latents between layer ranges. It must not silently become durable memory.
- Durable memory uses explicit entity keys, versioning, ACL checks on every read, provenance and conflict handling.
- A memory handle is not shared model context and does not automatically remove prompt tokens.
- Exact evidence retrieval can select spans for grounding, but cannot decide which chunks are omitted from mandatory full-resolution computation.

## 6. Compute and hardware strategy

Optimize in this order:

1. Correctness: masks, causal positions, chunk order, padding, gradient parity and request isolation.
2. Kernel efficiency: fused SDPA, fused normalization/FFN where stable, contiguous layouts and fewer tensor copies.
3. Work batching: chunk micro-batching to amortize launch overhead without changing ordering or masks.
4. Activation memory: checkpoint layer ranges/chunks; measure recompute cost and peak allocated/reserved memory.
5. Mixed precision: BF16 first where hardware supports it; retain FP32 for sensitive accumulations as required.
6. Compilation/graph capture: test torch.compile/CUDA graphs only after eager correctness is stable.
7. Parallelism: profile tensor, pipeline, context and data parallelism at target scale; include communication/synchronization.
8. Parameter/KV compression: test quantization, low-rank and structured sparsity independently with actual supported kernels.

Every run must record exact commit/config/tokenizer/source digest/seed/data split; hardware/runtime/dtype/attention backend; valid and padded tokens/chunk count/microbatch size/token-layer evaluations; attention/FFN/PICE/compressor/KV MAC estimates separately; parameter/activation/checkpoint/KV bytes; peak allocated/reserved VRAM and host RAM; HBM/interconnect traffic where observable; p50/p95 latency, valid tokens/s, training step time, energy where reliable; failed and OOM configurations.

Translate 600 KiB bytes into actual token counts using the selected tokenizer. Never equate bytes with tokens.

## 7. Training plan

### Stage A — backbone correctness
Establish tokenizer, config, initialization, residual/norm/attention/FFN tests; validate 80-layer forward/backward, checkpoint resume and deterministic short-sequence training; record NLL/PPL/task baselines.

### Stage B — full-resolution long-context competence
Train/evaluate C0, then PICE C1/C2 as controlled variants. Include dependencies across chunks, contradictions, exact numbers/code/JSON, negation, distractors and evidence attribution. Keep source/document splits disjoint.

### Stage C — compression competence
Train HCCP 2x with continuation, reconstruction and teacher targets. Compare teacher and student on identical held-out examples. Diagnose 2x before adding higher ratios.

### Stage D — resource optimization
Tune microbatching, checkpointing, BF16, fused kernels, compilation and parallelism. Only then evaluate parameter and KV compression.

Resumable checkpoints include model/optimizer/scheduler/scaler states, RNG states, tokenizer/config fingerprints, data cursor and experiment metadata. Define recovery tests before large runs.

## 8. Inference and routing

1. Validate source bytes and manifest; reject invalid UTF-8 or corrupted source.
2. Tokenize the reconstructed full source once and preserve offsets.
3. Select path by task risk, context length, latency budget and validated capability: reference path for exact-detail/high-risk/unknown tasks; compressed path only for task classes proven non-inferior; exact evidence retrieval for post-answer verification.
4. Use chunk micro-batching, bounded KV cache and explicit cache invalidation.
5. Under memory pressure, reduce concurrent requests, then chunk microbatch size; use checkpoint/recompute where applicable and validated lower-memory dtype/kernel. Never silently drop source chunks.
6. If neither full-resolution nor validated compressed path fits, fail clearly or request a smaller scope. Do not claim full-context processing when only partial retrieval ran.

## 9. Integration with current workstreams

| Workstream | Treatment | Required contract |
|---|---|---|
| Native Transformer | Shared backbone | Stable ordinary forward; layer-range parity |
| Lossless intake | Keep | Exact bytes/manifest; strict validation; tokenize full source once |
| FullContextComputer | Reference path | Every valid token × all 80 layers; coverage/order/mask telemetry |
| LCSI | Cognitive interface | Masked, provenance-aware request-local state |
| PICE | Optional variant | C0/C1/C2 ablations; bounded global communication |
| HCCP | Separate efficient path | Causal 2x first; never mislabel as full-token/full-depth |
| MoE | Conditional FFN experiment | Valid-token-weighted auxiliary loss/router stats; explicit overflow |
| KV compression | Separate inference axis | Quality, cache memory and decode latency measured independently |
| Weight/activation compression | Separate resource axis | Real hardware kernels and quality impact |
| OGM/durable memory | Governed persistence | ACL, provenance, versioning; no shared-context assumption |

## 10. Risk register

| Risk | Failure | Countermeasure |
|---|---|---|
| Chunk boundary loss | BPE reset or missing cross-boundary facts | Tokenize whole source first; contiguous token partition |
| Latent information loss | Exact values/code/negation disappear | Preserve raw source; exact-span evidence; reconstruction |
| Causal leakage | Future tokens enter compressed state | Boundary-aligned targets; source ranges; adversarial tests |
| PICE defects | Cross-request mixing, NaNs, gradient errors | Request-local masks; independent-row parity; gradient tests |
| Compute explosion | Dense global attention or excessive exchange | Bounded windows/latents; profile exchange work |
| Hidden OOM | Checkpoints/workspaces dominate | Measure allocated/reserved and host memory; report OOM frontier |
| MoE imbalance | Router overflow or biased auxiliary loss | Valid-token weighting; cap/overflow telemetry |
| Hardware mismatch | Sparse/low-bit theory fails to speed device | Kernel-level benchmarks on deployment hardware |
| Benchmark overfit | Synthetic tests pass but real tasks fail | Diverse held-out tasks and multiple seeds |

## 11. Evaluation and promotion gates

Freeze these comparison arms:
- R0: short-context ordinary dense Transformer control.
- R1: long-context full-resolution chunked C0 reference.
- R2: R1 + PICE every 8 layers.
- R3: R1 + PICE every 4 layers.
- R4: causal HCCP 2x path.
- R5: R4 + PICE only if separately justified.
- R6: independent KV/weight/activation optimization arms.

Do not combine all optimizations in the first comparison. Understand isolated effects before selected combinations.

Quality suite: long-range dependencies at multiple chunk distances; cross-chunk contradictions and order reasoning; exact number/date/symbol/code/JSON/negation; exact evidence span attribution; distractor/near-duplicate robustness; short-prompt NLL/PPL; calibration and abstention.

Resource suite: valid tokens/s, end-to-end p50/p95, peak allocated/reserved VRAM, host RAM, energy, training cost and OOM frontier. Use at least three seeds for quality claims where feasible and publish confidence intervals. Mark hardware-incomparable results as such.

A variant advances only if correctness invariants pass; no leakage/padding/isolation/source-integrity defects remain; quality improves or is statistically non-inferior; resource gain is material and measured end-to-end; gains reproduce on deployment hardware or two representative classes; and rollback/configuration switch exists.

## 12. Milestones

| Milestone | Deliverable | Exit condition |
|---|---|---|
| M0 | Architecture ADR/interface freeze | Peer review resolves conflicting contracts |
| M1 | Native backbone baseline | 80-layer forward/backward/checkpoint parity |
| M2 | Lossless full-context reference | Exact source reconstruction and token coverage |
| M3 | C0/C1/C2 PICE comparison | Correctness plus paired quality/resource report |
| M4 | HCCP 2x isolated student | Causal proof plus teacher comparison |
| M5 | Resource optimization matrix | Reproducible target-hardware measurements |
| M6 | Routing/production candidate | Risk-based policy, rollback and sign-off |

Each owner submits branch/commit, changed interfaces, tests and exact CI IDs, hardware/config, results and unresolved risks. Code is not an architecture decision until accepted through ADR review.

## 13. Peer review questions

Please return one consolidated review with P0/P1/P2 severity and evidence:

1. Should 80 layers be the fixed initial target, or should depth be swept (40/60/80) before production profile commitment?
2. Is the two-path contract (full-resolution reference + causal compressed student) the right reconciliation of fidelity and compute?
3. Should PICE be preferred over hierarchical multi-scale token routing, recurrent memory or another long-context mechanism? What evidence supports that?
4. Is causal boundary-aligned 2x HCCP the right first compression experiment?
5. Which LCSI/PICE/durable-memory responsibilities must remain separate, and what are the minimal stable interfaces?
6. Which optimization should be tested first on the actual target GPU: microbatching, checkpointing, BF16/fused SDPA, compile, parallelism, KV compression or parameter compression?
7. What minimum task suite and statistical threshold should define non-inferiority?
8. Which assumptions are wrong, underspecified or incompatible with existing ADGI interfaces?

## 14. Evidence and status discipline

This is a proposal, not a claim that the design exists or has passed. Existing code is a prototype until exact-head tests and quality/resource experiments complete. Complexity statements are analytical estimates; no target-hardware speed, energy or memory claim is made here.

Every statement must be labelled as one of:
- Implemented: code exists at a named commit.
- Tested: named tests ran at an exact commit with outcome.
- Measured: benchmark ran on named hardware with raw results.
- Proposed: architecture described but not implemented.
- Accepted: explicitly selected through the architecture decision process.

Do not promote status by wording alone.
