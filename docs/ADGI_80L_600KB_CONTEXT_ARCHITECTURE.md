# ADGI 48-Layer Base and 600 KiB+ Context Design

> The filename retains its historical `80L` label for link compatibility; it is not the active architecture target.

**Document status:** Architecture proposal with an executable research baseline  
**Implementation location:** PR #71 (full-context computation + lossless request ingress; still Draft and not accepted)  
**Primary objective:** Ensure a request containing at least 600 KiB of UTF-8 text can be accepted without truncation, processed through a deep shared Transformer backbone, and inspected later at exact source-byte spans—without applying dense global attention to the entire request.

---

## 1. Executive design

ADGI separates three responsibilities that must work together:

1. **Lossless intake:** accept and preserve the complete request, including exact source-byte offsets and integrity checks.
2. **Full-context computation:** ensure every valid token in the request is processed by the shared Transformer encoder. Query-based retrieval must not decide which input chunks are allowed to participate in this path.
3. **Evidence recovery:** preserve the original source and make exact spans retrievable so details compressed by pooling or latent fusion can be checked against the source.

The intended flow is:

`UTF	ext{-}8 request → verified byte manifest → whole	ext{-}request tokenization → contiguous token chunks → shared Transformer stack → chunk states → global context latents → LCSI	ext{-}conditioned reasoning`

Exact source-span retrieval remains a parallel evidence path:

`verified byte manifest → lexical/structured/semantic candidate search → exact source spans → evidence verification`

The two paths are complementary. Retrieval is not a substitute for full-context computation; compressed context latents are not a substitute for the original source.

## 2. Requirements and terminology

### 2.1 Capacity is not a per-request minimum

- Required supported payload capacity: at least **614,400 UTF-8 bytes (600 KiB)**.
- Current intake default maximum: **1,048,576 bytes (1 MiB)**.
- Ordinary shorter, non-empty prompts must remain valid.
- The 600 KiB requirement describes a supported request size, not a requirement that every request be at least 600 KiB.

### 2.2 Bytes are not tokens

A 600 KiB UTF-8 request does not imply exactly 614,400 model tokens. Token count depends on tokenizer and content. Chinese, English, source code and JSON have different token densities. ByteTokenizer can approach one token per byte and is useful as a conservative capacity bound, not as a prediction of typical token count.

The system must record separately:
- source bytes;
- token count after the selected tokenizer;
- number of token chunks;
- number of valid tokens actually processed;
- context latent count;
- active reasoning sequence length.

Do not label byte capacity as model context-window capacity.

### 2.3 The 48-layer canonical base

The canonical ADGI Native Transformer base is fixed at **48 layers**. This is the active architecture decision for the current development line. This supersedes the earlier 80-layer proposal recorded in the historical PR #71 design. Adaptive computation may decide how many stages of the existing 48-layer stack to execute (for example 16/24/32/40/48); it does not dynamically add/remove physical layers or mutate the model architecture. The adaptive-compute policy is a deterministic research scaffold. Early exit is disabled unless a calibration artifact matches the exact model fingerprint and frozen benchmark; the policy is not wired into serving and does not establish quality parity. Any future physical layer-count change requires a separate architecture experiment and explicit review; it must not silently replace the 48-layer base.

## 3. Full-context computation baseline

The current executable baseline is `adgi/full_context_compute.py`.

1. Tokenize the complete reconstructed request in one tokenizer call. Do not tokenize independent byte chunks separately if doing so would reset BPE merges at boundaries.
2. Split the resulting token sequence into deterministic, contiguous windows.
3. Run every valid token window through the same shared Native Transformer stack.
4. Apply masked pooling to produce one representation per chunk, with a chunk-order signal.
5. Fuse all valid chunk representations using a learned global latent bank.
6. Pass the resulting context latents and mask through the existing LCSI cross-attention route during normal reasoning/generation.

**Mandatory invariant:** no valid source chunk may be dropped from the full-context computation because it was not selected by a query.

The full-context path processes every token, but it does not retain every token's identity in the final latent bank. Pooling and finite latent capacity are lossy compression. This distinction must remain explicit in implementation, documentation and product claims.

## 4. Compute model and why chunking is necessary

Let:
- (N): token count after tokenization;
- (W): tokens per local chunk;
- (D): hidden width;
- (D_{ff}): feed-forward width;
- (L): Transformer layer count;
- (K): number of global context latents;
- (C=lceil N/Wceil): number of chunks.

Approximate dominant terms:

| Operation | Approximate scaling | Meaning |
|---|---:|---|
| Dense global self-attention | (O(LN^2D)) | Every token can attend to every other token in each layer |
| Chunk-local self-attention | (O(LNWD)) | Attention is bounded to a local window |
| Feed-forward stack | (O(LND D_{ff})) | Still evaluates every token at every layer |
| Global latent fusion | (O(KCD)) | Latents aggregate information across chunk states; exact cost depends on implementation |

For a conservative byte-tokenized case with (N=614{,}400), (W=2{,}048), and (L=48):

- (C=300) chunks.
- Dense attention has about 377.5 billion token-pair positions per layer.
- Chunk-local attention has about 1.26 billion token-pair positions per layer.
- The local-attention pair count is approximately 300 times smaller than dense global attention.
- Across 48 layers, the local-attention count is still about 60.4 billion token-pair positions.

These are operation-count comparisons, not measured FLOPs, speedups, memory use or latency. They exclude projections, feed-forward layers, activations, memory traffic, padding, kernel efficiency and hardware behavior. Chunking reduces the attention interaction term; it does not make a 600 KiB / 48-layer workload inexpensive.

## 5. Global communication and information preservation

### 5.1 Current baseline: post-encoding latent fusion

Each chunk is encoded independently by the shared stack. A learned local query bank (four slots by default) cross-attends over all token hidden states in that chunk. The ordered local latents are then read by the global latent bank. This creates a higher-bandwidth global conditioning representation while keeping token-level attention local.

Known limitation: multiple local latents reduce the one-vector-per-chunk bottleneck but do not remove lossy compression. A finite local/global latent budget can still lose rare names, exact numbers, code symbols, ordering details or low-frequency constraints. The source manifest remains authoritative for exact details.

### 5.2 Implemented opt-in experiment: periodic inter-chunk exchange (PICE)

`FullContextComputer(exchange_interval=S)` now provides an opt-in PICE path. The default `exchange_interval=0` retains post-encoding fusion as the control. For positive S:

1. Every chunk enters the same shared Transformer layer range.
2. At each layer, chunk tokens can read the request-local global latent memory through LCSI cross-attention.
3. At each range boundary, every chunk is compressed into `chunk_latent_count` learned local latents.
4. A request-local reducer attends over the ordered valid local-latent bank and updates the global latent memory.
5. The next layer range consumes the updated global memory.

The prototype currently supports exchange intervals 1/2/4/8 (bounded by model depth); benchmark sweeps include 0/4/8 by default. It keeps request rows isolated and preserves all valid tokens through all configured Transformer layers.

This is implemented and unit-tested as an opt-in research variant. It is **not** the production default: exact-head CI, target-hardware profiling, and long-context quality comparisons remain open. PICE must be compared with the post-encoding control at matched compute.

### 5.3 Preserve exact evidence separately

The byte manifest and exact-span API provide source fidelity. Retrieval can use lexical, structured and later semantic candidate generators, but each result must retain source chunk IDs and byte offsets. Candidate ranking is not factual verification. When exact details matter, fetch and inspect the original span.

## 6. Intake, computation and retrieval contracts

| Layer | Responsibility | Must not claim |
|---|---|---|
| Request intake | Preserve complete UTF-8 source and verify integrity | That the model has processed the request |
| Tokenization | Convert the whole source into model tokens and record counts | That byte count equals token count |
| Full-context encoder | Process every valid token through the shared stack | That pooled latents are lossless |
| LCSI reasoning path | Make context latents available to the reasoning model | That zero-initialized gates already use context effectively |
| Evidence retrieval | Recover exact source spans for inspection | That retrieval replaces full-context computation or guarantees recall |
| Runtime profiler | Measure bytes, tokens, chunks, latency and memory | That estimates are measured performance |

## 7. Validation and benchmark plan

Run the same sealed task set across:
- adaptive execution depths of 16, 24, 32, 40 and 48 layers using the same frozen 48-layer checkpoint;
- multiple chunk sizes, including 1,024, 2,048 and 4,096 tokens;
- post-encoding fusion versus periodic exchange every 4 or 8 layers;
- full-context-only, evidence-retrieval-only diagnostic baseline, and combined hybrid path.

Record at minimum:
- exact source byte count and digest;
- tokenizer identity/version and token count;
- chunk count, valid-token coverage and processed-token count;
- peak accelerator memory and host memory;
- tokens/second, end-to-end latency and batch size;
- training step time, gradient norm and activation-checkpoint overhead;
- task quality, long-range dependency accuracy and exact-detail recall;
- evidence-span precision/recall and provenance correctness.

A valid benchmark must identify hardware, software versions, dtype, attention backend, batch size, sequence distribution, warm-up policy and measurement method. Compare quality at matched compute budgets as well as matched executed depth.

## 8. Acceptance gates

### Gate A — lossless intake
- Accept a 600 KiB+ UTF-8 request without truncation.
- Accept ordinary shorter prompts.
- Verify full-source and per-chunk digests.
- Reconstruct the exact original bytes.
- Reject malformed UTF-8, invalid spans and over-limit requests explicitly.

### Gate B — complete token coverage
- Tokenize the complete reconstructed source in one call.
- Demonstrate every valid token belongs to exactly one contiguous chunk.
- Demonstrate processed-token count equals tokenized-token count.
- Demonstrate padding-only chunks do not contaminate global fusion.

### Gate C — differentiable full-context path
- Show gradients reach embeddings for tokens in every chunk.
- Show changes in every chunk can affect the fused context representation.
- With trained/open LCSI gates, show context changes can affect target logits.
- Verify checkpointed and non-checkpointed training paths are numerically and gradient consistent within defined tolerances.

### Gate D — resource feasibility
- Complete 16/24/32/40/48 executed-depth benchmarks at the target request sizes, without changing the physical 48-layer architecture.
- Report peak memory, throughput and latency on named hardware.
- Define service limits and failure behavior; do not silently truncate or drop chunks.

### Gate E — quality and global communication
- Compare post-encoding fusion with periodic exchange.
- Evaluate long-range dependencies, exact names/numbers/code constraints and contradiction cases.
- Demonstrate improvements against matched-compute baselines before changing production defaults.

## 9. Current implementation boundary

Historical note: PR #71 introduced an 80-layer proposal alongside lossless request intake, exact byte-span retrieval, full-context computation, multi-latent chunk compression and opt-in PICE. The 80-layer target is superseded; the current canonical base is 48 layers.

The current baseline does **not** establish:
- production feasibility for 600 KiB at 48 layers on unspecified hardware;
- reasoning-quality improvement;
- lossless preservation of every token in the finite latent representation;
- production promotion of periodic inter-chunk exchange;
- semantic retrieval recall or factual verification.

The correct product claim is narrower: ADGI is building a lossless request-ingress path and a full-token chunked Transformer computation path, with exact evidence recovery as a separate safeguard. End-to-end capability requires passing all acceptance gates above.
