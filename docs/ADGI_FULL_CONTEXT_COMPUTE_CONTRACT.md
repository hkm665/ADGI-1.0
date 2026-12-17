# ADGI Full-Context Computation Contract

**Status:** Executable research baseline; production performance and quality gates remain open.  
**Implementation:** `adgi/full_context_compute.py`

## 1. Purpose and non-negotiable invariant

The complete admitted model request must not be reduced to stored text, an index, a summary or query-selected fragments before entering model computation. The canonical roadmap is 128K tokens for the first stable end-to-end milestone and 256K tokens for the formal first-generation design target. Every valid token produced by tokenizing the complete request must be processed by the shared Transformer encoder and have a differentiable path to the context representation consumed by the reasoning model.

A fixed byte-size fixture may be retained for raw-ingress stress testing, but it is not the model context specification or a mandatory standalone research target. The total request context is measured in tokens using the exact canonical serialization and tokenizer.

This does not mean every token remains simultaneously present in every attention operation. The baseline uses bounded local windows to control attention cost, then communicates globally through learned context latents.

## 2. Request-to-generation path

1. Verify the lossless request manifest.
2. Reconstruct the complete canonical serialized request (system, history, user, retrieved memory and tool framing/content).
3. Tokenize the complete serialization in one tokenizer call, preserving tokenizer behavior across intake chunk boundaries.
4. Validate tokenizer/model vocabulary compatibility and enforce the whole-request token budget from that same token sequence, including output reserve; reject overflow before any Transformer window executes.
5. Split the admitted token sequence into contiguous bounded windows without dropping valid tokens.
6. Encode every window through the same complete Native Transformer stack.
7. Use a learned local latent bank (four latent slots per chunk by default) to cross-attend over every token hidden state in that chunk. This is Perceiver-style learned compression, not one-vector mean pooling.
8. Add chunk-order position signals and concatenate all local chunk latents in source order.
9. Fuse all valid local chunk latents into the global context latent bank.
10. Supply the global latent vectors and mask to the existing LCSI cross-attention path during ordinary autoregressive generation.

The manifest supplied to `compute_manifest_context()` must therefore represent the exact canonical serialized request, not merely the raw current-user message. The 4 MiB raw-payload safety guard remains a separate ingress concern; the 128K/256K limits are token budgets.

For `generate_with_manifest_context()`, every row of `prompt_input_ids` must equal the tokenizer output for that same canonical manifest serialization. The adapter rejects mismatches before changing module train/eval modes or executing a Transformer layer. It tokenizes the manifest once, uses those exact IDs for budget admission and FullContext computation, and reserves `max_new_tokens`. This prevents a budget check on one string followed by generation from a different prompt.

Relevant adapters:
- `compute_manifest_context()`: verified manifest through full-context computation.
- `generate_with_manifest_context()`: verified manifest through context computation and the normal `model.generate(..., cognitive_state_mode="cross_attention")` path.

These adapters close the software path; they do not prove that an untrained model uses context accurately.

## 3. FullContextComputer baseline

The baseline performs:
- deterministic contiguous token chunking;
- shared Transformer encoding for every valid chunk;
- local learned-query cross-attention to produce multiple latent states per chunk (default four);
- chunk-order positional signals on each local latent;
- learned global latent-bank attention over all local chunk latents;
- a mean of local latents retained only as a diagnostic chunk summary, not as the global fusion input;
- return of context vectors, masks and auditable processed-token/chunk counts.

No query-conditioned chunk dropping is permitted in this path. Evidence retrieval may run alongside it, but cannot decide which chunks are omitted from full-context encoding.

Training uses activation checkpointing by default to reduce stored activations. Checkpointing trades recomputation for lower activation memory; gradient correctness and runtime overhead must be measured.

## 4. Complexity and resource accounting

Let (N) be token count, (W) local chunk window, (D) hidden width, (D_{ff}) feed-forward width, (L) layer count, (K) latent count and (C=lceil N/Wceil) chunk count.

Approximate dominant terms:
- dense global attention: (O(LN^2D));
- chunk-local attention: (O(LNWD));
- feed-forward stack: (O(LNDD_{ff}));
- local chunk compression: approximately (O(C K_c W D)) attention interactions, plus projections;
- global latent fusion: approximately (O(K_g C K_c D)) attention interactions, plus projections.

For (N=262{,}144), (W=2{,}048) and (L=80) in this 80-layer research cost model:
- 128 chunks are required;
- dense attention has approximately 68.7 billion token-pair positions per layer;
- local attention has approximately 537 million token-pair positions per layer;
- across 80 layers, local attention still has approximately 42.95 billion token-pair positions.

The 128x figure applies to attention pair-count comparison only. It is not a 128x reduction in total FLOPs or measured latency. Feed-forward work still processes every token at every layer. Projections, activations, memory traffic, padding and kernel efficiency also contribute.

For the default 80-layer profile with (D=256) and (D_{ff}=704), the three dense SwiGLU linear maps (gate, up and down) have a theoretical per-layer MAC count of:

[
3 	imes N 	imes D 	imes D_{ff}
]

At (N=262{,}144), this is approximately **141.7 billion MACs per layer**, or approximately **11.3 trillion MACs across 80 layers**, before attention projections, latent fusion, memory operations and other overhead. This is a formula-based estimate, not a measured runtime result. Actual MoE cost depends on expert width, routing and top-k; MoE is not automatically cheaper than dense SwiGLU.

## 5. Information bottleneck and source-of-truth rules

Multi-latent Perceiver-style chunk compression is less restrictive than reducing each chunk to one mean vector, but it remains lossy. A finite number of local and global latents may not preserve every exact name, number, source-code token, table cell or rare constraint.

Therefore:
- the original verified byte manifest is the source of truth for exact source content;
- context latents are global conditioning/navigation signals, not authoritative quotations;
- exact-span retrieval must preserve source chunk IDs and byte offsets;
- when exact details or provenance matter, retrieve and inspect the original span;
- do not describe the latent bank as lossless memory.

## 6. LCSI gate behavior

The existing LCSI cross-attention gates are initialized to zero to preserve original model behavior. The full-context encoder may process the complete request from the first step, while its downstream effect on reasoning logits remains suppressed until the gates learn to open.

Acceptance tests should distinguish:
1. successful context computation and token coverage;
2. gradient flow through the context encoder;
3. context influence on logits with gates deliberately opened;
4. learned context use after training.

Passing item 3 is an integration test, not proof of item 4.

## 7. Acceptance tests

### Coverage and integrity
- Optional byte-ingress stress fixtures retain their source digest; canonical context acceptance is measured by exact whole-request token budgets at 128K and 256K.
- The complete canonical serialization is tokenized once; the budget is computed from that exact token count without a second tokenizer pass.
- Output reserve is included and over-budget requests fail before the first Transformer chunk.
- Every valid token is assigned to exactly one chunk.
- Processed-token count equals tokenized input length.
- No chunk is dropped based on a query.

### Model and gradient path
- Every valid chunk is encoded by the shared Transformer stack.
- Changes in each chunk can affect the fused context representation.
- Gradients reach token embeddings in every chunk.
- With LCSI gates opened, changing a context token can change target logits.
- Padding-only chunks are excluded from latent fusion.
- Checkpointed and non-checkpointed paths are checked for gradient/numerical consistency.

### Generation integration
- `generate_with_manifest_context()` passes context vectors and masks through ordinary generation.
- Returned metadata includes source digest, source bytes, token count and processed chunk counts.
- No silent truncation or token-coverage mismatch is allowed.

### Performance and quality
- Benchmark 40/60/80 layers and multiple chunk sizes on named target hardware.
- Report peak memory, throughput, end-to-end latency and checkpoint overhead.
- Evaluate long-range dependencies and exact-detail tasks against matched-compute baselines.
- Do not infer production readiness from lightweight counting-model integration tests.

## 8. Known limitations and next experiments

Two full-context computation strategies are now available:
- baseline `exchange_interval=0`: each chunk traverses the complete shared stack, produces multiple local latents, then global fusion runs once;
- opt-in PICE `exchange_interval>0`: chunks exchange request-local global latents at layer-range boundaries while every valid token still traverses all configured layers.

PICE is implemented and covered by unit/gradient tests, but its long-context quality, peak memory and accelerator throughput have not yet been established. Compare intervals 2/4/8 against the post-encoding control at matched compute. Keep chunk order, masking, gradients and exact source provenance invariant across variants. Do not promote PICE to the default until paired quality and resource evidence supports it.


## 9. Compute cost accounting beyond attention pair counts

`estimate_full_context_compute()` separately estimates attention score/value MACs, Q/K/V/O projection MACs, SwiGLU or top-k expert MACs, and MoE router MACs. This avoids treating attention pair reduction as total-compute reduction.

For the default 80-layer profile (`d_model=256`, `d_ff=704`, 8 query heads, 4 KV heads), at 262,144 tokens and 2,048-token chunks, the current partial core estimate is approximately:
- attention score/value products: 22.0 trillion MACs;
- Q/K/V/O projections: 4.12 trillion MACs;
- dense SwiGLU: 11.33 trillion MACs;
- combined: 37.45 trillion MACs (about 74.9 TFLOPs if one MAC is counted as two floating-point operations).

These are mathematical operation-count estimates, not measured FLOPs/s or latency. They exclude embeddings, norms, residual/activation elementwise operations, LM head, optimizer, communication, kernel overhead and memory traffic. The attention count reflects the current explicit attention-mask implementation's mathematical score/value products; actual backend kernels and hardware may execute differently. Never treat this partial core estimate as a complete end-to-end operation count.


## MoE training objective preservation

Context-chunk execution uses the Native Transformer hidden-state-only path but
must not discard its MoE auxiliary objective. `FullContextComputer` returns
`moe_aux_loss`, formed as a valid-token-weighted mean of the per-microbatch
router balance losses. Training callers should add this context-side term to
the target-token language-model loss (whose own forward pass may also return a
MoE auxiliary term). This is not a globally recomputed router-balance loss over
the entire 256K-token request in one batch; the declared microbatch scope is explicit. Tests verify
non-zero context-side auxiliary loss and gradient flow to every layer's router.


## Padding-aware execution accounting

The cost estimator mirrors the current micro-batched execution shape: the final partial window is padded to `chunk_size` before the shared Transformer call. Attention score/value products and Q/K/V/O projections therefore process `chunk_count * chunk_size` slots per request. Dense SwiGLU also processes padded slots; MoE dispatch masks invalid tokens and its expert/router work is estimated over valid tokens. The estimator exposes `executed_token_slots_per_layer` and `padding_token_slots_per_layer` separately. This matters for small requests and non-divisible token counts; for long requests the final-window waste is bounded by less than one chunk. Compare a separate short-final-window pass only through device benchmarks because an extra launch can cost more than the saved arithmetic.


## Estimator scope refinement

The operation estimator reports local chunk self-attention Q/K/V/O
projections and score/value products separately from local Perceiver-style
chunk compression, global latent fusion, target-side LCSI cross-attention,
and (when PICE is enabled) per-layer latent reads plus per-boundary chunk
compression and global reduction. `estimated_context_encoder_macs` covers
the shared per-chunk Transformer stack; `estimated_pice_total_included_macs`
adds PICE communication work and target-side LCSI, while
`estimated_total_included_macs` selects the correct baseline or PICE path. The estimate still excludes embeddings, norms,
elementwise operations, LM head, optimizer, communication, kernel overhead and
memory traffic. For generation, requested `max_new_tokens` is an upper-bound
assumption; early EOS can reduce actual target-side work. This remains a
formula-based estimate, not a hardware runtime prediction.


The cost API distinguishes `batch_size` (number of full request contexts actually
encoded) from `target_batch_size` (number of prompts/target rows consuming the
shared latent memory). A single request encoded once and broadcast to two
prompts therefore counts one context-encoder pass and two target-side LCSI
passes; it must not double-count the expensive 256K-token context encoding.


## 10. Multi-latent chunk compression

The current implementation no longer feeds one masked-mean vector per chunk to
the global latent bank. Each chunk's token hidden states are read by a learned
local query bank (`chunk_latent_count=4` by default). The resulting local
latents are ordered by source chunk and become the keys/values for the global
latent bank. This increases the representational bandwidth per chunk while
keeping the local attention window bounded. It does not make compression
lossless; benchmark local latent counts 2/4/8 at matched compute and evaluate
rare-detail retention, ordering, table/code recall and contradiction handling.


For PICE, `exchange_interval=S` reports `ceil(n_layers/S)` exchange
boundaries. Each boundary performs multi-latent chunk compression and a
request-local reducer update; every layer also performs chunk-token reads from
the current global latent memory. The estimator counts the repeated K/V
projections for each chunk and does not reuse them across chunk rows. This
reflects the current implementation rather than an idealized shared projection.
