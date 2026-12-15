



## 9. Full-context computation and evidence retrieval are separate duties

The executable research baseline in `adgi/full_context_compute.py` splits the complete tokenized request into bounded windows, runs every valid token through the same shared Transformer stack, pools each chunk into a chunk state, and fuses all chunk states into learned context latents. Those latents enter the reasoning pass through the existing LCSI cross-attention path.

This full-context path is the required computational baseline: **no valid input chunk may be omitted because a query did not retrieve it**. Selective retrieval is supplemental, not a substitute for full-context computation.

For N tokens, chunk window W, hidden width D, FFN width D_ff, layer count L and K global latents:

- Dense global attention: O(L * N² * D).
- Chunk-local attention: O(L * N * W * D).
- Feed-forward work remains O(L * N * D * D_ff).
- Global latent fusion over C=N/W chunk summaries is approximately O(K * C * D).

At the worst-case byte-tokenizer estimate N=614,400, W=2,048 and L=80:
- Dense attention has approximately 377.5 billion token-pair positions per layer.
- Chunk-local attention has approximately 1.26 billion token-pair positions per layer, about 300 times fewer.
- Across 80 layers, that is still approximately 100.7 billion token-pair positions. This is an order-of-growth estimate, not a measured speedup or production feasibility result.

The chunk mean-pooling and latent bank are lossy. They enable global conditioning but cannot guarantee retention of every name, number, code token or rare constraint. The complete design therefore has two complementary guarantees:

1. **Full-context computation:** every valid token traverses the shared Transformer stack and contributes to global context latents.
2. **Evidence recoverability:** original bytes remain intact in the request-local manifest; exact source spans can be fetched to verify details, resolve ambiguity and provide provenance.

The system must not silently replace the first guarantee with query retrieval, nor replace the second with a lossy latent summary. The next research extension is periodic inter-chunk latent exchange at intermediate layers, compared against the current post-encoding fusion baseline. Benchmark 40/60/80 layers and multiple chunk windows for quality, peak memory, throughput and latency on target hardware before setting a production default.
