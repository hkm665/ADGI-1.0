



## 9. Chunked full-context encoding versus selective retrieval

A separate experimental implementation, `adgi/full_context_compute.py`, explores a second path: split the tokenized request into bounded windows, run every valid token through the shared Transformer stack, mean-pool each chunk into a chunk state, then use a small learned latent bank to fuse all chunk states. Those latents can be supplied through the existing LCSI cross-attention input path.

This is **not the same algorithm as query-conditioned retrieval**:

- **Selective retrieval:** processes only selected evidence tokens in the deep reasoning core. It is the lower-compute default, but can miss relevant evidence; exact-span fallback and recall evaluation are mandatory.
- **Chunked full-context encoding:** every valid input token is processed by the Transformer, with local attention bounded by chunk size. It reduces the attention interaction term from approximately (O(LN^2D)) to (O(LNWD)) for fixed chunk window (W), plus FFN work. It avoids query-time omission at the input-encoding stage, but is still computationally substantial.
- **Latent fusion:** global attention over chunk summaries is approximately (O(L_c cdot C cdot D)), where (L_c) is latent count and (C) is chunk count. It is a compact global communication channel, not lossless storage of every token.

For a worst-case byte-tokenized 600 KiB payload with (N=614{,}400), (W=2{,}048), and 80 layers:
- Dense all-token attention has about (N^2 approx 377.5) billion token-pair positions per layer.
- Chunked local attention has about (N cdot W approx 1.26) billion token-pair positions per layer, roughly 300 times fewer pair positions than dense attention.
- Across 80 layers, the chunked path still processes on the order of 100.7 billion token-pair positions. This is not “cheap”; actual FLOPs, wall time, activation memory and throughput must be profiled on target hardware.

The chunk encoder also mean-pools token hidden states before global fusion. That creates a lossy information bottleneck: exact names, numbers, code details and rare constraints may not survive in 32 latent vectors. Therefore:
1. Keep original bytes and exact source spans in the request-local intake layer.
2. Treat latent vectors as a global navigation/conditioning signal, not as authoritative evidence.
3. Retain selective exact-span retrieval for details and verification.
4. Benchmark retrieval-only, chunked-full-context-only and hybrid routes on the same sealed tasks and hardware.
5. Do not make chunked full-context encoding the default until quality, memory and latency gates are met.

The recommended direction is a **hybrid context fabric**: lossless source retention + cheap structured/lexical routing + optional chunked global encoding + query-conditioned exact evidence retrieval. The router should choose the compute path based on task complexity and evidence needs, while reporting the actual bytes, tokens, chunks and model work performed.
