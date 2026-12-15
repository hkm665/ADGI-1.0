# ADGI Request-Local Lossless Context Intake

**Status:** implemented MVP contract. This is an ingestion and byte-span integrity layer, not a 600 KiB Transformer attention window.

## Contract

- Default minimum accepted request body: **614,400 UTF-8 bytes (600 KiB)**.
- Default maximum request body: **1,048,576 bytes (1 MiB)**.
- Default target chunk size: **8,192 bytes**.
- Invalid UTF-8, undersized payloads, oversized payloads and invalid limits fail explicitly. No truncation or silent text repair is performed.
- The original payload is partitioned into contiguous, non-overlapping UTF-8-safe chunks. Paragraph/line boundaries are preferred when they fall in the latter half of the target chunk; otherwise the chunk ends at a valid UTF-8 code-point boundary.
- Every chunk records a stable request-local ID, zero-based index, half-open source byte offsets, byte length, SHA-256 digest and exact decoded text.
- The manifest records the full-source byte length/digest and a canonical manifest digest. Verification checks contiguous coverage, chunk identities, byte lengths, per-chunk digests, full-source digest and manifest digest.
- Exact source spans can be retrieved by byte offset. Offsets that split a UTF-8 code point are rejected.

## Example

```python
from adgi.context_intake import (
    ingest_request_context,
    profile_context_manifest,
    retrieve_source_span,
    reconstruct_request_context,
)

manifest = ingest_request_context(request_text)  # default 600 KiB–1 MiB
profile = profile_context_manifest(manifest)
original = reconstruct_request_context(manifest)
evidence = retrieve_source_span(manifest, start_byte, end_byte)
```

For smaller unit fixtures, callers may explicitly lower `min_bytes` and `max_bytes`. Production callers should retain the default ingress policy unless the product contract is intentionally changed.

## Trust and capability boundaries

- Chunk and manifest SHA-256 values detect accidental or uncoordinated mutation; they are **not signatures**, source authentication, authorization evidence or privacy approval.
- The manifest is request-local and in-memory. This module does not persist content, share context across agents, bypass OGM ACL checks or alter global memory.
- Chunking is paragraph/line-first with UTF-8 fallback. It does not yet parse code, JSON, tables or document structure.
- The module does not tokenize, embed, retrieve, summarize or send all source bytes to the model. The profiler deliberately reports token count and active model window as unknown.
- A successful 600 KiB intake proves complete byte acceptance and recoverable source spans only. It does not prove retrieval recall, model context capacity, reasoning quality, latency or 80-layer execution.

## Next implementation gates

1. Add parser-aware chunk boundaries for JSON, source code, tables and structured documents while preserving the original byte ranges.
2. Add a request-scoped lexical/semantic/structured index whose every candidate points to exact original spans.
3. Measure token density, index build time, retrieval recall, selected evidence bytes and exact-span reconstruction separately.
4. Add OGM/ACL-aware persistence only where the caller explicitly requests it; re-check ACL at every read.
5. Feed bounded, source-linked evidence into the 80-layer profile. Never treat summaries as authoritative evidence or imply that 600 KiB is simultaneously present in every attention layer.
