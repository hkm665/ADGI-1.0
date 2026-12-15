# ADGI Request-Local Lossless Context Intake

**Status:** implemented MVP contract. This is an ingestion and byte-span integrity layer, not a 600 KiB Transformer attention window.

## Contract

- Supported request capacity: **at least 614,400 UTF-8 bytes (600 KiB)**. This is not a minimum payload size; ordinary smaller requests remain valid.
- Default maximum request body: **1,048,576 bytes (1 MiB)**.
- Default target chunk size: **8,192 bytes**.
- Empty payloads, invalid UTF-8, oversized payloads and invalid limits fail explicitly. Smaller non-empty requests are accepted. No truncation or silent text repair is performed.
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
from adgi.context_retrieval import retrieve_context_chunks

manifest = ingest_request_context(request_text)  # default 1 byte–1 MiB; supports payloads >=600 KiB
profile = profile_context_manifest(manifest)
original = reconstruct_request_context(manifest)
candidates = retrieve_context_chunks(manifest, "KV cache 长上下文", top_k=5)
evidence = retrieve_source_span(manifest, start_byte, end_byte)
```

The default `min_bytes=1` permits ordinary short prompts; the 600 KiB requirement is a capacity target, not a lower bound on every request. The default maximum remains 1 MiB.

## Trust and capability boundaries

- Chunk and manifest SHA-256 values detect accidental or uncoordinated mutation; they are **not signatures**, source authentication, authorization evidence or privacy approval.
- The manifest is request-local and in-memory. This module does not persist content, share context across agents, bypass OGM ACL checks or alter global memory.
- Chunking is paragraph/line-first with UTF-8 fallback. It does not yet parse code, JSON, tables or document structure.
- `adgi.context_retrieval.retrieve_context_chunks()` adds a bounded, deterministic BM25 lexical candidate pass over verified chunks. It returns exact chunk IDs and byte spans, with stable source-order tie breaking and a hard top-k ceiling. CJK text currently uses character-level terms to favor recall.
- Lexical retrieval is not semantic/vector retrieval, structured parsing, factual verification or a guarantee of recall. The caller must inspect/rerank returned evidence; a zero-result response is not proof that the source contains no answer.
- The intake profiler deliberately reports token count and active model window as unknown.
- A successful 600 KiB intake proves complete byte acceptance and recoverable source spans only. It does not prove retrieval recall, model context capacity, reasoning quality, latency or 80-layer execution.

## Next implementation gates

1. Add parser-aware boundaries for JSON, source code, tables and structured documents while preserving original byte ranges.
2. Add semantic/vector and structured-field retrieval as separate candidate generators; fuse/rerank without discarding lexical provenance.
3. Measure token density, index build time, retrieval recall, selected evidence bytes and exact-span reconstruction separately.
4. Add OGM/ACL-aware persistence only where the caller explicitly requests it; re-check ACL at every read.
5. Feed bounded, source-linked evidence into the 80-layer profile. Never treat summaries as authoritative evidence or imply that 600 KiB is simultaneously present in every attention layer.
