# ADGI Request-Local Lossless Context Intake

**Status:** Request-local ingestion and byte-span integrity MVP  
**Implementation:** `adgi/context_intake.py`, with lexical candidate retrieval in `adgi/context_retrieval.py`

## 1. Purpose

Accept a complete UTF-8 request, preserve it without silent truncation or text repair, and make every source byte recoverable by exact offset. This layer provides source integrity and evidence access. It does not itself provide a 600 KiB attention window, full-context Transformer computation, semantic retrieval or reasoning quality.

## 2. Capacity contract

| Setting | Current contract |
|---|---:|
| Required supported payload capacity | At least 614,400 bytes (600 KiB) |
| Default maximum request body | 1,048,576 bytes (1 MiB) |
| Default target chunk size | 8,192 bytes |
| Default minimum accepted non-empty request | 1 byte |

The 600 KiB figure is a supported-capacity target, **not** a minimum size for each request. Ordinary short prompts remain valid. Empty payloads, malformed UTF-8, invalid limits and payloads above the configured maximum fail explicitly.

## 3. Chunking and manifest

The intake implementation:
1. encodes text as strict UTF-8 or validates supplied UTF-8 bytes;
2. partitions the source into contiguous, non-overlapping chunks;
3. prefers paragraph or line boundaries when a suitable boundary occurs in the latter half of the target chunk;
4. otherwise ends at a valid UTF-8 code-point boundary;
5. records stable request-local chunk identity, zero-based index, half-open source byte offsets, byte length, SHA-256 digest and exact decoded text;
6. records the full-source byte length/digest and a canonical manifest digest.

Verification checks chunk identity and order, contiguous byte coverage, byte lengths, per-chunk digests, full-source digest and canonical manifest digest. Reconstruction must reproduce the original bytes exactly.

### Integrity is not authenticity

SHA-256 digests detect accidental or uncoordinated mutation. They are not digital signatures, proof of source identity, authorization, consent or privacy approval. A party able to rewrite both content and digest can create a new internally consistent manifest.

The manifest is request-local and in-memory. This module does not persist content, share memory across agents, bypass OGM ACL checks or change global memory state.

## 4. Exact source-span retrieval

Source spans use half-open byte offsets `[start_byte, end_byte)`. Retrieval must:
- validate the manifest before returning content;
- reject negative, reversed or out-of-range offsets;
- reject offsets that split a UTF-8 code point;
- return the exact original source bytes/text for the requested span;
- retain source digest and chunk provenance at the caller boundary.

Do not convert byte offsets into character indices without an explicit, verified mapping.

## 5. Lexical candidate retrieval

`adgi.context_retrieval.retrieve_context_chunks()` provides a bounded deterministic BM25 lexical candidate pass over verified chunks.

Current behavior:
- returns exact chunk IDs and source byte spans;
- uses stable source-order tie breaking;
- enforces a hard top-k ceiling;
- uses character-level terms for CJK text to favor recall.

Boundaries:
- this is lexical candidate generation, not semantic/vector search;
- it does not parse code, JSON, tables or document structure;
- it does not verify factual correctness or guarantee recall;
- zero candidates do not prove the source lacks an answer;
- callers must inspect and, where appropriate, rerank the returned evidence.

Lexical retrieval is an evidence-access aid. It must not filter the chunks sent to the mandatory full-context computation path.

## 6. Example

```python
from adgi.context_intake import (
    ingest_request_context,
    profile_context_manifest,
    retrieve_source_span,
    reconstruct_request_context,
)
from adgi.context_retrieval import retrieve_context_chunks

manifest = ingest_request_context(request_text)
profile = profile_context_manifest(manifest)
original = reconstruct_request_context(manifest)

candidates = retrieve_context_chunks(
    manifest,
    "KV cache 长上下文",
    top_k=5,
)
evidence = retrieve_source_span(manifest, start_byte, end_byte)
```

The profiler reports source-level intake statistics. Token count and active model window remain unknown until a tokenizer/model computation stage measures them.

## 7. Acceptance tests

- Accept a request of at least 614,400 UTF-8 bytes.
- Accept ordinary short non-empty requests.
- Reject malformed UTF-8 and over-limit requests explicitly.
- Reconstruct the exact original bytes.
- Detect missing, reordered or tampered chunks and manifest fields.
- Verify chunk offsets are contiguous, non-overlapping and cover the entire source.
- Retrieve valid exact spans and reject invalid or code-point-splitting offsets.
- Confirm retrieval results retain exact chunk IDs and source byte spans.

## 8. Next implementation gates

1. **Parser-aware segmentation:** add JSON, source-code, table and structured-document boundaries while preserving original byte ranges.
2. **Candidate diversity:** add semantic/vector and structured-field candidate generators as separate sources; fuse and rerank without discarding lexical provenance.
3. **Evaluation:** measure token density by content type, index build time, retrieval recall, selected evidence bytes and exact-span reconstruction separately.
4. **Full-context integration:** tokenize the complete reconstructed source in one tokenizer call and send every valid token through the full-context encoder.
5. **Governance:** add OGM/ACL-aware persistence only when explicitly required; re-check authorization on every read.

A successful intake test proves byte acceptance and source recoverability only. It does not prove retrieval recall, 600 KiB model execution, 80-layer feasibility, reasoning quality or production latency.
