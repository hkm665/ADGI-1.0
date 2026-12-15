

## 9. Current implementation status (2026-12-16)

The first request-ingress slice is now present in `adgi/request_context.py`:

- `ingest_request_context()` accepts UTF-8 text or bytes and enforces a byte-level ceiling independently of model `max_seq_len`.
- The current default ceiling is 1 MiB; the acceptance target remains at least 600 KiB (614,400 bytes).
- It creates deterministic contiguous chunks with UTF-8-safe byte offsets, per-chunk SHA-256 and a source SHA-256.
- `RequestContextManifest.reconstruct_bytes()` verifies contiguous IDs/offsets, each chunk digest, total byte count and the source digest.
- Invalid UTF-8 and over-limit payloads fail explicitly; there is no silent truncation or lossy decoding.
- The first regression suite is in `tests/test_request_context.py`, including mixed Chinese/English/code/JSON payloads, byte-limit rejection, malformed UTF-8, multibyte boundaries and exact reconstruction.

**Verification boundary:** these files have been committed to the PR branch, but the new exact-head tests have not yet been observed running. This is an ingress/manifest primitive only; semantic chunking, hierarchical retrieval, evidence reranking, exact-span query APIs, profiler integration and end-to-end 600 KiB model requests remain unimplemented. Do not claim the full 600 KiB capability until those phases pass their acceptance gates.
