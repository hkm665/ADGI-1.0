"""Lossless request-local UTF-8 context intake with byte-addressable chunk manifests.

This module accepts and indexes the full request payload. It does not send every
byte to the Transformer, persist data globally, or bypass OGM/ACL policy.
"""
from __future__ import annotations

import hashlib
import json
from typing import Any

CONTEXT_INTAKE_SCHEMA = "adgi-request-context-manifest-v1"
# Raw-byte safety guard only. The authoritative model request limit is token-based
# and enforced by context_budget.py; this is deliberately not a 600 KiB context cap.
DEFAULT_MAX_REQUEST_BYTES = 4 * 1024 * 1024
DEFAULT_MAX_RETAINED_SOURCE_BYTES = 64 * 1024 * 1024
DEFAULT_CHUNK_BYTES = 8 * 1024
CHUNKING_POLICY = "paragraph-first-utf8-safe-contiguous-v1"


def _require_int(name: str, value: Any, *, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def _payload_bytes(payload: str | bytes) -> bytes:
    if isinstance(payload, str):
        try:
            raw = payload.encode("utf-8", errors="strict")
        except UnicodeEncodeError as exc:
            raise ValueError("context payload contains invalid Unicode surrogate data") from exc
    elif isinstance(payload, bytes):
        raw = payload
    else:
        raise TypeError("payload must be str or bytes")
    if not raw:
        raise ValueError("context payload must not be empty")
    try:
        raw.decode("utf-8", errors="strict")
    except UnicodeDecodeError as exc:
        raise ValueError("context payload must be valid UTF-8") from exc
    return raw


def _manifest_digest(manifest: dict[str, Any]) -> str:
    unsigned = {key: value for key, value in manifest.items() if key != "manifest_sha256"}
    canonical = json.dumps(
        unsigned, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def _utf8_safe_end(raw: bytes, start: int, proposed_end: int) -> int:
    end = min(proposed_end, len(raw))
    while end > start and end < len(raw) and (raw[end] & 0xC0) == 0x80:
        end -= 1
    return end


def _next_chunk_end(raw: bytes, start: int, chunk_bytes: int) -> int:
    limit = min(start + chunk_bytes, len(raw))
    if limit == len(raw):
        return limit

    # Prefer a paragraph or line boundary in the latter half of the chunk.
    search_start = start + max(1, chunk_bytes // 2)
    paragraph = raw.rfind(b"\n\n", search_start, limit)
    if paragraph >= 0:
        return paragraph + 2
    line = raw.rfind(b"\n", search_start, limit)
    if line >= 0:
        return line + 1

    end = _utf8_safe_end(raw, start, limit)
    if end <= start:
        raise ValueError("chunk_bytes is too small for the next UTF-8 code point")
    return end


def ingest_request_context(
    payload: str | bytes,
    *,
    min_bytes: int = 1,
    max_bytes: int = DEFAULT_MAX_REQUEST_BYTES,
    chunk_bytes: int = DEFAULT_CHUNK_BYTES,
) -> dict[str, Any]:
    """Accept the complete request or reject it; never silently truncate.

    Chunk offsets are half-open UTF-8 byte ranges into the original payload.
    Chunk text is an exact decode of those bytes, not a normalized summary.
    """
    min_bytes = _require_int("min_bytes", min_bytes, minimum=0)
    max_bytes = _require_int("max_bytes", max_bytes, minimum=1)
    chunk_bytes = _require_int("chunk_bytes", chunk_bytes, minimum=4)
    if max_bytes < min_bytes:
        raise ValueError("max_bytes must be >= min_bytes")

    raw = _payload_bytes(payload)
    byte_count = len(raw)
    if byte_count < min_bytes:
        raise ValueError(f"context payload is below minimum: {byte_count} < {min_bytes} bytes")
    if byte_count > max_bytes:
        raise ValueError(f"context payload exceeds maximum: {byte_count} > {max_bytes} bytes")

    source_sha256 = hashlib.sha256(raw).hexdigest()
    request_id = f"req-{source_sha256[:20]}"
    chunks = []
    start = 0
    index = 0
    while start < byte_count:
        end = _next_chunk_end(raw, start, chunk_bytes)
        chunk_bytes_value = raw[start:end]
        chunks.append({
            "chunk_id": f"{request_id}-chunk-{index:06d}",
            "index": index,
            "start_byte": start,
            "end_byte": end,
            "byte_length": len(chunk_bytes_value),
            "sha256": hashlib.sha256(chunk_bytes_value).hexdigest(),
            "text": chunk_bytes_value.decode("utf-8", errors="strict"),
        })
        start = end
        index += 1

    manifest = {
        "schema": CONTEXT_INTAKE_SCHEMA,
        "request_id": request_id,
        "encoding": "utf-8",
        "source_byte_length": byte_count,
        "source_sha256": source_sha256,
        "min_request_bytes": min_bytes,
        "max_request_bytes": max_bytes,
        "target_chunk_bytes": chunk_bytes,
        "chunking_policy": CHUNKING_POLICY,
        "chunk_count": len(chunks),
        "chunks": chunks,
    }
    manifest["manifest_sha256"] = _manifest_digest(manifest)
    verify_context_manifest(manifest)
    return manifest


def verify_context_manifest(manifest: dict[str, Any]) -> bytes:
    """Verify manifest identity, contiguous byte coverage and every chunk digest."""
    if not isinstance(manifest, dict) or manifest.get("schema") != CONTEXT_INTAKE_SCHEMA:
        raise ValueError("unsupported request context manifest schema")
    if manifest.get("encoding") != "utf-8" or manifest.get("chunking_policy") != CHUNKING_POLICY:
        raise ValueError("context manifest encoding or chunking policy is unsupported")
    source_length = manifest.get("source_byte_length")
    if isinstance(source_length, bool) or not isinstance(source_length, int) or source_length <= 0:
        raise ValueError("context manifest source_byte_length must be a positive integer")
    min_request_bytes = _require_int(
        "manifest min_request_bytes", manifest.get("min_request_bytes"), minimum=0
    )
    max_request_bytes = _require_int(
        "manifest max_request_bytes", manifest.get("max_request_bytes"), minimum=1
    )
    target_chunk_bytes = _require_int(
        "manifest target_chunk_bytes", manifest.get("target_chunk_bytes"), minimum=4
    )
    if max_request_bytes < min_request_bytes or not min_request_bytes <= source_length <= max_request_bytes:
        raise ValueError("context manifest source length violates its declared request limits")
    source_digest = manifest.get("source_sha256")
    if not isinstance(source_digest, str) or len(source_digest) != 64:
        raise ValueError("context manifest source_sha256 must be a SHA-256 hex digest")
    request_id = manifest.get("request_id")
    if not isinstance(request_id, str) or not request_id.startswith("req-"):
        raise ValueError("context manifest request_id is invalid")
    chunks = manifest.get("chunks")
    if not isinstance(chunks, list) or not chunks:
        raise ValueError("context manifest requires a non-empty chunk list")
    chunk_count = manifest.get("chunk_count")
    if isinstance(chunk_count, bool) or not isinstance(chunk_count, int) or chunk_count != len(chunks):
        raise ValueError("context manifest chunk_count does not match chunks")

    pieces = []
    expected_start = 0
    for index, chunk in enumerate(chunks):
        if (
            not isinstance(chunk, dict)
            or isinstance(chunk.get("index"), bool)
            or not isinstance(chunk.get("index"), int)
            or chunk.get("index") != index
            or chunk.get("chunk_id") != f"{request_id}-chunk-{index:06d}"
        ):
            raise ValueError("context chunks must have contiguous zero-based indices and IDs")
        start, end = chunk.get("start_byte"), chunk.get("end_byte")
        if (
            isinstance(start, bool) or not isinstance(start, int)
            or isinstance(end, bool) or not isinstance(end, int)
            or start != expected_start or end <= start
        ):
            raise ValueError("context chunk byte ranges must be contiguous and non-empty")
        text = chunk.get("text")
        if not isinstance(text, str):
            raise ValueError("context chunk text must be a string")
        try:
            piece = text.encode("utf-8")
        except UnicodeEncodeError as exc:
            raise ValueError("context chunk text is not valid UTF-8") from exc
        byte_length = chunk.get("byte_length")
        if (
            isinstance(byte_length, bool) or not isinstance(byte_length, int)
            or len(piece) != end - start or byte_length != len(piece)
        ):
            raise ValueError("context chunk byte length does not match its offsets")
        if byte_length > target_chunk_bytes:
            raise ValueError("context chunk exceeds the declared target_chunk_bytes")
        if hashlib.sha256(piece).hexdigest() != chunk.get("sha256"):
            raise ValueError("context chunk digest mismatch")
        pieces.append(piece)
        expected_start = end

    raw = b"".join(pieces)
    if expected_start != manifest.get("source_byte_length") or len(raw) != expected_start:
        raise ValueError("context chunks do not cover the declared source byte length")
    actual_source_digest = hashlib.sha256(raw).hexdigest()
    if actual_source_digest != source_digest:
        raise ValueError("context source digest mismatch")
    if request_id != f"req-{actual_source_digest[:20]}":
        raise ValueError("context request_id does not match source digest")
    if _manifest_digest(manifest) != manifest.get("manifest_sha256"):
        raise ValueError("context manifest digest mismatch")
    return raw


def reconstruct_request_context(manifest: dict[str, Any]) -> str:
    """Reconstruct the exact original UTF-8 request text from verified chunks."""
    return verify_context_manifest(manifest).decode("utf-8", errors="strict")


def retrieve_source_span(
    manifest: dict[str, Any], start_byte: int, end_byte: int
) -> str:
    """Return an exact original UTF-8 span; offsets inside a code point are rejected."""
    raw = verify_context_manifest(manifest)
    if (
        isinstance(start_byte, bool) or not isinstance(start_byte, int)
        or isinstance(end_byte, bool) or not isinstance(end_byte, int)
        or start_byte < 0 or end_byte <= start_byte or end_byte > len(raw)
    ):
        raise ValueError("source span must be a non-empty in-range byte interval")
    try:
        return raw[start_byte:end_byte].decode("utf-8", errors="strict")
    except UnicodeDecodeError as exc:
        raise ValueError("source span boundaries must align to UTF-8 code points") from exc


def profile_context_manifest(manifest: dict[str, Any]) -> dict[str, Any]:
    """Report ingress and chunk metrics without inventing token/attention counts."""
    raw = verify_context_manifest(manifest)
    sizes = [chunk["byte_length"] for chunk in manifest["chunks"]]
    return {
        "schema": "adgi-request-context-profile-v1",
        "request_id": manifest["request_id"],
        "source_byte_length": len(raw),
        "source_sha256": manifest["source_sha256"],
        "chunk_count": len(sizes),
        "min_chunk_bytes": min(sizes),
        "max_chunk_bytes": max(sizes),
        "mean_chunk_bytes": sum(sizes) / len(sizes),
        "retained_source_bytes": sum(sizes),
        "source_coverage_complete": sum(sizes) == len(raw),
        "token_count": None,
        "model_active_window_tokens": None,
        "interpretation_boundary": (
            "Lossless request-local intake and byte-span indexing only; no tokenizer, "
            "retrieval-recall, model-context, latency, or reasoning-capability claim."
        ),
    }
