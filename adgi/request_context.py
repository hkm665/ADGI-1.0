"""Lossless, request-scoped UTF-8 context intake and chunk manifests.

The manifest is an addressable index, not a model-token window. Original text is
retained in each chunk and can be reconstructed byte-for-byte.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
from typing import Any


MIN_CONTEXT_INGRESS_BYTES = 600 * 1024
DEFAULT_MAX_REQUEST_BYTES = 1024 * 1024
DEFAULT_CHUNK_BYTES = 16 * 1024


def _positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _utf8_boundary(data: bytes, offset: int) -> int:
    """Move an end offset left to the beginning of a UTF-8 code point."""
    while offset > 0 and offset < len(data) and (data[offset] & 0xC0) == 0x80:
        offset -= 1
    return offset


def _choose_chunk_end(data: bytes, start: int, chunk_bytes: int) -> int:
    limit = min(start + chunk_bytes, len(data))
    if limit == len(data):
        return limit

    # Prefer a paragraph/line/word boundary in the final 20% of the window.
    floor = start + max(1, (limit - start) * 4 // 5)
    candidates = [data.rfind(b"\n", floor, limit), data.rfind(b" ", floor, limit), data.rfind(b"\t", floor, limit)]
    boundary = max(candidates)
    if boundary >= floor:
        limit = boundary + 1

    end = _utf8_boundary(data, limit)
    if end <= start:
        raise ValueError("chunk_bytes is too small for the next UTF-8 code point")
    return end


@dataclass(frozen=True)
class ContextChunk:
    chunk_id: int
    start_byte: int
    end_byte: int
    sha256: str
    text: str

    @property
    def byte_length(self) -> int:
        return self.end_byte - self.start_byte


@dataclass(frozen=True)
class RequestContextManifest:
    schema_version: int
    encoding: str
    total_bytes: int
    source_sha256: str
    chunk_bytes: int
    chunks: tuple[ContextChunk, ...]

    def reconstruct_bytes(self) -> bytes:
        pieces: list[bytes] = []
        expected_start = 0
        for expected_id, chunk in enumerate(self.chunks):
            if chunk.chunk_id != expected_id:
                raise ValueError("chunk IDs must be contiguous and ordered")
            if chunk.start_byte != expected_start or chunk.end_byte <= chunk.start_byte:
                raise ValueError("chunk byte offsets must be contiguous and non-empty")
            piece = chunk.text.encode("utf-8")
            if len(piece) != chunk.byte_length or _sha256(piece) != chunk.sha256:
                raise ValueError(f"chunk {expected_id} failed byte-length or digest validation")
            pieces.append(piece)
            expected_start = chunk.end_byte
        reconstructed = b"".join(pieces)
        if expected_start != self.total_bytes or _sha256(reconstructed) != self.source_sha256:
            raise ValueError("manifest reconstruction does not match source length/digest")
        return reconstructed

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["chunks"] = [asdict(chunk) for chunk in self.chunks]
        return result


def ingest_request_context(
    payload: str | bytes,
    *,
    max_request_bytes: int = DEFAULT_MAX_REQUEST_BYTES,
    chunk_bytes: int = DEFAULT_CHUNK_BYTES,
) -> RequestContextManifest:
    """Validate and losslessly index one UTF-8 request payload.

    max_request_bytes is a byte-level ingress ceiling. It is deliberately
    independent of NativeTransformerConfig.max_seq_len.
    """
    max_request_bytes = _positive_int(max_request_bytes, "max_request_bytes")
    chunk_bytes = _positive_int(chunk_bytes, "chunk_bytes")

    if isinstance(payload, str):
        try:
            source = payload.encode("utf-8", errors="strict")
        except UnicodeEncodeError as exc:
            raise ValueError("payload contains invalid Unicode surrogate data") from exc
    elif isinstance(payload, bytes):
        source = payload
    else:
        raise TypeError("payload must be str or bytes")

    if len(source) > max_request_bytes:
        raise ValueError(
            f"request payload exceeds max_request_bytes ({len(source)} > {max_request_bytes})"
        )
    try:
        source.decode("utf-8", errors="strict")
    except UnicodeDecodeError as exc:
        raise ValueError("payload must be valid UTF-8; input was not modified") from exc

    chunks: list[ContextChunk] = []
    start = 0
    while start < len(source):
        end = _choose_chunk_end(source, start, chunk_bytes)
        raw_chunk = source[start:end]
        chunks.append(
            ContextChunk(
                chunk_id=len(chunks),
                start_byte=start,
                end_byte=end,
                sha256=_sha256(raw_chunk),
                text=raw_chunk.decode("utf-8", errors="strict"),
            )
        )
        start = end

    manifest = RequestContextManifest(
        schema_version=1,
        encoding="utf-8",
        total_bytes=len(source),
        source_sha256=_sha256(source),
        chunk_bytes=chunk_bytes,
        chunks=tuple(chunks),
    )
    # Fail closed if any future change breaks offsets, UTF-8 boundaries or digests.
    if manifest.reconstruct_bytes() != source:
        raise AssertionError("internal error: lossless context reconstruction failed")
    return manifest
