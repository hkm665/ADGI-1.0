"""Lossless fixed-width ADGI code-stream prototype.

This module maps raw Unicode text spans directly to one- or two-character
ADGI codes. It does not tokenize through conventional token IDs. The binary
container stores explicit segment widths and lengths so decoding is positional,
not prefix-based. Unknown text is preserved as UTF-8 fallback segments.
"""
from __future__ import annotations

import hashlib
import struct
from typing import Mapping

_MAGIC = b"ADGI"
_FORMAT_VERSION = 1
_HEADER = struct.Struct(">4sBHIQ32s")
_SEGMENT = struct.Struct(">BBII")
_KIND_CODE = 1
_KIND_RAW = 2
_MAX_VERSION_BYTES = 65535
_MAX_SEGMENTS = 0xFFFFFFFF


class CodecError(ValueError):
    """Raised when a dictionary or encoded stream violates the codec format."""


def _validate_dictionary(dictionary: Mapping[str, str]) -> dict[str, str]:
    if not isinstance(dictionary, Mapping):
        raise CodecError("dictionary must be a mapping of source text to code")
    normalized: dict[str, str] = {}
    seen_codes: set[str] = set()
    for source, code in dictionary.items():
        if not isinstance(source, str) or not source:
            raise CodecError("dictionary source strings must be non-empty strings")
        if not isinstance(code, str) or len(code) not in (1, 2):
            raise CodecError("ADGI codes must contain exactly one or two characters")
        try:
            raw = code.encode("ascii")
        except UnicodeEncodeError as exc:
            raise CodecError("prototype code characters must be single-byte ASCII") from exc
        if any(byte < 0x21 or byte > 0x7E for byte in raw):
            raise CodecError("code characters must be printable non-space ASCII")
        if code in seen_codes:
            raise CodecError("each ADGI code must identify exactly one source string")
        seen_codes.add(code)
        normalized[source] = code
    return normalized


def _build_trie(dictionary: Mapping[str, str]) -> dict:
    root: dict = {}
    for source, code in dictionary.items():
        node = root
        for char in source:
            node = node.setdefault(char, {})
        node[None] = code
    return root


def _match_at(text: str, start: int, trie: dict) -> tuple[int, str] | None:
    node = trie
    best: tuple[int, str] | None = None
    pos = start
    while pos < len(text) and text[pos] in node:
        node = node[text[pos]]
        pos += 1
        if None in node:
            best = (pos, node[None])
    return best


def _append_segment(segments: list, kind: int, width: int, count: int, payload: bytes) -> None:
    if segments and segments[-1][0] == kind and segments[-1][1] == width:
        old_kind, old_width, old_count, old_payload = segments[-1]
        segments[-1] = (old_kind, old_width, old_count + count, old_payload + payload)
    else:
        segments.append((kind, width, count, payload))


def encode_text(
    text: str,
    dictionary: Mapping[str, str],
    *,
    dictionary_version: str = "1",
) -> bytes:
    """Encode text into a lossless ADGI stream using longest registered spans."""
    if not isinstance(text, str):
        raise CodecError("text must be a string")
    if not isinstance(dictionary_version, str) or not dictionary_version:
        raise CodecError("dictionary_version must be a non-empty string")
    mapping = _validate_dictionary(dictionary)
    version_bytes = dictionary_version.encode("utf-8")
    if len(version_bytes) > _MAX_VERSION_BYTES:
        raise CodecError("dictionary version label is too long")

    trie = _build_trie(mapping)
    segments: list[tuple[int, int, int, bytes]] = []
    pos = 0
    while pos < len(text):
        match = _match_at(text, pos, trie)
        if match is not None:
            end, code = match
            width = len(code)
            _append_segment(segments, _KIND_CODE, width, 1, code.encode("ascii"))
            pos = end
            continue

        # Preserve the maximal contiguous span that has no registered match
        # beginning at any position within it.
        end = pos + 1
        while end < len(text) and _match_at(text, end, trie) is None:
            end += 1
        raw_payload = text[pos:end].encode("utf-8")
        _append_segment(segments, _KIND_RAW, 0, 0, raw_payload)
        pos = end

    if len(segments) > _MAX_SEGMENTS:
        raise CodecError("too many segments")
    original = text.encode("utf-8")
    header = _HEADER.pack(
        _MAGIC,
        _FORMAT_VERSION,
        len(version_bytes),
        len(segments),
        len(original),
        hashlib.sha256(original).digest(),
    )
    output = bytearray(header)
    output.extend(version_bytes)
    for kind, width, count, payload in segments:
        output.extend(_SEGMENT.pack(kind, width, count, len(payload)))
        output.extend(payload)
    return bytes(output)


def decode_stream(
    stream: bytes,
    dictionary: Mapping[str, str],
    *,
    expected_dictionary_version: str | None = None,
) -> str:
    """Decode and validate an ADGI stream using its exact dictionary version."""
    if not isinstance(stream, (bytes, bytearray, memoryview)):
        raise CodecError("stream must be bytes-like")
    data = memoryview(stream)
    mapping = _validate_dictionary(dictionary)
    reverse = {code: source for source, code in mapping.items()}

    if len(data) < _HEADER.size:
        raise CodecError("truncated ADGI header")
    magic, fmt, version_len, segment_count, original_len, checksum = _HEADER.unpack(
        data[:_HEADER.size]
    )
    if magic != _MAGIC or fmt != _FORMAT_VERSION:
        raise CodecError("unsupported ADGI stream signature or format version")
    cursor = _HEADER.size
    if len(data) < cursor + version_len:
        raise CodecError("truncated dictionary version label")
    try:
        version = bytes(data[cursor:cursor + version_len]).decode("utf-8")
    except UnicodeDecodeError as exc:
        raise CodecError("invalid dictionary version label") from exc
    cursor += version_len
    if expected_dictionary_version is not None and version != expected_dictionary_version:
        raise CodecError("dictionary version mismatch")

    pieces: list[bytes] = []
    for _ in range(segment_count):
        if len(data) < cursor + _SEGMENT.size:
            raise CodecError("truncated segment header")
        kind, width, unit_count, payload_len = _SEGMENT.unpack(
            data[cursor:cursor + _SEGMENT.size]
        )
        cursor += _SEGMENT.size
        if len(data) < cursor + payload_len:
            raise CodecError("truncated segment payload")
        payload = bytes(data[cursor:cursor + payload_len])
        cursor += payload_len

        if kind == _KIND_CODE:
            if width not in (1, 2):
                raise CodecError("encoded segment width must be one or two")
            if payload_len != width * unit_count:
                raise CodecError("encoded segment length does not match width and unit count")
            try:
                code_text = payload.decode("ascii")
            except UnicodeDecodeError as exc:
                raise CodecError("encoded segment is not ASCII") from exc
            decoded_parts: list[str] = []
            for offset in range(0, payload_len, width):
                code = code_text[offset:offset + width]
                if code not in reverse:
                    raise CodecError(f"unknown ADGI code: {code!r}")
                if len(reverse[code]) == 0:
                    raise CodecError("dictionary contains an empty source string")
                decoded_parts.append(reverse[code])
            pieces.append("".join(decoded_parts).encode("utf-8"))
        elif kind == _KIND_RAW:
            if width != 0 or unit_count != 0:
                raise CodecError("raw segment must use width=0 and unit_count=0")
            try:
                payload.decode("utf-8")
            except UnicodeDecodeError as exc:
                raise CodecError("raw fallback segment is not valid UTF-8") from exc
            pieces.append(payload)
        else:
            raise CodecError("unknown segment kind")

    if cursor != len(data):
        raise CodecError("trailing bytes after final segment")
    original = b"".join(pieces)
    if len(original) != original_len:
        raise CodecError("decoded original length mismatch")
    if hashlib.sha256(original).digest() != checksum:
        raise CodecError("decoded content checksum mismatch")
    try:
        return original.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise CodecError("decoded content is not valid UTF-8") from exc


def stream_stats(stream: bytes) -> dict[str, int]:
    """Return container byte counts without requiring a dictionary."""
    data = memoryview(stream)
    if len(data) < _HEADER.size:
        raise CodecError("truncated ADGI header")
    magic, fmt, version_len, segment_count, original_len, _ = _HEADER.unpack(
        data[:_HEADER.size]
    )
    if magic != _MAGIC or fmt != _FORMAT_VERSION:
        raise CodecError("unsupported ADGI stream signature or format version")
    cursor = _HEADER.size + version_len
    if cursor > len(data):
        raise CodecError("truncated dictionary version label")
    encoded_payload_bytes = 0
    raw_payload_bytes = 0
    for _ in range(segment_count):
        if cursor + _SEGMENT.size > len(data):
            raise CodecError("truncated segment header")
        kind, width, count, payload_len = _SEGMENT.unpack(data[cursor:cursor + _SEGMENT.size])
        cursor += _SEGMENT.size
        if cursor + payload_len > len(data):
            raise CodecError("truncated segment payload")
        if kind == _KIND_CODE:
            if width not in (1, 2) or payload_len != width * count:
                raise CodecError("invalid encoded segment dimensions")
            encoded_payload_bytes += payload_len
        elif kind == _KIND_RAW:
            if width != 0 or count != 0:
                raise CodecError("invalid raw segment dimensions")
            raw_payload_bytes += payload_len
        else:
            raise CodecError("unknown segment kind")
        cursor += payload_len
    if cursor != len(data):
        raise CodecError("trailing bytes after final segment")
    return {
        "stream_bytes": len(data),
        "original_bytes": original_len,
        "encoded_payload_bytes": encoded_payload_bytes,
        "raw_fallback_bytes": raw_payload_bytes,
        "segment_count": segment_count,
    }
