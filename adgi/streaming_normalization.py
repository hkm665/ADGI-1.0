"""Disk-spooled NFC + whitespace normalization for UTF-32LE document spools.

Normalization is performed on safe boundaries, not arbitrary fixed-size
chunks. A boundary is accepted only when NFC of the pending segment plus the
candidate scalar equals the concatenation of their independent NFC forms.
This detects Hangul and other canonical compositions across I/O boundaries.
"""
from __future__ import annotations

import hashlib
import struct
import tempfile
import unicodedata


def _is_safe_boundary(segment: list[str], char: str) -> bool:
    if not segment:
        return False
    # ASCII scalars have canonical combining class zero, no canonical
    # decomposition, and cannot be the second scalar of a canonical
    # composition. They are therefore always safe NFC boundaries. This
    # avoids three Unicode normalization calls per ASCII scalar.
    if char.isascii():
        return True
    if unicodedata.combining(char) != 0:
        return False
    pending = "".join(segment)
    normalized_char = unicodedata.normalize("NFC", char)
    # Some ccc=0 scalars canonically decompose to a leading non-starter
    # (for example Tibetan composites). Such a scalar is not a safe boundary.
    if not normalized_char or unicodedata.combining(normalized_char[0]) != 0:
        return False
    # A ccc=0 scalar can still compose with the preceding starter (Hangul
    # is the important algorithmic example). Test the actual NFC boundary.
    return (
        unicodedata.normalize("NFC", pending + char)
        == unicodedata.normalize("NFC", pending) + normalized_char
    )


def iter_utf32_scalars(spool, *, read_bytes: int = 65536):
    if read_bytes < 4:
        raise ValueError("read_bytes must be at least four")
    read_bytes -= read_bytes % 4
    spool.seek(0)
    while True:
        raw = spool.read(read_bytes)
        if not raw:
            return
        if len(raw) % 4:
            raise ValueError("UTF-32LE spool has a truncated scalar")
        for (value,) in struct.iter_unpack("<I", raw):
            if value > 0x10FFFF or 0xD800 <= value <= 0xDFFF:
                raise ValueError("UTF-32LE spool contains an invalid Unicode scalar")
            yield chr(value)


def normalized_identity_spool(
    text_spool, *, read_bytes: int = 65536, max_segment_scalars: int = 65536
):
    """Return (normalized_utf8_spool, sha256_hex, byte_length).

    The returned spool is caller-owned. The pending normalization segment is
    capped by max_segment_scalars; exceeding the cap fails closed rather than
    allowing an adversarial combining sequence to consume unbounded RAM.
    The original source text spool is left positioned at EOF.
    """
    if max_segment_scalars < 1:
        raise ValueError("max_segment_scalars must be positive")
    output = tempfile.TemporaryFile(mode="w+b")
    digest = hashlib.sha256()
    byte_length = 0
    segment: list[str] = []
    pending_space = False
    emitted = False

    def emit(value: str):
        nonlocal pending_space, emitted, byte_length
        normalized = unicodedata.normalize("NFC", value)
        for char in normalized:
            if char.isspace():
                if emitted:
                    pending_space = True
                continue
            if pending_space:
                encoded_space = b" "
                output.write(encoded_space)
                digest.update(encoded_space)
                byte_length += 1
                pending_space = False
            encoded = char.encode("utf-8")
            output.write(encoded)
            digest.update(encoded)
            byte_length += len(encoded)
            emitted = True

    try:
        for char in iter_utf32_scalars(text_spool, read_bytes=read_bytes):
            if _is_safe_boundary(segment, char):
                emit("".join(segment))
                segment.clear()
            segment.append(char)
            if len(segment) > max_segment_scalars:
                raise ValueError(
                    "Unicode normalization segment exceeds max_segment_scalars; "
                    "refusing an unbounded in-memory normalization segment"
                )
        if segment:
            emit("".join(segment))
        output.flush()
        output.seek(0)
        return output, digest.hexdigest(), byte_length
    except Exception:
        output.close()
        raise
