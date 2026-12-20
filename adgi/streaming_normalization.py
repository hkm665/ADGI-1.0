"""Disk-spooled NFC + whitespace normalization for UTF-32LE document spools.

Normalization is performed on canonical segments, not arbitrary fixed-size
chunks. A segment is closed at a new starter except for Hangul L/V/T
composition sequences. This preserves NFC composition across I/O boundaries.
"""
from __future__ import annotations

import hashlib
import struct
import tempfile
import unicodedata


_HANGUL_L = range(0x1100, 0x1113)
_HANGUL_V = range(0x1161, 0x1176)
_HANGUL_T = range(0x11A8, 0x11C3)
_HANGUL_S_BASE = 0xAC00
_HANGUL_S_END = 0xD7A3


def _hangul_continues(segment: list[str], char: str) -> bool:
    value = ord(char)
    if value in _HANGUL_V and segment and ord(segment[-1]) in _HANGUL_L:
        return True
    if value in _HANGUL_T and segment:
        last = ord(segment[-1])
        if _HANGUL_S_BASE <= last <= _HANGUL_S_END and (last - _HANGUL_S_BASE) % 28 == 0:
            return True
        if len(segment) >= 2 and ord(segment[-2]) in _HANGUL_L and ord(segment[-1]) in _HANGUL_V:
            return True
    return False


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


def normalized_identity_spool(text_spool, *, read_bytes: int = 65536):
    """Return (normalized_utf8_spool, sha256_hex, byte_length).

    The returned spool is caller-owned. Memory use is proportional to the
    current canonical combining segment, not the complete document. The
    original source text spool is left positioned at EOF.
    """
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
            if unicodedata.combining(char) == 0 and segment and not _hangul_continues(segment, char):
                emit("".join(segment))
                segment.clear()
            segment.append(char)
        if segment:
            emit("".join(segment))
        output.flush()
        output.seek(0)
        return output, digest.hexdigest(), byte_length
    except Exception:
        output.close()
        raise
