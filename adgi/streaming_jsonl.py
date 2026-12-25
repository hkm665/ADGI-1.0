"""Chunk-fed JSONL reader for document_id/text records.

The text value is decoded directly into a temporary UTF-32LE spool. This avoids
constructing a Python string or a full JSON object for very long corpus records.
Only the small document identifier is materialized in memory.
"""
from __future__ import annotations

import re
import struct
import tempfile
from pathlib import Path


class _CharReader:
    def __init__(self, handle, chunk_size: int):
        if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size < 256:
            raise ValueError("chunk_size must be an integer >= 256")
        self.handle = handle
        self.chunk_size = chunk_size
        self.buffer = ""
        self.position = 0
        self.capture = None
        self._capture_chars = []

    def start_capture(self, sink):
        self.flush_capture()
        self.capture = sink

    def stop_capture(self):
        self.flush_capture()
        self.capture = None

    def flush_capture(self):
        if self.capture is not None and self._capture_chars:
            self.capture.write("".join(self._capture_chars).encode("utf-8"))
            self._capture_chars.clear()

    def get(self):
        if self.position >= len(self.buffer):
            self.buffer = self.handle.read(self.chunk_size)
            self.position = 0
            if not self.buffer:
                return None
        value = self.buffer[self.position]
        self.position += 1
        if self.capture is not None:
            self._capture_chars.append(value)
            if len(self._capture_chars) >= self.chunk_size:
                self.flush_capture()
        return value

    def peek(self):
        if self.position >= len(self.buffer):
            self.buffer = self.handle.read(self.chunk_size)
            self.position = 0
            if not self.buffer:
                return None
        return self.buffer[self.position]

    def whitespace(self):
        while self.peek() in (" ", "\t", "\r", "\n"):
            self.get()

    def horizontal_whitespace(self):
        while self.peek() in (" ", "\t", "\r"):
            self.get()


class _DiscardSink:
    def write(self, value):
        return len(value)


def _hex4(reader):
    digits = "".join(reader.get() or "" for _ in range(4))
    if len(digits) != 4:
        raise ValueError("truncated JSON unicode escape")
    try:
        return int(digits, 16)
    except ValueError as exc:
        raise ValueError("invalid JSON unicode escape") from exc


def _read_json_string(reader, sink=None, *, max_chars=None):
    if reader.get() != '"':
        raise ValueError("expected JSON string")
    chars = [] if sink is None else None
    pending = bytearray() if sink is not None else None
    count = 0
    while True:
        ch = reader.get()
        if ch is None:
            raise ValueError("unterminated JSON string")
        if ch == '"':
            if pending:
                sink.write(pending)
            return "".join(chars) if chars is not None else count
        if ch == "\\":
            esc = reader.get()
            simple = {'"': '"', "\\": "\\", "/": "/", "b": "\b", "f": "\f", "n": "\n", "r": "\r", "t": "\t"}
            if esc in simple:
                ch = simple[esc]
            elif esc == "u":
                value = _hex4(reader)
                if 0xD800 <= value <= 0xDBFF:
                    if reader.get() != "\\" or reader.get() != "u":
                        raise ValueError("unpaired high surrogate in JSON string")
                    low = _hex4(reader)
                    if not 0xDC00 <= low <= 0xDFFF:
                        raise ValueError("invalid low surrogate in JSON string")
                    value = 0x10000 + ((value - 0xD800) << 10) + (low - 0xDC00)
                elif 0xDC00 <= value <= 0xDFFF:
                    raise ValueError("unpaired low surrogate in JSON string")
                ch = chr(value)
            else:
                raise ValueError("invalid JSON string escape")
        elif ord(ch) < 0x20:
            raise ValueError("unescaped control character in JSON string")
        if sink is None:
            chars.append(ch)
            if max_chars is not None and len(chars) > max_chars:
                raise ValueError(f"JSON string exceeds the {max_chars}-character limit")
        else:
            pending.extend(struct.pack("<I", ord(ch)))
            count += 1
            if len(pending) >= 65536:
                sink.write(pending)
                pending.clear()


def _skip_value(reader):
    reader.horizontal_whitespace()
    ch = reader.peek()
    if ch == '"':
        _read_json_string(reader, _DiscardSink())
        return
    if ch == "{":
        reader.get()
        reader.horizontal_whitespace()
        if reader.peek() == "}":
            reader.get()
            return
        while True:
            reader.horizontal_whitespace()
            _read_json_string(reader)
            reader.horizontal_whitespace()
            if reader.get() != ":":
                raise ValueError("expected ':' in JSON object")
            _skip_value(reader)
            reader.horizontal_whitespace()
            delimiter = reader.get()
            if delimiter == "}":
                return
            if delimiter != ",":
                raise ValueError("expected ',' or '}' in JSON object")
    if ch == "[":
        reader.get()
        reader.horizontal_whitespace()
        if reader.peek() == "]":
            reader.get()
            return
        while True:
            _skip_value(reader)
            reader.horizontal_whitespace()
            delimiter = reader.get()
            if delimiter == "]":
                return
            if delimiter != ",":
                raise ValueError("expected ',' or ']' in JSON array")
    token = []
    while reader.peek() not in (None, ",", "}", "]", " ", "\t", "\r", "\n"):
        token.append(reader.get())
    value = "".join(token)
    if value not in ("true", "false", "null") and not re.fullmatch(
        r"-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?", value
    ):
        raise ValueError("invalid JSON primitive")


def iter_document_text_spools(path, *, chunk_size: int = 65536, include_raw: bool = False, include_metadata: bool = False):
    """Yield document text spools, optionally with a raw-record spool.

    Default output remains (document_id, text_spool, scalar_count). With
    include_raw=True output adds raw_spool; include_metadata=True adds a small
    provenance mapping; both options together return both extra values.
    The raw spool contains the exact UTF-8 bytes for the JSON object and its
    line terminator, excluding whitespace before the opening brace.

    The top-level row must contain string fields document_id and text.
    Optional provenance keys are source_document_id, document_family_id, and
    canonical_url. Their values must be strings (or null), at most 4096
    characters, when include_metadata=True. Other JSON fields are validated
    and skipped. Text field order is unrestricted. The caller owns each
    yielded spool and must close it.
    """
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        reader = _CharReader(handle, chunk_size)
        line_number = 0
        while True:
            reader.whitespace()
            if reader.peek() is None:
                return
            line_number += 1
            raw_spool = tempfile.TemporaryFile(mode="w+b") if include_raw else None
            if reader.get() != "{":
                if raw_spool is not None:
                    raw_spool.close()
                raise ValueError(f"line {line_number} must contain a JSON object")
            if raw_spool is not None:
                raw_spool.write(b"{")
                reader.start_capture(raw_spool)
            document_id = None
            text_spool = tempfile.TemporaryFile(mode="w+b")
            text_count = None
            metadata = {}
            metadata_fields = {"source_document_id", "document_family_id", "canonical_url"}
            max_metadata_chars = 4096
            seen = set()
            try:
                reader.horizontal_whitespace()
                if reader.peek() != "}":
                    while True:
                        reader.horizontal_whitespace()
                        key = _read_json_string(reader)
                        reader.horizontal_whitespace()
                        if reader.get() != ":":
                            raise ValueError("expected ':' after JSON object key")
                        if key in ("document_id", "text") or (include_metadata and key in metadata_fields):
                            if key in seen:
                                raise ValueError(f"duplicate {key!r} field")
                            seen.add(key)
                            reader.horizontal_whitespace()
                            if key in metadata_fields and reader.peek() == "n":
                                _skip_value(reader)
                            else:
                                if reader.peek() != '"':
                                    raise ValueError(f"{key} must be a JSON string")
                                if key == "document_id":
                                    document_id = _read_json_string(reader)
                                elif key == "text":
                                    text_count = _read_json_string(reader, text_spool)
                                else:
                                    value = _read_json_string(reader, max_chars=max_metadata_chars)
                                    if value.strip():
                                        metadata[key] = value.strip()
                        else:
                            _skip_value(reader)
                        reader.horizontal_whitespace()
                        delimiter = reader.get()
                        if delimiter == "}":
                            break
                        if delimiter != ",":
                            raise ValueError("expected ',' or '}' in JSON object")
                else:
                    reader.get()
                if not isinstance(document_id, str) or not document_id.strip():
                    raise ValueError("document_id must be non-empty text")
                if text_count is None or text_count == 0:
                    raise ValueError("text must be non-empty text")
                text_spool.seek(0)
                has_content = False
                while True:
                    raw = text_spool.read(65536)
                    if not raw:
                        break
                    for (value,) in struct.iter_unpack("<I", raw):
                        if not chr(value).isspace():
                            has_content = True
                            break
                    if has_content:
                        break
                if not has_content:
                    raise ValueError("text must contain non-whitespace content")
                reader.horizontal_whitespace()
                if reader.peek() == "\n":
                    reader.get()
                elif reader.peek() is not None:
                    raise ValueError("expected newline after JSONL object")
                reader.stop_capture()
                if raw_spool is not None:
                    raw_spool.flush()
                    raw_spool.seek(0)
                text_spool.flush()
                text_spool.seek(0)
                if include_raw and include_metadata:
                    yield document_id, text_spool, text_count, raw_spool, metadata
                elif include_raw:
                    yield document_id, text_spool, text_count, raw_spool
                elif include_metadata:
                    yield document_id, text_spool, text_count, metadata
                else:
                    yield document_id, text_spool, text_count
            except Exception as exc:
                reader.stop_capture()
                text_spool.close()
                if raw_spool is not None:
                    raw_spool.close()
                raise ValueError(f"invalid JSONL record at line {line_number}: {exc}") from exc
            finally:
                # The consumer closes the spool after processing; close it if
                # iteration resumes without an explicit close.
                if not text_spool.closed:
                    text_spool.close()
                if raw_spool is not None and not raw_spool.closed:
                    raw_spool.close()
