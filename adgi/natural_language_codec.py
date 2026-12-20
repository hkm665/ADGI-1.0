"""Fixed-width coding of raw natural-language information units.

This codec operates on Unicode text directly. It does not consume, inspect, or
rewrite tokenizer token IDs. Approved lexical entries are matched against the
original text; unmatched Unicode scalar values use a reversible fallback.
Every emitted code unit is a 32-bit unsigned integer on the wire.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import struct
import tempfile
from typing import Iterable, Mapping, Sequence

SCHEMA = "adgi-natural-language-fixed-code-v1"
CODE_WIDTH_BITS = 32
CODE_WIDTH_BYTES = CODE_WIDTH_BITS // 8
PAD_CODE = 0
BOS_CODE = 1
EOS_CODE = 2
RAW_UNICODE_BASE = 0x0011_0000
RAW_UNICODE_LIMIT = RAW_UNICODE_BASE + 0x11_0000
DICTIONARY_CODE_BASE = 0x0040_0000
UINT32_MAX = 0xFFFF_FFFF
_ALLOWED_KINDS = {"character", "word", "compound_word", "phrase", "idiom", "fixed_expression"}


def _canonical(value: object) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _validate_unicode_scalars(text: str) -> None:
    if not isinstance(text, str):
        raise TypeError("text must be str")
    if any(0xD800 <= ord(char) <= 0xDFFF for char in text):
        raise ValueError("text contains a lone UTF-16 surrogate; valid Unicode scalar text is required")


@dataclass(frozen=True)
class InformationUnit:
    """One explicitly approved natural-language surface form and its stable code."""

    surface: str
    code: int
    kind: str = "phrase"
    language: str = "und"
    concept_id: str | None = None
    admission_status: str = "approved"

    def __post_init__(self) -> None:
        _validate_unicode_scalars(self.surface)
        if not self.surface:
            raise ValueError("information-unit surface must be non-empty")
        if isinstance(self.code, bool) or not isinstance(self.code, int):
            raise TypeError("information-unit code must be an integer")
        if not DICTIONARY_CODE_BASE <= self.code <= UINT32_MAX:
            raise ValueError("dictionary code must be in the reserved 32-bit dictionary range")
        if self.kind not in _ALLOWED_KINDS:
            raise ValueError(f"unsupported information-unit kind: {self.kind}")
        if not isinstance(self.language, str) or not self.language.strip():
            raise ValueError("language must be a non-empty language tag")
        if self.concept_id is not None and (not isinstance(self.concept_id, str) or not self.concept_id.strip()):
            raise ValueError("concept_id must be a non-empty string when supplied")
        if self.admission_status != "approved":
            raise ValueError("only explicitly approved information units may enter a production codebook")

    def to_dict(self) -> dict:
        return {
            "surface": self.surface,
            "code": self.code,
            "kind": self.kind,
            "language": self.language,
            "concept_id": self.concept_id,
            "admission_status": self.admission_status,
        }


class FixedWidthNaturalLanguageCodec:
    """Encode original Unicode text into fixed-width ADGI information-unit codes.

    The dynamic program minimizes the number of emitted code units. Ties prefer
    the longer surface match, then the lower stable code. Unknown text falls
    back to one code per Unicode scalar value, preserving exact source text.
    Dictionary codes are stable across versions; codebook extension must append
    new codes rather than renumber existing entries.
    """

    schema = SCHEMA
    code_width_bits = CODE_WIDTH_BITS

    def __init__(self, entries: Sequence[InformationUnit | Mapping[str, object]] = (), *, version: str = "1"):
        if not isinstance(version, str) or not version.strip():
            raise ValueError("codebook version must be a non-empty string")
        normalized: list[InformationUnit] = []
        seen_surfaces: set[str] = set()
        seen_codes: set[int] = set()
        for entry in entries:
            if isinstance(entry, Mapping):
                entry = InformationUnit(**entry)
            if not isinstance(entry, InformationUnit):
                raise TypeError("entries must contain InformationUnit values or mappings")
            if entry.surface in seen_surfaces:
                raise ValueError(f"duplicate information-unit surface: {entry.surface!r}")
            if entry.code in seen_codes:
                raise ValueError(f"duplicate information-unit code: {entry.code}")
            seen_surfaces.add(entry.surface)
            seen_codes.add(entry.code)
            normalized.append(entry)
        normalized.sort(key=lambda item: (item.code, item.surface.encode("utf-8")))
        self.version = version
        self.entries = tuple(normalized)
        self._code_to_surface = {entry.code: entry.surface for entry in self.entries}
        self._trie: dict = {}
        for entry in self.entries:
            node = self._trie
            for char in entry.surface:
                node = node.setdefault(char, {})
            node[None] = entry.code
        self.codebook_sha256 = hashlib.sha256(_canonical([entry.to_dict() for entry in self.entries])).hexdigest()

    def encode_with_offsets(self, text: str, *, add_bos: bool = True, add_eos: bool = False) -> list[tuple[int, int, int]]:
        """Return (fixed-width code, start-character, end-character) spans."""
        _validate_unicode_scalars(text)
        length = len(text)
        best = [0] * (length + 1)
        choices: list[tuple[int, int] | None] = [None] * (length + 1)
        for start in range(length - 1, -1, -1):
            best[start] = 1 + best[start + 1]
            choices[start] = (start + 1, RAW_UNICODE_BASE + ord(text[start]))
            node = self._trie
            end = start
            while end < length and text[end] in node:
                node = node[text[end]]
                end += 1
                code = node.get(None)
                if code is None:
                    continue
                candidate = 1 + best[end]
                current_end, current_code = choices[start]
                if candidate < best[start] or (
                    candidate == best[start]
                    and (end - start > current_end - start or (end - start == current_end - start and code < current_code))
                ):
                    best[start] = candidate
                    choices[start] = (end, code)
        result: list[tuple[int, int, int]] = []
        if add_bos:
            result.append((BOS_CODE, 0, 0))
        index = 0
        while index < length:
            choice = choices[index]
            if choice is None:
                raise RuntimeError("codec segmentation failed to cover input")
            end, code = choice
            result.append((code, index, end))
            index = end
        if add_eos:
            result.append((EOS_CODE, length, length))
        return result

    def iter_encode_with_offsets(self, text: str, *, add_bos: bool = True, add_eos: bool = False):
        """Yield exact globally-optimal codes with O(max-entry-length) RAM.

        Dynamic-programming choices are spooled to a temporary file, allowing
        the reverse DP pass to retain only a bounded suffix-cost ring. The
        source string itself remains resident; this avoids O(document-length)
        Python DP arrays and a full encoded-code list.
        """
        _validate_unicode_scalars(text)
        import tempfile
        length = len(text)
        max_surface = max((len(entry.surface) for entry in self.entries), default=1)
        ring_size = max_surface + 1
        best = [0] * ring_size
        with tempfile.TemporaryFile(mode="w+b") as choices:
            choices.truncate(length * 12)
            for start in range(length - 1, -1, -1):
                end_choice = start + 1
                code_choice = RAW_UNICODE_BASE + ord(text[start])
                best_count = 1 + best[end_choice % ring_size]
                node = self._trie
                end = start
                limit = min(length, start + max_surface)
                while end < limit and text[end] in node:
                    node = node[text[end]]
                    end += 1
                    code = node.get(None)
                    if code is None:
                        continue
                    candidate = 1 + best[end % ring_size]
                    if candidate < best_count or (candidate == best_count and (end - start > end_choice - start or (end == end_choice and code < code_choice))):
                        best_count, end_choice, code_choice = candidate, end, code
                best[start % ring_size] = best_count
                choices.seek(start * 12)
                choices.write(struct.pack(">QI", end_choice, code_choice))
            if add_bos:
                yield BOS_CODE, 0, 0
            index = 0
            while index < length:
                choices.seek(index * 12)
                end, code = struct.unpack(">QI", choices.read(12))
                if end <= index or end > length:
                    raise RuntimeError("spooled codec segmentation contains an invalid span")
                yield code, index, end
                index = end
            if add_eos:
                yield EOS_CODE, length, length
    def iter_encode_utf32_file(self, source, scalar_count: int, *, add_bos: bool = True, add_eos: bool = False):
        """Encode a seekable UTF-32LE scalar spool with bounded auxiliary RAM."""
        import mmap
        if isinstance(scalar_count, bool) or not isinstance(scalar_count, int) or scalar_count < 0:
            raise ValueError("scalar_count must be a non-negative integer")
        source.flush()
        source.seek(0)
        if source.seek(0, 2) != scalar_count * 4:
            raise ValueError("UTF-32LE spool size does not match scalar_count")
        source.seek(0)
        length = scalar_count
        max_surface = max((len(entry.surface) for entry in self.entries), default=1)
        ring_size = max_surface + 1
        best = [0] * ring_size
        with tempfile.TemporaryFile(mode="w+b") as choices:
            choices.truncate(length * 12)
            mapping = mmap.mmap(source.fileno(), length * 4, access=mmap.ACCESS_READ) if length else None
            try:
                def char_at(index):
                    value = struct.unpack_from("<I", mapping, index * 4)[0]
                    if value > 0x10FFFF or 0xD800 <= value <= 0xDFFF:
                        raise ValueError("UTF-32LE spool contains a non-scalar value")
                    return chr(value)
                for start in range(length - 1, -1, -1):
                    end_choice = start + 1
                    code_choice = RAW_UNICODE_BASE + ord(char_at(start))
                    best_count = 1 + best[end_choice % ring_size]
                    node = self._trie
                    end = start
                    limit = min(length, start + max_surface)
                    while end < limit:
                        current_char = char_at(end)
                        if current_char not in node:
                            break
                        node = node[current_char]
                        end += 1
                        code = node.get(None)
                        if code is None:
                            continue
                        candidate = 1 + best[end % ring_size]
                        if candidate < best_count or (
                            candidate == best_count
                            and (end - start > end_choice - start or (end == end_choice and code < code_choice))
                        ):
                            best_count, end_choice, code_choice = candidate, end, code
                    best[start % ring_size] = best_count
                    choices.seek(start * 12)
                    choices.write(struct.pack(">QI", end_choice, code_choice))
                if add_bos:
                    yield BOS_CODE, 0, 0
                index = 0
                while index < length:
                    choices.seek(index * 12)
                    end, code = struct.unpack(">QI", choices.read(12))
                    if end <= index or end > length:
                        raise RuntimeError("spooled codec segmentation contains an invalid span")
                    yield code, index, end
                    index = end
                if add_eos:
                    yield EOS_CODE, length, length
            finally:
                if mapping is not None:
                    mapping.close()

    def encode(self, text: str, *, add_bos: bool = True, add_eos: bool = False) -> list[int]:
        return [code for code, _, _ in self.encode_with_offsets(text, add_bos=add_bos, add_eos=add_eos)]

    def decode(self, codes: Iterable[int], *, skip_special: bool = True) -> str:
        parts: list[str] = []
        for code in codes:
            if isinstance(code, bool) or not isinstance(code, int):
                raise TypeError("fixed-width codes must be integers")
            if not 0 <= code <= UINT32_MAX:
                raise ValueError("fixed-width code is outside unsigned 32-bit range")
            if code in (PAD_CODE, BOS_CODE, EOS_CODE):
                if skip_special:
                    continue
                raise ValueError("special sequence markers do not decode to natural-language text")
            if RAW_UNICODE_BASE <= code < RAW_UNICODE_LIMIT:
                scalar = code - RAW_UNICODE_BASE
                if 0xD800 <= scalar <= 0xDFFF:
                    raise ValueError(f"invalid Unicode scalar code: {code}")
                parts.append(chr(scalar))
            elif code in self._code_to_surface:
                parts.append(self._code_to_surface[code])
            else:
                raise ValueError(f"unknown code {code} for codebook version {self.version}")
        return "".join(parts)

    @staticmethod
    def pack(codes: Iterable[int]) -> bytes:
        values = list(codes)
        for code in values:
            if isinstance(code, bool) or not isinstance(code, int) or not 0 <= code <= UINT32_MAX:
                raise ValueError("every code must be an unsigned 32-bit integer")
        return b"".join(struct.pack(">I", code) for code in values)

    @staticmethod
    def unpack(payload: bytes) -> list[int]:
        if not isinstance(payload, (bytes, bytearray, memoryview)):
            raise TypeError("packed code payload must be bytes-like")
        raw = bytes(payload)
        if len(raw) % CODE_WIDTH_BYTES:
            raise ValueError("packed payload length must be divisible by the fixed code width")
        return [item[0] for item in struct.iter_unpack(">I", raw)]

    def measure(self, text: str) -> dict:
        codes = self.encode(text, add_bos=False, add_eos=False)
        source_bytes = len(text.encode("utf-8"))
        encoded_bytes = len(codes) * CODE_WIDTH_BYTES
        return {
            "source_utf8_bytes": source_bytes,
            "unicode_scalar_count": len(text),
            "code_unit_count": len(codes),
            "fixed_width_bits": CODE_WIDTH_BITS,
            "fixed_width_bytes": CODE_WIDTH_BYTES,
            "encoded_bytes": encoded_bytes,
            "encoded_to_source_byte_ratio": (encoded_bytes / source_bytes) if source_bytes else 1.0,
            "sequence_length_ratio_vs_unicode_scalars": (len(codes) / len(text)) if text else 1.0,
            "round_trip_exact": self.decode(codes) == text,
        }

    def to_metadata(self) -> dict:
        entries = [entry.to_dict() for entry in self.entries]
        return {
            "schema": SCHEMA,
            "code_width_bits": CODE_WIDTH_BITS,
            "version": self.version,
            "entries": entries,
            "codebook_sha256": self.codebook_sha256,
        }

    @classmethod
    def from_metadata(cls, metadata: Mapping[str, object]) -> "FixedWidthNaturalLanguageCodec":
        if not isinstance(metadata, Mapping) or metadata.get("schema") != SCHEMA:
            raise ValueError("unsupported ADGI natural-language codebook metadata")
        if metadata.get("code_width_bits") != CODE_WIDTH_BITS:
            raise ValueError("natural-language code width mismatch")
        entries = metadata.get("entries")
        if not isinstance(entries, list):
            raise ValueError("natural-language codebook entries must be a list")
        codec = cls(entries, version=metadata.get("version", "1"))
        if metadata.get("codebook_sha256") != codec.codebook_sha256:
            raise ValueError("natural-language codebook digest mismatch")
        return codec
