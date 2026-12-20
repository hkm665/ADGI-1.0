"""Compact one-/two-character wire symbols for ADGI information units.

The stable integer code is an internal identity used by the native model.
This module assigns explicit printable-ASCII symbol strings to selected
information units for compact text storage. It performs no numeric-base
conversion. Mixed symbol widths are parsed by fixed-width run headers, never
by prefix matching. Unassigned information units use reversible UTF-8 runs.
"""
from __future__ import annotations

import hashlib
import json
from typing import Mapping

from .natural_language_codec import (
    BOS_CODE, EOS_CODE, PAD_CODE, FixedWidthNaturalLanguageCodec
)


SCHEMA = "adgi-compact-symbol-codec-v1"
MAGIC = b"ADGS"
FORMAT_VERSION = 1
HEADER_SIZE = len(MAGIC) + 1 + 32
MAX_BLOCK_COUNT = 63
MODE_ONE_CHAR = 0
MODE_TWO_CHAR = 1
MODE_RAW_UTF8 = 2


def _canonical(value: object) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")


PRINTABLE_SYMBOL_ALPHABET = "".join(chr(value) for value in range(0x21, 0x7F))
ONE_CHAR_SYMBOL_CAPACITY = len(PRINTABLE_SYMBOL_ALPHABET)
TWO_CHAR_SYMBOL_CAPACITY = ONE_CHAR_SYMBOL_CAPACITY ** 2


def build_frequency_symbol_mapping(
    codec: FixedWidthNaturalLanguageCodec,
    frequencies: Mapping[int, int],
    *,
    existing_mapping: Mapping[int, str] | None = None,
    include_unseen: bool = False,
) -> dict[int, str]:
    """Assign literal symbols by corpus frequency, preserving all prior assignments.

    The first 94 available printable-ASCII symbols are one character long;
    remaining assignments are explicit two-character strings. This enumerates
    literal strings and performs no numeric-base conversion. When extending a
    codebook, existing assignments are immutable; new entries consume any
    remaining one-character strings before two-character strings. By default,
    only codes present in the frequency mapping are assigned; set
    include_unseen=True to also assign unobserved codebook entries.
    """
    if not isinstance(codec, FixedWidthNaturalLanguageCodec):
        raise TypeError("codec must be FixedWidthNaturalLanguageCodec")
    if not isinstance(frequencies, Mapping):
        raise TypeError("frequencies must map ADGI code values to non-negative counts")
    known_codes = {entry.code for entry in codec.entries}
    normalized_frequencies = {}
    for code, count in frequencies.items():
        if isinstance(code, bool) or not isinstance(code, int) or code not in known_codes:
            raise ValueError(f"frequency supplied for unknown ADGI dictionary code: {code!r}")
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            raise ValueError("symbol frequencies must be non-negative integers")
        normalized_frequencies[code] = count
    mapping = dict(existing_mapping or {})
    if mapping:
        ADGICompactSymbolCodec(codec, mapping)
    existing_codes = set(mapping)
    used_symbols = set(mapping.values())
    one_char = [symbol for symbol in PRINTABLE_SYMBOL_ALPHABET if symbol not in used_symbols]
    two_char = [
        left + right
        for left in PRINTABLE_SYMBOL_ALPHABET
        for right in PRINTABLE_SYMBOL_ALPHABET
        if left + right not in used_symbols
    ]
    new_codes = sorted(
        (
            code for code in known_codes
            if code not in existing_codes and (include_unseen or code in normalized_frequencies)
        ),
        key=lambda code: (-normalized_frequencies.get(code, 0), code),
    )
    for code in new_codes:
        if one_char:
            mapping[code] = one_char.pop(0)
        elif two_char:
            mapping[code] = two_char.pop(0)
        else:
            break
    return dict(sorted(mapping.items()))


class ADGICompactSymbolCodec:
    """Serialize original natural language with explicit 1-/2-char code strings.

    The caller supplies code->symbol assignments. Symbols are literal strings
    of one or two printable ASCII characters. A binary stream header binds the
    payload to the exact symbol table; each following block declares its mode
    and item/byte count. Therefore one-character symbols may prefix two-character
    symbols without ambiguity: decoding is positional, not prefix-based.
    """

    def __init__(
        self,
        codec: FixedWidthNaturalLanguageCodec,
        code_to_symbol: Mapping[int, str],
    ):
        if not isinstance(codec, FixedWidthNaturalLanguageCodec):
            raise TypeError("codec must be FixedWidthNaturalLanguageCodec")
        if not isinstance(code_to_symbol, Mapping):
            raise TypeError("code_to_symbol must be a mapping of ADGI code to literal symbol")
        normalized = {}
        used_symbols = set()
        for code, symbol in code_to_symbol.items():
            if isinstance(code, bool) or not isinstance(code, int):
                raise TypeError("symbol mapping keys must be integer ADGI code values")
            if code in (PAD_CODE, BOS_CODE, EOS_CODE):
                raise ValueError("sequence-control codes cannot receive compact text symbols")
            try:
                surface = codec.decode([code])
            except (TypeError, ValueError) as exc:
                if "invalid Unicode scalar" in str(exc):
                    raise ValueError(
                        "compact symbols may only be assigned to valid natural-language information units"
                    ) from exc
                raise ValueError(f"symbol mapping references unknown ADGI code: {code}") from exc
            if not surface or any(0xD800 <= ord(char) <= 0xDFFF for char in surface):
                raise ValueError("compact symbols may only be assigned to valid natural-language information units")
            if not isinstance(symbol, str) or len(symbol) not in (1, 2):
                raise ValueError("each compact symbol must contain exactly one or two characters")
            if any(not (0x21 <= ord(char) <= 0x7E) for char in symbol):
                raise ValueError("compact symbols must use printable single-byte ASCII characters")
            if symbol in used_symbols:
                raise ValueError(f"duplicate compact symbol assignment: {symbol!r}")
            used_symbols.add(symbol)
            normalized[code] = symbol
        self.codec = codec
        self.code_to_symbol = dict(sorted(normalized.items()))
        self.symbol_to_code = {symbol: code for code, symbol in self.code_to_symbol.items()}
        canonical = {
            "schema": SCHEMA,
            "codec_version": codec.version,
            "codec_sha256": codec.codebook_sha256,
            "symbols": [
                {"code": code, "symbol": symbol}
                for code, symbol in self.code_to_symbol.items()
            ],
        }
        self.codebook_sha256 = hashlib.sha256(_canonical(canonical)).hexdigest()

    def to_metadata(self) -> dict:
        return {
            "schema": SCHEMA,
            "codec_version": self.codec.version,
            "codec_sha256": self.codec.codebook_sha256,
            "symbols": [
                {"code": code, "symbol": symbol}
                for code, symbol in self.code_to_symbol.items()
            ],
            "codebook_sha256": self.codebook_sha256,
        }

    @classmethod
    def from_metadata(
        cls, codec: FixedWidthNaturalLanguageCodec, metadata: Mapping[str, object]
    ) -> "ADGICompactSymbolCodec":
        if not isinstance(metadata, Mapping) or metadata.get("schema") != SCHEMA:
            raise ValueError("unsupported ADGI compact-symbol metadata")
        if metadata.get("codec_version") != codec.version:
            raise ValueError("compact-symbol metadata is bound to a different natural-language codebook version")
        if metadata.get("codec_sha256") != codec.codebook_sha256:
            raise ValueError("compact-symbol metadata is bound to a different natural-language codebook")
        rows = metadata.get("symbols")
        if not isinstance(rows, list):
            raise ValueError("compact-symbol entries must be a list")
        mapping = {}
        for row in rows:
            if not isinstance(row, Mapping) or set(row) != {"code", "symbol"}:
                raise ValueError("each compact-symbol entry must contain code and symbol")
            if row["code"] in mapping:
                raise ValueError(f"duplicate compact-symbol code: {row['code']}")
            mapping[row["code"]] = row["symbol"]
        result = cls(codec, mapping)
        if metadata.get("codebook_sha256") != result.codebook_sha256:
            raise ValueError("compact-symbol codebook digest mismatch")
        return result

    def encode(self, text: str) -> bytes:
        """Encode original Unicode text to framed one-/two-character symbols."""
        codes = self.codec.encode(text, add_bos=False, add_eos=False)
        blocks = []
        symbol_width = None
        symbol_payload = bytearray()
        symbol_count = 0
        raw_payload = bytearray()

        def flush_symbols():
            nonlocal symbol_width, symbol_payload, symbol_count
            if symbol_count:
                mode = MODE_ONE_CHAR if symbol_width == 1 else MODE_TWO_CHAR
                blocks.append(bytes([(mode << 6) | symbol_count]) + bytes(symbol_payload))
            symbol_width, symbol_payload, symbol_count = None, bytearray(), 0

        def flush_raw():
            nonlocal raw_payload
            if raw_payload:
                blocks.append(bytes([(MODE_RAW_UTF8 << 6) | len(raw_payload)]) + bytes(raw_payload))
                raw_payload = bytearray()

        def append_raw_surface(surface: str):
            nonlocal raw_payload
            for char in surface:
                encoded_char = char.encode("utf-8")
                if len(raw_payload) + len(encoded_char) > MAX_BLOCK_COUNT:
                    flush_raw()
                raw_payload.extend(encoded_char)

        for code in codes:
            symbol = self.code_to_symbol.get(code)
            if symbol is None:
                flush_symbols()
                append_raw_surface(self.codec.decode([code]))
                continue
            flush_raw()
            width = len(symbol)
            if symbol_width != width or symbol_count >= MAX_BLOCK_COUNT:
                flush_symbols()
                symbol_width = width
            symbol_payload.extend(symbol.encode("ascii"))
            symbol_count += 1
        flush_symbols()
        flush_raw()
        return MAGIC + bytes([FORMAT_VERSION]) + bytes.fromhex(self.codebook_sha256) + b"".join(blocks)

    def decode(self, payload: bytes | bytearray | memoryview) -> str:
        """Decode a framed compact-symbol stream to exact original text."""
        if not isinstance(payload, (bytes, bytearray, memoryview)):
            raise TypeError("compact payload must be bytes-like")
        raw = bytes(payload)
        if len(raw) < HEADER_SIZE:
            raise ValueError("compact payload is shorter than its stream header")
        if raw[:4] != MAGIC:
            raise ValueError("invalid ADGI compact-symbol stream magic")
        if raw[4] != FORMAT_VERSION:
            raise ValueError(f"unsupported ADGI compact-symbol format version: {raw[4]}")
        if raw[5:HEADER_SIZE] != bytes.fromhex(self.codebook_sha256):
            raise ValueError("compact-symbol stream codebook digest mismatch")

        output = []
        offset = HEADER_SIZE
        while offset < len(raw):
            control = raw[offset]
            offset += 1
            mode, count = control >> 6, control & 0x3F
            if count == 0:
                raise ValueError("compact-symbol block count cannot be zero")
            if mode == MODE_ONE_CHAR:
                width = 1
                size = count * width
                if offset + size > len(raw):
                    raise ValueError("truncated one-character symbol block")
                block = raw[offset:offset + size].decode("ascii")
                offset += size
                for index in range(count):
                    symbol = block[index:index + 1]
                    code = self.symbol_to_code.get(symbol)
                    if code is None:
                        raise ValueError(f"unknown one-character ADGI symbol: {symbol!r}")
                    output.append(self.codec.decode([code]))
            elif mode == MODE_TWO_CHAR:
                width = 2
                size = count * width
                if offset + size > len(raw):
                    raise ValueError("truncated two-character symbol block")
                block = raw[offset:offset + size].decode("ascii")
                offset += size
                for index in range(count):
                    symbol = block[index * width:(index + 1) * width]
                    code = self.symbol_to_code.get(symbol)
                    if code is None:
                        raise ValueError(f"unknown two-character ADGI symbol: {symbol!r}")
                    output.append(self.codec.decode([code]))
            elif mode == MODE_RAW_UTF8:
                size = count
                if offset + size > len(raw):
                    raise ValueError("truncated raw UTF-8 block")
                try:
                    output.append(raw[offset:offset + size].decode("utf-8", errors="strict"))
                except UnicodeDecodeError as exc:
                    raise ValueError("raw fallback block contains invalid UTF-8") from exc
                offset += size
            else:
                raise ValueError("reserved compact-symbol block mode")
        return "".join(output)

    def measure(self, text: str) -> dict:
        """Measure complete framed storage, including stream and block headers."""
        payload = self.encode(text)
        source_bytes = len(text.encode("utf-8"))
        codes = self.codec.encode(text, add_bos=False, add_eos=False)
        one_char_units = sum(
            1 for code in codes if code in self.code_to_symbol and len(self.code_to_symbol[code]) == 1
        )
        two_char_units = sum(
            1 for code in codes if code in self.code_to_symbol and len(self.code_to_symbol[code]) == 2
        )
        fallback_units = len(codes) - one_char_units - two_char_units
        fallback_utf8_bytes = sum(
            len(self.codec.decode([code]).encode("utf-8"))
            for code in codes if code not in self.code_to_symbol
        )
        block_count = 0
        offset = HEADER_SIZE
        while offset < len(payload):
            control = payload[offset]
            offset += 1
            mode, count = control >> 6, control & 0x3F
            size = count * (1 if mode == MODE_ONE_CHAR else 2) if mode in (
                MODE_ONE_CHAR, MODE_TWO_CHAR
            ) else count
            offset += size
            block_count += 1
        return {
            "source_utf8_bytes": source_bytes,
            "information_unit_count": len(codes),
            "one_char_symbol_units": one_char_units,
            "two_char_symbol_units": two_char_units,
            "utf8_fallback_units": fallback_units,
            "utf8_fallback_bytes": fallback_utf8_bytes,
            "compact_stream_bytes": len(payload),
            "header_bytes": HEADER_SIZE,
            "block_count": block_count,
            "payload_bytes": len(payload) - HEADER_SIZE,
            "compact_to_source_byte_ratio": (len(payload) / source_bytes) if source_bytes else 1.0,
            "storage_bytes_saved": source_bytes - len(payload),
            "round_trip_exact": self.decode(payload) == text,
            "codebook_sha256": self.codebook_sha256,
        }

    def measure_corpus(self, texts) -> dict:
        """Measure a corpus, charging both codebooks once and each stream header."""
        values = list(texts)
        if any(not isinstance(text, str) for text in values):
            raise TypeError("corpus texts must all be strings")
        source_bytes = sum(len(text.encode("utf-8")) for text in values)
        measurements = [self.measure(text) for text in values]
        stream_bytes = sum(item["compact_stream_bytes"] for item in measurements)
        symbol_metadata_bytes = len(_canonical(self.to_metadata()))
        lexical_metadata_bytes = len(_canonical(self.codec.to_metadata()))
        information_units = sum(item["information_unit_count"] for item in measurements)
        fixed_width_code_bytes = information_units * 4
        total_metadata_bytes = symbol_metadata_bytes + lexical_metadata_bytes
        total_storage = stream_bytes + total_metadata_bytes
        fixed_width_total = fixed_width_code_bytes + lexical_metadata_bytes
        return {
            "document_count": len(values),
            "source_utf8_bytes": source_bytes,
            "information_unit_count": information_units,
            "fixed_width_code_bytes": fixed_width_code_bytes,
            "lexical_codebook_metadata_bytes": lexical_metadata_bytes,
            "fixed_width_total_bytes_including_lexical_codebook": fixed_width_total,
            "fixed_width_to_source_byte_ratio": (
                fixed_width_total / source_bytes if source_bytes else 1.0
            ),
            "compact_stream_bytes": stream_bytes,
            "symbol_codebook_metadata_bytes": symbol_metadata_bytes,
            "total_codebook_metadata_bytes": total_metadata_bytes,
            "total_storage_bytes_including_codebooks": total_storage,
            "compact_to_source_byte_ratio_including_codebooks": (
                total_storage / source_bytes if source_bytes else 1.0
            ),
            "compact_to_fixed_width_storage_ratio": (
                total_storage / fixed_width_total if fixed_width_total else 1.0
            ),
            "storage_bytes_saved_vs_source": source_bytes - total_storage,
            "storage_bytes_saved_vs_fixed_width": fixed_width_total - total_storage,
            "one_char_symbol_units": sum(item["one_char_symbol_units"] for item in measurements),
            "two_char_symbol_units": sum(item["two_char_symbol_units"] for item in measurements),
            "utf8_fallback_units": sum(item["utf8_fallback_units"] for item in measurements),
            "utf8_fallback_bytes": sum(item["utf8_fallback_bytes"] for item in measurements),
            "all_round_trips_exact": all(item["round_trip_exact"] for item in measurements),
            "codebook_sha256": self.codebook_sha256,
        }
