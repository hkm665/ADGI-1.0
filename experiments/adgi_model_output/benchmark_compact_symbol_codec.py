"""Measure compact ADGI symbols against raw UTF-8 and 32-bit fixed-width codes."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Mapping, Sequence

from adgi.compact_symbol_codec import (
    ADGICompactSymbolCodec,
    build_frequency_symbol_mapping,
)
from adgi.natural_language_codec import FixedWidthNaturalLanguageCodec


def load_measurement_corpus(path: str | Path) -> list[dict[str, str]]:
    rows = []
    seen = set()
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSON on line {line_number}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"line {line_number} must be a JSON object")
            document_id, text = row.get("document_id"), row.get("text")
            if not isinstance(document_id, str) or not document_id.strip():
                raise ValueError(f"line {line_number} document_id must be non-empty text")
            if not isinstance(text, str):
                raise ValueError(f"line {line_number} text must be a string")
            if document_id in seen:
                raise ValueError(f"duplicate document_id: {document_id}")
            seen.add(document_id)
            rows.append({"document_id": document_id, "text": text})
    if not rows:
        raise ValueError("measurement corpus must contain at least one document")
    return rows


def benchmark(
    rows: Sequence[Mapping[str, str]],
    codec: FixedWidthNaturalLanguageCodec,
) -> dict:
    """Build frequency-ranked symbols and account for complete corpus storage."""
    frequencies = {}
    dictionary_codes = {entry.code for entry in codec.entries}
    for row in rows:
        for code in codec.encode(row["text"], add_bos=False, add_eos=False):
            if code in dictionary_codes:
                frequencies[code] = frequencies.get(code, 0) + 1
    mapping = build_frequency_symbol_mapping(codec, frequencies)
    compact = ADGICompactSymbolCodec(codec, mapping)
    report = compact.measure_corpus([row["text"] for row in rows])
    total_dictionary_occurrences = sum(frequencies.values())
    mapped_dictionary_occurrences = sum(
        count for code, count in frequencies.items() if code in mapping
    )
    report.update({
        "codebook_version": codec.version,
        "lexical_codebook_sha256": codec.codebook_sha256,
        "symbol_mapping_count": len(mapping),
        "dictionary_entry_count": len(codec.entries),
        "unmapped_dictionary_entry_count": len(codec.entries) - len(mapping),
        "dictionary_occurrence_count": total_dictionary_occurrences,
        "mapped_dictionary_occurrence_count": mapped_dictionary_occurrences,
        "mapped_dictionary_occurrence_coverage": (
            mapped_dictionary_occurrences / total_dictionary_occurrences
            if total_dictionary_occurrences else 0.0
        ),
        "one_character_symbol_count": sum(len(symbol) == 1 for symbol in mapping.values()),
        "two_character_symbol_count": sum(len(symbol) == 2 for symbol in mapping.values()),
        "symbol_mapping": [
            {"code": code, "symbol": symbol, "frequency": frequencies.get(code, 0)}
            for code, symbol in mapping.items()
        ],
        "interpretation": (
            "Storage ratios include per-document stream headers, block headers, "
            "lexical codebook metadata and symbol metadata. No compression benefit "
            "is assumed; inspect the measured corpus-level ratios."
        ),
    })
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", required=True, help="JSONL with document_id and original text")
    parser.add_argument("--codebook", required=True, help="JSON from codec.to_metadata()")
    parser.add_argument("--output", required=True, help="Path for benchmark report JSON")
    args = parser.parse_args(argv)
    codec_data = json.loads(Path(args.codebook).read_text(encoding="utf-8"))
    codec = FixedWidthNaturalLanguageCodec.from_metadata(codec_data)
    rows = load_measurement_corpus(args.corpus)
    report = benchmark(rows, codec)
    target = Path(args.output)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
