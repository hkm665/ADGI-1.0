"""Measure compact ADGI symbols against raw UTF-8 and 32-bit fixed-width codes."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import unicodedata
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
    *,
    frequency_rows: Sequence[Mapping[str, str]] | None = None,
) -> dict:
    """Build symbols from calibration text and measure a separate target corpus."""
    evaluation_rows = list(rows)
    calibration_rows = evaluation_rows if frequency_rows is None else list(frequency_rows)
    if frequency_rows is not None:
        evaluation_ids = {row["document_id"] for row in evaluation_rows}
        calibration_ids = {row["document_id"] for row in calibration_rows}
        if evaluation_ids & calibration_ids:
            raise ValueError("frequency-calibration and evaluation document IDs must be disjoint")
        evaluation_texts = {
            unicodedata.normalize("NFC", " ".join(row["text"].split()))
            for row in evaluation_rows
        }
        calibration_texts = {
            unicodedata.normalize("NFC", " ".join(row["text"].split()))
            for row in calibration_rows
        }
        if evaluation_texts & calibration_texts:
            raise ValueError("frequency-calibration and evaluation texts must be content-disjoint")
    frequencies = {}
    dictionary_codes = {entry.code for entry in codec.entries}
    for row in calibration_rows:
        for code in codec.encode(row["text"], add_bos=False, add_eos=False):
            if code in dictionary_codes:
                frequencies[code] = frequencies.get(code, 0) + 1
    evaluation_frequencies = {}
    for row in evaluation_rows:
        for code in codec.encode(row["text"], add_bos=False, add_eos=False):
            if code in dictionary_codes:
                evaluation_frequencies[code] = evaluation_frequencies.get(code, 0) + 1
    mapping = build_frequency_symbol_mapping(codec, frequencies)
    compact = ADGICompactSymbolCodec(codec, mapping)
    report = compact.measure_corpus([row["text"] for row in evaluation_rows])
    calibration_occurrences = sum(frequencies.values())
    calibration_mapped = sum(count for code, count in frequencies.items() if code in mapping)
    evaluation_occurrences = sum(evaluation_frequencies.values())
    evaluation_mapped = sum(
        count for code, count in evaluation_frequencies.items() if code in mapping
    )
    report.update({
        "codebook_version": codec.version,
        "lexical_codebook_sha256": codec.codebook_sha256,
        "frequency_source_document_count": len(calibration_rows),
        "frequency_fit_is_separate_from_evaluation": frequency_rows is not None,
        "symbol_mapping_count": len(mapping),
        "dictionary_entry_count": len(codec.entries),
        "unmapped_dictionary_entry_count": len(codec.entries) - len(mapping),
        "frequency_source_dictionary_occurrence_count": calibration_occurrences,
        "frequency_source_mapped_dictionary_occurrence_count": calibration_mapped,
        "frequency_source_mapped_occurrence_coverage": (
            calibration_mapped / calibration_occurrences if calibration_occurrences else 0.0
        ),
        "dictionary_occurrence_count": evaluation_occurrences,
        "mapped_dictionary_occurrence_count": evaluation_mapped,
        "mapped_dictionary_occurrence_coverage": (
            evaluation_mapped / evaluation_occurrences if evaluation_occurrences else 0.0
        ),
        "one_character_symbol_count": sum(len(symbol) == 1 for symbol in mapping.values()),
        "two_character_symbol_count": sum(len(symbol) == 2 for symbol in mapping.values()),
        "symbol_mapping": [
            {"code": code, "symbol": symbol, "frequency": frequencies.get(code, 0)}
            for code, symbol in mapping.items()
        ],
        "symbol_codebook_metadata": compact.to_metadata(),
        "interpretation": (
            "Storage ratios include per-document stream headers, block headers, "
            "lexical codebook metadata and symbol metadata. No compression benefit "
            "is assumed; inspect the measured corpus-level ratios."
        ),
    })
    return report


def _file_manifest(path: str | Path, *, record_count: int) -> dict:
    source = Path(path)
    digest = hashlib.sha256()
    byte_count = 0
    with source.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
            byte_count += len(chunk)
    return {
        "file_name": source.name,
        "sha256": digest.hexdigest(),
        "bytes": byte_count,
        "records": record_count,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", required=True, help="JSONL with document_id and original text")
    parser.add_argument("--codebook", required=True, help="JSON from codec.to_metadata()")
    parser.add_argument("--frequency-corpus", default=None, help="Required disjoint JSONL used only to estimate code frequencies for formal evaluation")
    parser.add_argument("--allow-in-sample", action="store_true", help="Explicitly allow exploratory frequency fitting on the evaluation corpus; result is not formal evidence")
    parser.add_argument("--output", required=True, help="Path for benchmark report JSON")
    args = parser.parse_args(argv)
    if args.frequency_corpus is None and not args.allow_in_sample:
        parser.error("--frequency-corpus is required for formal evaluation; use --allow-in-sample only for exploratory runs")
    codec_data = json.loads(Path(args.codebook).read_text(encoding="utf-8"))
    codec = FixedWidthNaturalLanguageCodec.from_metadata(codec_data)
    rows = load_measurement_corpus(args.corpus)
    frequency_rows = (
        load_measurement_corpus(args.frequency_corpus)
        if args.frequency_corpus else None
    )
    report = benchmark(rows, codec, frequency_rows=frequency_rows)
    report["benchmark_mode"] = "held_out_calibration" if frequency_rows is not None else "in_sample_exploratory"
    report["formal_comparison_eligible"] = frequency_rows is not None
    report["source_manifest"] = {
        "evaluation_corpus": _file_manifest(args.corpus, record_count=len(rows)),
        "frequency_corpus": (
            _file_manifest(args.frequency_corpus, record_count=len(frequency_rows))
            if frequency_rows is not None else None
        ),
        "lexical_codebook": _file_manifest(args.codebook, record_count=len(codec.entries)),
    }
    target = Path(args.output)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
