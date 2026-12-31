#!/usr/bin/env python3
"""Produce a provenance-bound Unicode/text coverage report for a JSONL corpus."""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import re
import statistics
import unicodedata
from pathlib import Path


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def script_bucket(char: str) -> str:
    cp = ord(char)
    name = unicodedata.name(char, "")
    if char.isspace():
        return "whitespace"
    category = unicodedata.category(char)
    if category.startswith("N"):
        return "numbers"
    if category.startswith("P"):
        return "punctuation"
    if category.startswith("S"):
        return "symbols"
    if category.startswith("M"):
        return "combining_marks"
    if category.startswith("C"):
        return "control_or_unassigned"
    if "HIRAGANA" in name:
        return "hiragana"
    if "KATAKANA" in name:
        return "katakana"
    if "HANGUL" in name:
        return "hangul"
    if "CYRILLIC" in name:
        return "cyrillic"
    if "ARABIC" in name:
        return "arabic"
    if "DEVANAGARI" in name:
        return "devanagari"
    if "THAI" in name:
        return "thai"
    if "GREEK" in name:
        return "greek"
    if "HEBREW" in name:
        return "hebrew"
    if (
        0x3400 <= cp <= 0x4DBF or 0x4E00 <= cp <= 0x9FFF
        or 0xF900 <= cp <= 0xFAFF or 0x20000 <= cp <= 0x323AF
    ):
        return "han"
    if "LATIN" in name:
        return "latin"
    if category.startswith("L"):
        return "other_letters"
    return "other"


def percentiles(values: list[int]) -> dict:
    if not values:
        return {}
    ordered = sorted(values)
    def at(p: float) -> int:
        return ordered[min(len(ordered) - 1, round((len(ordered) - 1) * p))]
    return {
        "min": ordered[0],
        "p50": at(0.50),
        "p90": at(0.90),
        "p95": at(0.95),
        "p99": at(0.99),
        "max": ordered[-1],
        "mean": round(statistics.fmean(ordered), 2),
    }


def run(documents_path: Path, manifest_path: Path, output_dir: Path) -> dict:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    actual_docs_sha = sha256_file(documents_path)
    expected_docs_sha = manifest.get("documents_sha256")
    if not expected_docs_sha or actual_docs_sha != expected_docs_sha:
        raise SystemExit(
            f"documents SHA-256 mismatch: expected={expected_docs_sha}, actual={actual_docs_sha}"
        )

    script_counts = collections.Counter()
    script_bytes = collections.Counter()
    char_counts = collections.Counter()
    latin_words = collections.Counter()
    han_bigrams = collections.Counter()
    han_trigrams = collections.Counter()
    document_bytes = []
    document_codepoints = []
    document_ids = set()
    total_bytes = 0
    total_codepoints = 0
    total_latin_words = 0
    total_han_chars = 0
    total_nonempty = 0
    total_lines = 0
    max_line_bytes = 0

    with documents_path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            total_lines += 1
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise SystemExit(f"invalid JSONL at line {line_number}: {exc}") from exc
            if not isinstance(row, dict) or not isinstance(row.get("id"), str) or not isinstance(row.get("text"), str):
                raise SystemExit(f"line {line_number} requires string id and text")
            document_id, text = row["id"], row["text"]
            if document_id in document_ids:
                raise SystemExit(f"duplicate document id: {document_id}")
            document_ids.add(document_id)
            if not text.strip():
                continue
            total_nonempty += 1
            encoded_len = len(text.encode("utf-8"))
            codepoint_len = len(text)
            document_bytes.append(encoded_len)
            document_codepoints.append(codepoint_len)
            total_bytes += encoded_len
            total_codepoints += codepoint_len

            han_run = []
            for char in text:
                bucket = script_bucket(char)
                script_counts[bucket] += 1
                script_bytes[bucket] += len(char.encode("utf-8"))
                char_counts[char] += 1
                if bucket == "han":
                    total_han_chars += 1
                    han_run.append(char)
                else:
                    if len(han_run) >= 2:
                        han_bigrams.update(han_run[i] + han_run[i + 1] for i in range(len(han_run) - 1))
                    if len(han_run) >= 3:
                        han_trigrams.update(han_run[i] + han_run[i + 1] + han_run[i + 2] for i in range(len(han_run) - 2))
                    han_run = []
            if len(han_run) >= 2:
                han_bigrams.update(han_run[i] + han_run[i + 1] for i in range(len(han_run) - 1))
            if len(han_run) >= 3:
                han_trigrams.update(han_run[i] + han_run[i + 1] + han_run[i + 2] for i in range(len(han_run) - 2))

            words = re.findall(r"[A-Za-z]+(?:['’][A-Za-z]+)?", text.casefold())
            latin_words.update(words)
            total_latin_words += len(words)
            max_line_bytes = max(max_line_bytes, max((len(x.encode("utf-8")) for x in text.splitlines()), default=0))

    if total_nonempty != len(document_ids):
        raise SystemExit("empty documents detected; this audit expects prefiltered non-empty records")

    report = {
        "schema": "adgi-corpus-coverage-report-v1",
        "scope": "selected OASST1 pilot documents only; not the full OASST1 release and not production corpus approval",
        "source": {
            "source": manifest.get("source"),
            "source_revision": manifest.get("source_revision"),
            "source_archive_sha256": manifest.get("source_archive_sha256"),
            "documents_sha256": actual_docs_sha,
            "license_declared": manifest.get("license_declared"),
            "training_eligibility": manifest.get("training_eligibility"),
            "production_training_eligibility": manifest.get("production_training_eligibility"),
            "source_tree_count": manifest.get("source_tree_count"),
            "usable_tree_count": manifest.get("usable_tree_count"),
            "selected_tree_count": manifest.get("selected_tree_count"),
            "selected_tree_counts_by_language": manifest.get("selected_tree_counts_by_language"),
            "selected_message_counts_by_language": manifest.get("selected_message_counts_by_language"),
            "selection_filters": manifest.get("filters"),
            "artifact_documents_path": documents_path.name,
        },
        "corpus": {
            "document_count": total_nonempty,
            "jsonl_rows": total_lines,
            "utf8_bytes": total_bytes,
            "unicode_codepoints": total_codepoints,
            "distinct_codepoints": len(char_counts),
            "document_utf8_byte_lengths": percentiles(document_bytes),
            "document_codepoint_lengths": percentiles(document_codepoints),
            "max_line_utf8_bytes": max_line_bytes,
            "latin_ascii_word_token_count": total_latin_words,
            "distinct_latin_ascii_words": len(latin_words),
            "han_codepoint_count": total_han_chars,
            "distinct_han_codepoints": sum(1 for ch in char_counts if script_bucket(ch) == "han"),
            "distinct_han_bigrams": len(han_bigrams),
            "distinct_han_trigrams": len(han_trigrams),
        },
        "unicode_script_and_class_counts": {
            key: {"codepoints": script_counts[key], "utf8_bytes": script_bytes[key]}
            for key in sorted(script_counts)
        },
        "long_tail": {
            "top_100_characters": [
                {"character": ch, "codepoint": f"U+{ord(ch):04X}", "count": count}
                for ch, count in char_counts.most_common(100)
            ],
            "top_100_latin_ascii_words": [
                {"unit": word, "count": count} for word, count in latin_words.most_common(100)
            ],
            "top_100_han_bigrams": [
                {"unit": unit, "count": count} for unit, count in han_bigrams.most_common(100)
            ],
            "top_100_han_trigrams": [
                {"unit": unit, "count": count} for unit, count in han_trigrams.most_common(100)
            ],
            "latin_word_frequency_singletons": sum(1 for count in latin_words.values() if count == 1),
            "character_frequency_singletons": sum(1 for count in char_counts.values() if count == 1),
        },
        "limitations": [
            "Unicode script buckets are not language identification. Han characters can occur in Chinese and Japanese.",
            "Latin word counts are an ASCII-letter diagnostic, not multilingual word segmentation.",
            "Han bigrams/trigrams are contiguous Han runs, not linguistically validated words or phrases.",
            "The source artifact contains selected documents from 3,000 conversation trees, not every source tree or message.",
            "This report does not measure tokenizer efficiency or compare vocabulary capacities; those require a separate tokenizer benchmark.",
            "The source manifest marks this data INTERNAL_RESEARCH_PILOT_ONLY and production_training_eligibility NOT_APPROVED.",
        ],
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "corpus-coverage.json"
    md_path = output_dir / "corpus-coverage.md"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    rows = [
        "# ADGI OASST1 pilot corpus coverage",
        "",
        "**Scope:** selected OASST1 pilot documents only; not the full OASST1 release and not production approval.",
        "",
        f"- Source revision: `{report['source']['source_revision']}`",
        f"- Source archive SHA-256: `{report['source']['source_archive_sha256']}`",
        f"- Documents SHA-256: `{actual_docs_sha}`",
        f"- Documents: {total_nonempty:,}",
        f"- UTF-8 bytes: {total_bytes:,}",
        f"- Unicode code points: {total_codepoints:,}",
        f"- Distinct code points: {len(char_counts):,}",
        "",
        "## Unicode script/class distribution",
        "",
        "| Bucket | Code points | UTF-8 bytes |",
        "|---|---:|---:|",
    ]
    for key in sorted(script_counts):
        rows.append(f"| {key} | {script_counts[key]:,} | {script_bytes[key]:,} |")
    rows += [
        "",
        "## Document length percentiles",
        "",
        "| Measure | Min | P50 | P90 | P95 | P99 | Max | Mean |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for label, values in (("UTF-8 bytes", percentiles(document_bytes)), ("Code points", percentiles(document_codepoints))):
        rows.append("| " + label + " | " + " | ".join(str(values[k]) for k in ("min", "p50", "p90", "p95", "p99", "max", "mean")) + " |")
    rows += [
        "",
        "## Long-tail summary",
        "",
        f"- ASCII-letter word tokens: {total_latin_words:,} ({len(latin_words):,} distinct)",
        f"- Singleton ASCII words: {report['long_tail']['latin_word_frequency_singletons']:,}",
        f"- Han code points: {total_han_chars:,} ({report['corpus']['distinct_han_codepoints']:,} distinct)",
        f"- Distinct Han bigrams: {len(han_bigrams):,}",
        f"- Distinct Han trigrams: {len(han_trigrams):,}",
        f"- Singleton characters: {report['long_tail']['character_frequency_singletons']:,}",
        "",
        "## Interpretation limits",
        "",
    ]
    rows.extend(f"- {item}" for item in report["limitations"])
    md_path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--documents", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    report = run(args.documents, args.manifest, args.output_dir)
    print(json.dumps({
        "documents": report["corpus"]["document_count"],
        "utf8_bytes": report["corpus"]["utf8_bytes"],
        "codepoints": report["corpus"]["unicode_codepoints"],
        "distinct_codepoints": report["corpus"]["distinct_codepoints"],
        "documents_sha256": report["source"]["documents_sha256"],
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
