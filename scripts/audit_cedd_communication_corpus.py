#!/usr/bin/env python3
"""Metadata-only structural and privacy-pattern audit for pinned CEDD text files."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

SOURCE = "OpenLLM-France/Claire-Dialogue-English-CC-BY-SA"
REVISION = "3704bf27bb314a8f89f3c476246f0bc8a0e79922"
EXPECTED_FILES = (
    "EN/AMI/train.txt", "EN/AMI/test.txt",
    "EN/ICSI/train.txt", "EN/ICSI/test.txt",
    "EN/DialogStudio_CR_Redial/train.txt",
    "EN/DialogStudio_ODD_chitchat-dataset/train.txt",
    "EN/DialogStudio_TOD_ABCD/train.txt",
    "EN/DialogStudio_TOD_AirDialogue/train.txt",
    "EN/DialogStudio_TOD_AirDialogue/test.txt",
    "EN/DialogStudio_TOD_MULTIWOZ2_2/train.txt",
    "EN/DialogStudio_TOD_MulDoGO/train.txt",
    "EN/Europarl/train.txt",
)
SPEAKER_RE = re.compile(r"^\[([^\]]+):\]\s*(.*)$")
EMAIL_RE = re.compile(r"(?i)\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b")
SSN_RE = re.compile(r"(?<!\d)\d{3}-\d{2}-\d{4}(?!\d)")
PHONE_RE = re.compile(r"(?<!\w)(?:\+?1[ .-]?)?(?:\(?\d{3}\)?[ .-]?)\d{3}[ .-]\d{4}(?!\w)")
PII_TAG_RE = re.compile(r"\[PII\]", re.IGNORECASE)
SPECIAL_TAG_RE = re.compile(r"\[(?:PII|NOISE|LAUGHTER|vocalsound|disfmarker|gap)\]", re.IGNORECASE)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _metadata_key(relative_path: str, available_keys) -> str:
    parts = relative_path.split("/")
    split_key = "/".join(parts[:-1] + [parts[-1][:-4].upper()])
    source_key = "/".join(parts[:-1])
    # The metadata file has split-specific rows only for AMI, ICSI and AirDialogue;
    # other source families publish one aggregate row for their train.txt file.
    if split_key in available_keys:
        return split_key
    if source_key in available_keys:
        return source_key
    return split_key


def _histogram_quantile(histogram, fraction):
    """Return the exact nearest-rank-style quantile without retaining raw observations."""
    total = sum(histogram.values())
    if not total:
        return None
    target_index = round((total - 1) * fraction)
    cumulative = 0
    for value in sorted(histogram):
        cumulative += histogram[value]
        if cumulative > target_index:
            return value
    return max(histogram)


def audit_cedd(root: Path) -> dict:
    metadata_path = root / "EN" / "metadata.csv"
    readme_path = root / "README.md"
    if not metadata_path.is_file():
        raise FileNotFoundError(f"missing metadata file: {metadata_path}")
    if not readme_path.is_file():
        raise FileNotFoundError(f"missing source license/attribution README: {readme_path}")
    missing = [name for name in EXPECTED_FILES if not (root / name).is_file()]
    if missing:
        raise FileNotFoundError("missing expected CEDD files: " + ", ".join(missing))

    with metadata_path.open("r", encoding="utf-8", newline="") as stream:
        metadata_rows = list(csv.DictReader(stream))
    metadata_by_dataset = {row["dataset"]: row for row in metadata_rows}
    per_file = {}
    aggregate = Counter()
    pii = Counter()
    source_summaries = {}

    for relative in EXPECTED_FILES:
        path = root / relative
        key = _metadata_key(relative, metadata_by_dataset)
        meta = metadata_by_dataset.get(key)
        if meta is None:
            raise ValueError(f"metadata.csv has no row for {key}")
        stats = Counter()
        turn_hist = Counter()
        speaker_counts = Counter()
        turn_length_hist = Counter()
        current_turns = 0
        current_chars = 0

        def finish_conversation():
            nonlocal current_turns, current_words, current_chars
            if current_turns:
                stats["conversations"] += 1
                stats["conversation_characters"] += current_chars
                turn_hist[str(current_turns)] += 1
            current_turns = 0
            current_chars = 0

        with path.open("r", encoding="utf-8", errors="strict") as stream:
            for line in stream:
                line = line.rstrip("\r\n")
                if not line.strip():
                    finish_conversation()
                    continue
                stats["nonempty_lines"] += 1
                match = SPEAKER_RE.match(line)
                if match:
                    speaker = match.group(1).strip()
                    body = match.group(2)
                    speaker_counts[speaker] += 1
                else:
                    stats["malformed_turn_lines"] += 1
                    body = line
                stats["turns"] += 1
                current_turns += 1
                words = body.split()
                current_chars += len(body)
                turn_length_hist[len(body)] += 1
                stats["characters"] += len(body)
                stats["whitespace_words"] += len(words)
                stats["pii_email_pattern_matches"] += len(EMAIL_RE.findall(body))
                stats["pii_us_ssn_pattern_matches"] += len(SSN_RE.findall(body))
                stats["pii_us_phone_pattern_matches"] += len(PHONE_RE.findall(body))
                stats["pii_marker_tags"] += len(PII_TAG_RE.findall(body))
                stats["special_annotation_tags"] += len(SPECIAL_TAG_RE.findall(body))
                stats["replacement_characters"] += body.count("\ufffd")
                stats["control_characters"] += sum(ord(ch) < 32 and ch not in "\t" for ch in body)
        finish_conversation()

        actual = {
            "conversations": stats["conversations"],
            "turns": stats["turns"],
            "words": stats["whitespace_words"],
        }
        declared = {
            "conversations": int(meta["conversations"]),
            "turns": int(meta["turns"]),
            "words": int(meta["words"]),
        }
        per_file[relative] = {
            "sha256": sha256(path),
            "bytes": path.stat().st_size,
            "actual": actual,
            "metadata_declared": declared,
            "matches_metadata_structure": (
                actual["conversations"] == declared["conversations"]
                and actual["turns"] == declared["turns"]
            ),
            "whitespace_word_count_delta_vs_metadata": actual["words"] - declared["words"],
            "characters": stats["characters"],
            "mean_turn_characters": round(stats["characters"] / stats["turns"], 2) if stats["turns"] else 0,
            "turn_character_quantiles": {
                "p50": _histogram_quantile(turn_length_hist, 0.50),
                "p90": _histogram_quantile(turn_length_hist, 0.90),
                "p99": _histogram_quantile(turn_length_hist, 0.99),
            },
            "conversation_turn_quantiles": {
                "p50": _histogram_quantile(turn_hist, 0.50),
                "p90": _histogram_quantile(turn_hist, 0.90),
                "p99": _histogram_quantile(turn_hist, 0.99),
                "max": max((int(value) for value in turn_hist), default=0),
            },
            "turn_count_histogram": dict(sorted(turn_hist.items(), key=lambda item: int(item[0]))),
            "speaker_label_count": len(speaker_counts),
            "anonymized_speaker_label_count": sum(
                1 for label in speaker_counts
                if re.match(r"(?i)^(?:speaker|spk|participant|person|agent)\s*\d+$", label)
            ),
            "named_or_other_speaker_label_count": sum(
                1 for label in speaker_counts
                if not re.match(r"(?i)^(?:speaker|spk|participant|person|agent)\s*\d+$", label)
            ),
            "quality_and_privacy_pattern_counts": {
                name: stats[name] for name in (
                    "malformed_turn_lines", "replacement_characters", "control_characters",
                    "pii_email_pattern_matches", "pii_us_ssn_pattern_matches",
                    "pii_us_phone_pattern_matches", "pii_marker_tags", "special_annotation_tags",
                )
            },
        }
        aggregate.update(stats)
        source_summaries[key] = actual

    total_structure_matches = all(
        per_file[name]["matches_metadata_structure"] for name in EXPECTED_FILES
    )
    declared_totals = {
        metric: sum(per_file[name]["metadata_declared"][metric] for name in EXPECTED_FILES)
        for metric in ("conversations", "turns", "words")
    }
    return {
        "schema": "adgi-cedd-communication-audit-v1",
        "source": SOURCE,
        "source_revision": REVISION,
        "dataset_card_license_declaration": "CC-BY-SA-4.0",
        "metadata_file_sha256": sha256(metadata_path),
        "source_readme_sha256": sha256(readme_path),
        "files": per_file,
        "aggregate": {
            "conversation_count": aggregate["conversations"],
            "turn_count": aggregate["turns"],
            "character_count": aggregate["characters"],
            "whitespace_word_count": aggregate["whitespace_words"],
            "quality_and_privacy_pattern_counts": {
                name: aggregate[name] for name in (
                    "malformed_turn_lines", "replacement_characters", "control_characters",
                    "pii_email_pattern_matches", "pii_us_ssn_pattern_matches",
                    "pii_us_phone_pattern_matches", "pii_marker_tags", "special_annotation_tags",
                )
            },
        },
        "all_file_structure_counts_match_published_metadata": total_structure_matches,
        "published_metadata_aggregate": declared_totals,
        "actual_minus_metadata_whitespace_word_count": aggregate["whitespace_words"] - declared_totals["words"],
        "published_metadata_by_source": source_summaries,
        "limitations": [
            "This is a structural, count-only and pattern-based audit; no conversation text is exported.",
            "Regex matches are not confirmed personal data and may include false positives.",
            "Names, addresses, contextual identifiers and speaker identity disclosure are not comprehensively detected.",
            "The dataset aggregates multiple source corpora; each source's original license, attribution and additional conditions still require review.",
            "CC BY-SA 4.0 metadata is not legal approval and does not resolve downstream model/output licensing questions.",
            "The report does not perform near-duplicate detection or train/validation/test leakage analysis.",
        ],
        "training_eligibility": "NOT_APPROVED",
        "training_status": "NOT_TRAINED",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True, help="Root directory containing EN/ and its source folders")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    report = audit_cedd(Path(args.data_dir))
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "aggregate": report["aggregate"],
        "all_file_structure_counts_match_published_metadata": report["all_file_structure_counts_match_published_metadata"],
        "actual_minus_metadata_whitespace_word_count": report["actual_minus_metadata_whitespace_word_count"],
        "training_eligibility": report["training_eligibility"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
