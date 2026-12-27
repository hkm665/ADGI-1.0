#!/usr/bin/env python3
"""Metadata-only audit for the pinned Amazon Alexa Topical-Chat conversations."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

SOURCE = "alexa/Topical-Chat"
REVISION = "7c939229cbcf6f55f6977b341a5a2f2fe982d53f"
EXPECTED_SPLITS = {
    "train": (8628, 188378),
    "valid_freq": (539, 11681),
    "valid_rare": (539, 11692),
    "test_freq": (539, 11760),
    "test_rare": (539, 11770),
}
EXPECTED_FILES = tuple(f"conversations/{split}.json" for split in EXPECTED_SPLITS)
EMAIL_RE = re.compile(r"(?i)\\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\\.[A-Z]{2,}\\b")
SSN_RE = re.compile(r"(?<!\\d)\\d{3}-\\d{2}-\\d{4}(?!\\d)")
PHONE_RE = re.compile(r"(?<!\\w)(?:\\+?1[ .-]?)?(?:\\(?\\d{3}\\)?[ .-]?)\\d{3}[ .-]\\d{4}(?!\\w)")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def histogram_quantile(histogram: Counter, fraction: float):
    total = sum(histogram.values())
    if not total:
        return None
    target = round((total - 1) * fraction)
    seen = 0
    for value in sorted(histogram):
        seen += histogram[value]
        if seen > target:
            return int(value) if isinstance(value, str) and value.isdigit() else value
    return max(histogram)


def audit_topical_chat(root: Path) -> dict:
    readme = root / "README.md"
    data_license = root / "DATALICENSE"
    if not readme.is_file() or not data_license.is_file():
        raise FileNotFoundError("Topical-Chat README.md and DATALICENSE are required")
    missing = [name for name in EXPECTED_FILES if not (root / name).is_file()]
    if missing:
        raise FileNotFoundError("missing Topical-Chat conversation files: " + ", ".join(missing))

    split_reports = {}
    seen_ids = {}
    exact_hashes = {}
    cross_split_id_overlaps = 0
    exact_duplicate_conversations = 0
    aggregate = Counter()
    role_counts = Counter()
    privacy_counts = Counter()
    sentiment_counts = Counter()
    rating_counts = Counter()

    for relative in EXPECTED_FILES:
        split = Path(relative).stem
        path = root / relative
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError(f"{relative} must contain a JSON object keyed by conversation ID")

        turns = Counter()
        message_chars = Counter()
        stats = Counter()
        for conversation_id, conversation in data.items():
            if conversation_id in seen_ids:
                cross_split_id_overlaps += 1
            else:
                seen_ids[conversation_id] = split

            if not isinstance(conversation, dict):
                stats["malformed_conversations"] += 1
                continue
            content = conversation.get("content")
            if not isinstance(content, list):
                stats["malformed_conversations"] += 1
                continue

            canonical_messages = []
            valid_turns = 0
            for turn in content:
                if not isinstance(turn, dict):
                    stats["malformed_turns"] += 1
                    continue
                message = turn.get("message")
                agent = turn.get("agent")
                if not isinstance(message, str):
                    stats["non_text_messages"] += 1
                    continue
                valid_turns += 1
                stats["utterances"] += 1
                stats["characters"] += len(message)
                stats["whitespace_words"] += len(message.split())
                message_chars[len(message)] += 1
                role_counts[agent if agent in ("agent_1", "agent_2") else "other_or_missing"] += 1
                privacy_counts["email"] += len(EMAIL_RE.findall(message))
                privacy_counts["us_ssn"] += len(SSN_RE.findall(message))
                privacy_counts["us_phone"] += len(PHONE_RE.findall(message))
                canonical_messages.append((agent, message))
                sentiment = turn.get("sentiment")
                if isinstance(sentiment, str) and sentiment:
                    sentiment_counts[sentiment] += 1
                stats["missing_turn_rating"] += int(not turn.get("turn_rating"))
            turns[valid_turns] += 1
            rating = conversation.get("conversation_rating")
            if isinstance(rating, dict):
                for value in rating.values():
                    if isinstance(value, str) and value:
                        rating_counts[value] += 1

            canonical = json.dumps(canonical_messages, ensure_ascii=False, separators=(",", ":"))
            digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
            if digest in exact_hashes:
                exact_duplicate_conversations += 1
            else:
                exact_hashes[digest] = split

        expected_conversations, expected_utterances = EXPECTED_SPLITS[split]
        split_reports[relative] = {
            "sha256": sha256(path),
            "bytes": path.stat().st_size,
            "conversation_count": len(data),
            "utterance_count": stats["utterances"],
            "whitespace_word_count": stats["whitespace_words"],
            "character_count": stats["characters"],
            "matches_published_conversation_count": len(data) == expected_conversations,
            "matches_published_utterance_count": stats["utterances"] == expected_utterances,
            "turns_per_conversation_quantiles": {
                "p50": histogram_quantile(turns, 0.50),
                "p90": histogram_quantile(turns, 0.90),
                "p99": histogram_quantile(turns, 0.99),
                "max": max(turns, default=0),
            },
            "utterance_character_quantiles": {
                "p50": histogram_quantile(message_chars, 0.50),
                "p90": histogram_quantile(message_chars, 0.90),
                "p99": histogram_quantile(message_chars, 0.99),
            },
            "quality_counts": {
                "malformed_conversations": stats["malformed_conversations"],
                "malformed_turns": stats["malformed_turns"],
                "non_text_messages": stats["non_text_messages"],
                "missing_turn_rating": stats["missing_turn_rating"],
            },
        }
        aggregate["conversations"] += len(data)
        aggregate["utterances"] += stats["utterances"]
        aggregate["words"] += stats["whitespace_words"]
        aggregate["characters"] += stats["characters"]
        aggregate["malformed_conversations"] += stats["malformed_conversations"]
        aggregate["malformed_turns"] += stats["malformed_turns"]
        aggregate["non_text_messages"] += stats["non_text_messages"]

    published_conversations = sum(v[0] for v in EXPECTED_SPLITS.values())
    published_utterances = sum(v[1] for v in EXPECTED_SPLITS.values())
    return {
        "schema": "adgi-topical-chat-communication-audit-v1",
        "source": SOURCE,
        "source_revision": REVISION,
        "data_license": "Community Data License Agreement — Sharing 1.0",
        "readme_sha256": sha256(readme),
        "data_license_sha256": sha256(data_license),
        "splits": split_reports,
        "aggregate": {
            "conversation_count": aggregate["conversations"],
            "utterance_count": aggregate["utterances"],
            "whitespace_word_count": aggregate["words"],
            "character_count": aggregate["characters"],
            "quality_counts": {
                "malformed_conversations": aggregate["malformed_conversations"],
                "malformed_turns": aggregate["malformed_turns"],
                "non_text_messages": aggregate["non_text_messages"],
            },
            "role_message_counts": dict(role_counts),
            "privacy_pattern_match_counts": dict(privacy_counts),
            "sentiment_annotation_counts": dict(sentiment_counts),
            "conversation_rating_counts": dict(rating_counts),
        },
        "published_metadata": {
            "conversation_count": published_conversations,
            "utterance_count": published_utterances,
        },
        "matches_published_aggregate_counts": (
            aggregate["conversations"] == published_conversations
            and aggregate["utterances"] == published_utterances
        ),
        "cross_split_conversation_id_overlap_count": cross_split_id_overlaps,
        "exact_duplicate_conversation_count": exact_duplicate_conversations,
        "limitations": [
            "This is a metadata-only aggregate audit; no conversation text, participant IDs, or matched strings are exported.",
            "Email/phone/SSN regex matches are pattern counts, not confirmed personal data; false positives are possible.",
            "Names, addresses, contextual identifiers and indirect identification are not comprehensively detected.",
            "Only conversations/*.json are audited; reading_sets and embedded external source material are intentionally excluded.",
            "The repository DATALICENSE is CDLA Sharing 1.0; source terms and the legal treatment of trained model weights require separate review.",
            "This audit does not perform semantic quality review, cross-corpus near-duplicate detection, or tokenizer-specific token counting.",
        ],
        "training_eligibility": "NOT_APPROVED",
        "training_status": "NOT_TRAINED",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True, help="Pinned Topical-Chat repository root")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    report = audit_topical_chat(Path(args.data_dir))
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\\n", encoding="utf-8")


if __name__ == "__main__":
    main()
