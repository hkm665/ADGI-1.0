#!/usr/bin/env python3
"""Audit a pinned OASST1 tree archive without exporting conversation text."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path


EMAIL_RE = re.compile(r"(?i)\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b")
SSN_RE = re.compile(r"(?<!\d)\d{3}-\d{2}-\d{4}(?!\d)")
PHONE_RE = re.compile(r"(?<!\w)(?:\+?1[ .-]?)?(?:\(?\d{3}\)?[ .-]?)\d{3}[ .-]\d{4}(?!\w)")
SOURCE_REVISION = "a2c461b87baf5f2c581c20ca75d13d4e7b21c5cb"
SOURCE_FILE = "2023-04-12_oasst_ready.trees.jsonl.gz"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _eligible_assistant_targets(tree: dict):
    """Count valid assistant targets without importing the ADGI package runtime."""
    root = tree.get("prompt")
    if not isinstance(root, dict):
        return Counter(), set()
    counts = Counter()
    eligible_trees = set()
    tree_id = tree.get("message_tree_id")
    if not isinstance(tree_id, str) or not tree_id:
        return counts, eligible_trees

    def usable(node):
        labels = node.get("labels") or {}
        if isinstance(labels, dict):
            pii_label = labels.get("pii", {})
        elif isinstance(labels, list):
            pii_label = next((item for item in labels if isinstance(item, dict) and item.get("name") == "pii"), {})
        else:
            pii_label = {}
        pii_value = pii_label.get("value", 0) if isinstance(pii_label, dict) else 0
        return (
            node.get("deleted") is not True
            and node.get("review_result") is not False
            and node.get("synthetic") is not True
            and not (isinstance(pii_value, (int, float)) and pii_value > 0)
            and isinstance(node.get("text"), str)
            and bool(node["text"].strip())
        )

    def walk(node, previous_role=None, language=None, ancestors=frozenset()):
        if not isinstance(node, dict) or not usable(node):
            return
        message_id = node.get("message_id")
        if not isinstance(message_id, str) or not message_id or message_id in ancestors:
            return
        role = node.get("role")
        lang = node.get("lang")
        if role not in ("prompter", "assistant") or not isinstance(lang, str) or not lang:
            return
        if language is not None and lang != language:
            return
        mapped = "user" if role == "prompter" else "assistant"
        if previous_role == mapped:
            return
        if mapped == "assistant" and previous_role == "user":
            counts[lang] += 1
            eligible_trees.add(tree_id)
        replies = node.get("replies") or []
        if isinstance(replies, list):
            for child in replies:
                walk(child, mapped, lang, ancestors | {message_id})

    walk(root)
    return counts, eligible_trees


def audit_archive(archive: Path) -> dict:
    totals = Counter()
    roles = Counter()
    languages = Counter()
    eligible_targets = Counter()
    pii = Counter()
    pii_by_language = defaultdict(Counter)
    depth_histogram = Counter()
    duplicate_message_ids = 0
    missing_message_ids = 0
    invalid_trees = 0
    total_chars = 0
    total_word_tokens = 0
    chars_by_language = Counter()
    words_by_language = Counter()
    assistant_target_chars = Counter()
    assistant_target_words = Counter()
    tree_ids = set()
    eligible_tree_ids = defaultdict(set)

    with gzip.open(archive, "rt", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                tree = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSON on source line {line_number}") from exc
            if not isinstance(tree, dict):
                invalid_trees += 1
                continue
            totals["trees"] += 1
            tree_id = tree.get("message_tree_id")
            if isinstance(tree_id, str) and tree_id:
                tree_ids.add(tree_id)
            seen_ids = set()
            root = tree.get("prompt")
            if not isinstance(root, dict):
                invalid_trees += 1
                continue

            def walk(node, depth):
                nonlocal total_chars, total_word_tokens, duplicate_message_ids, missing_message_ids
                if not isinstance(node, dict):
                    totals["non_object_nodes"] += 1
                    return
                totals["messages"] += 1
                depth_histogram[str(depth)] += 1
                message_id = node.get("message_id")
                if not isinstance(message_id, str) or not message_id:
                    missing_message_ids += 1
                elif message_id in seen_ids:
                    duplicate_message_ids += 1
                else:
                    seen_ids.add(message_id)
                role = str(node.get("role") or "MISSING")
                lang = str(node.get("lang") or "MISSING")
                roles[role] += 1
                languages[lang] += 1
                body = node.get("text")
                if isinstance(body, str):
                    total_chars += len(body)
                    total_word_tokens += len(body.split())
                    chars_by_language[lang] += len(body)
                    words_by_language[lang] += len(body.split())
                    pii_counts = {
                        "email": len(EMAIL_RE.findall(body)),
                        "us_ssn_pattern": len(SSN_RE.findall(body)),
                        "us_phone_pattern": len(PHONE_RE.findall(body)),
                    }
                    for kind, count in pii_counts.items():
                        pii[kind] += count
                        pii_by_language[lang][kind] += count
                if node.get("deleted") is True:
                    totals["deleted_messages"] += 1
                if node.get("review_result") is False:
                    totals["rejected_review_messages"] += 1
                if node.get("synthetic") is True:
                    totals["synthetic_messages"] += 1
                labels = node.get("labels") or {}
                pii_label = labels.get("pii", {}) if isinstance(labels, dict) else {}
                pii_value = pii_label.get("value", 0) if isinstance(pii_label, dict) else 0
                if isinstance(pii_value, (int, float)) and pii_value > 0:
                    totals["positive_pii_label_messages"] += 1
                replies = node.get("replies") or []
                if isinstance(replies, list):
                    for child in replies:
                        walk(child, depth + 1)
                else:
                    totals["malformed_replies_fields"] += 1

            walk(root, 1)
            counts_for_tree, trees_for_tree = _eligible_assistant_targets(tree)
            for language, count in counts_for_tree.items():
                eligible_targets[language] += count
                if count:
                    eligible_tree_ids[language].update(trees_for_tree)
            # Count target text separately from all messages so English dialogue
            # training volume is not confused with the multilingual corpus total.
            def count_targets(node, previous_role=None, language=None, ancestors=frozenset()):
                if not isinstance(node, dict):
                    return
                labels = node.get("labels") or {}
                if isinstance(labels, dict):
                    pii_label = labels.get("pii", {})
                elif isinstance(labels, list):
                    pii_label = next((item for item in labels if isinstance(item, dict) and item.get("name") == "pii"), {})
                else:
                    pii_label = {}
                pii_value = pii_label.get("value", 0) if isinstance(pii_label, dict) else 0
                body = node.get("text")
                message_id = node.get("message_id")
                role = node.get("role")
                lang = node.get("lang")
                if (
                    node.get("deleted") is True or node.get("review_result") is False
                    or node.get("synthetic") is True
                    or (isinstance(pii_value, (int, float)) and pii_value > 0)
                    or not isinstance(body, str) or not body.strip()
                    or not isinstance(message_id, str) or not message_id or message_id in ancestors
                    or role not in ("prompter", "assistant")
                    or not isinstance(lang, str) or not lang
                    or (language is not None and language != lang)
                ):
                    return
                mapped = "user" if role == "prompter" else "assistant"
                if mapped == previous_role:
                    return
                if mapped == "assistant" and previous_role == "user":
                    assistant_target_chars[lang] += len(body)
                    assistant_target_words[lang] += len(body.split())
                replies = node.get("replies") or []
                if isinstance(replies, list):
                    for child in replies:
                        count_targets(child, mapped, lang, ancestors | {message_id})
            root_node = tree.get("prompt")
            if isinstance(root_node, dict):
                count_targets(root_node)

    return {
        "schema": "adgi-oasst1-communication-audit-v1",
        "source": "OpenAssistant/oasst1",
        "source_revision": SOURCE_REVISION,
        "source_file": archive.name,
        "source_file_sha256": sha256(archive),
        "dataset_card_license_declaration": "Apache-2.0",
        "counts": dict(sorted(totals.items())),
        "role_counts": dict(sorted(roles.items())),
        "message_language_counts": dict(sorted(languages.items())),
        "eligible_assistant_targets_by_language": dict(sorted(eligible_targets.items())),
        "eligible_tree_counts_by_language": {
            lang: len(ids) for lang, ids in sorted(eligible_tree_ids.items())
        },
        "message_text_characters_by_language": dict(sorted(chars_by_language.items())),
        "message_whitespace_word_count_by_language": dict(sorted(words_by_language.items())),
        "eligible_assistant_target_characters_by_language": dict(sorted(assistant_target_chars.items())),
        "eligible_assistant_target_whitespace_word_count_by_language": dict(sorted(assistant_target_words.items())),
        "pii_pattern_match_counts": dict(sorted(pii.items())),
        "pii_pattern_match_counts_by_language": {
            lang: dict(sorted(values.items())) for lang, values in sorted(pii_by_language.items())
        },
        "tree_depth_message_histogram": dict(sorted(depth_histogram.items(), key=lambda item: int(item[0]))),
        "tree_id_count": len(tree_ids),
        "duplicate_message_ids_within_tree": duplicate_message_ids,
        "missing_message_ids": missing_message_ids,
        "invalid_tree_records": invalid_trees,
        "total_text_characters": total_chars,
        "whitespace_word_count_estimate": total_word_tokens,
        "limitations": [
            "This is a structural and pattern-based audit, not legal approval or complete privacy clearance.",
            "Email, US SSN-shaped, and US phone-shaped patterns are counted only; names, addresses, contextual and indirect identifiers are not covered.",
            "PII regex matches may be false positives; no matched text is exported.",
            "Whitespace word count is a rough statistic, not the ADGI tokenizer token count.",
            "Dataset-card Apache-2.0 metadata is not a substitute for review of upstream contributor terms and intended-use obligations.",
        ],
        "training_eligibility": "NOT_APPROVED",
        "training_status": "NOT_TRAINED",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    archive = Path(args.archive)
    if not archive.is_file():
        raise SystemExit(f"archive not found: {archive}")
    report = audit_archive(archive)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "tree_id_count": report["tree_id_count"],
        "counts": report["counts"],
        "eligible_assistant_targets_by_language": report["eligible_assistant_targets_by_language"],
        "pii_pattern_match_counts": report["pii_pattern_match_counts"],
        "source_file_sha256": report["source_file_sha256"],
        "training_eligibility": report["training_eligibility"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
