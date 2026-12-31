#!/usr/bin/env python3
"""Prepare an evaluation-only prompt/reference JSONL from CrossWOZ's official test split."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import unicodedata
import zipfile
from collections import Counter
from pathlib import Path

SOURCE_REVISION = "df82c9fdff91b9b130f2d6b89110d3870ba6260e"
SOURCE_REPOSITORY = "https://github.com/thu-coai/CrossWOZ"
SOURCE_ARCHIVE_PATH = "data/crosswoz/test.json.zip"
SOURCE_LICENSE = "Apache-2.0"
_PHONE_OR_EMAIL = re.compile(
    r"(?:[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,})|(?:\+?\d[\d\s().-]{7,}\d)",
    re.IGNORECASE,
)
_URL = re.compile(r"https?://\S+", re.IGNORECASE)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normalize_text(text: str) -> str:
    value = unicodedata.normalize("NFKC", text).casefold()
    return " ".join(value.split())


def normalize_dialog_content(text: str) -> str:
    # Remove role labels so CrossWOZ Chinese labels can be compared with the
    # pilot's English "User:" / "Assistant:" serialization.
    value = re.sub(
        r"(?im)^\s*(?:user|assistant|用户|系统)\s*[:：]\s*",
        "",
        text,
    )
    return normalize_text(value)


def build_pilot_overlap_index(documents, *, min_overlap_chars: int = 48):
    """Index normalized contiguous character spans from pilot documents.

    A 48-character exact span is a conservative leakage signal. It catches
    copied passages despite role-label/whitespace/case normalization without
    treating generic short phrases as corpus overlap.
    """
    if min_overlap_chars < 16:
        raise ValueError("min_overlap_chars must be at least 16")
    normalized_documents = set()
    shingles = set()
    for document in documents:
        if not isinstance(document, str):
            continue
        normalized = normalize_dialog_content(document)
        if not normalized:
            continue
        normalized_documents.add(normalized)
        if len(normalized) >= min_overlap_chars:
            shingles.update(
                normalized[index:index + min_overlap_chars]
                for index in range(len(normalized) - min_overlap_chars + 1)
            )
    return {
        "documents": normalized_documents,
        "shingles": shingles,
        "min_overlap_chars": min_overlap_chars,
    }


def has_pilot_overlap(candidate: str, overlap_index) -> bool:
    """Return true for exact normalized document matches or long copied spans."""
    normalized = normalize_dialog_content(candidate)
    if not normalized:
        return False
    documents = overlap_index["documents"]
    if normalized in documents:
        return True
    minimum = overlap_index["min_overlap_chars"]
    if len(normalized) < minimum:
        return False
    shingles = overlap_index["shingles"]
    return any(
        normalized[index:index + minimum] in shingles
        for index in range(len(normalized) - minimum + 1)
    )


def _dialog_items(payload):
    if isinstance(payload, list):
        return [(str(item.get("dialog_id", index)), item) for index, item in enumerate(payload) if isinstance(item, dict)]
    if not isinstance(payload, dict):
        raise ValueError("CrossWOZ JSON root must be an object or list")
    if "messages" in payload:
        return [(str(payload.get("dialog_id", "0")), payload)]
    items = []
    for key, value in payload.items():
        if isinstance(value, dict):
            items.append((str(value.get("dialog_id", key)), value))
    return items


def _messages(dialog: dict):
    raw = dialog.get("messages")
    result = []

    def append_message(item):
        if not isinstance(item, dict):
            return
        content = item.get("content")
        role = item.get("role")
        if not isinstance(content, str) or not content.strip():
            return
        role = str(role).strip().lower()
        if role in {"usr", "user", "human"}:
            normalized_role = "user"
        elif role in {"sys", "system", "assistant"}:
            normalized_role = "system"
        else:
            return
        result.append((normalized_role, content.strip()))

    if isinstance(raw, list):
        # Official CrossWOZ source archive stores one object per message.
        for item in raw:
            append_message(item)
        return result

    if isinstance(raw, dict):
        # Some published conversions store aligned content and role arrays.
        contents = raw.get("content")
        roles = raw.get("role")
        if not isinstance(contents, list) or not isinstance(roles, list) or len(contents) != len(roles):
            raise ValueError("dialog messages content/role arrays must be aligned")
        for content, role in zip(contents, roles):
            append_message({"content": content, "role": role})
        return result

    raise ValueError("dialog messages must be a list of message objects or an object with content/role arrays")


def extract_records(payload, *, max_context_messages: int = 6):
    if max_context_messages < 1:
        raise ValueError("max_context_messages must be positive")
    records = []
    seen_dialog_ids = set()
    seen_pairs = set()
    excluded = Counter()
    for dialog_key, dialog in _dialog_items(payload):
        dialog_id = str(dialog.get("dialog_id") or dialog_key).strip()
        if not dialog_id or dialog_id in seen_dialog_ids:
            excluded["missing_or_duplicate_dialog_id"] += 1
            continue
        seen_dialog_ids.add(dialog_id)
        try:
            messages = _messages(dialog)
        except ValueError:
            excluded["invalid_message_schema"] += 1
            continue
        dialog_type = str(dialog.get("type") or "unknown")
        for user_index, (role, _content) in enumerate(messages):
            if role != "user":
                continue
            response_index = (
                user_index + 1
                if user_index + 1 < len(messages)
                and messages[user_index + 1][0] == "system"
                else None
            )
            if response_index is None:
                excluded["user_turn_without_system_response"] += 1
                continue
            context = messages[max(0, user_index - max_context_messages + 1):user_index + 1]
            prompt = "\n".join(
                f"{'User' if item_role == 'user' else 'Assistant'}:\n{text}"
                for item_role, text in context
            ) + "\nAssistant:\n"
            reference = messages[response_index][1]
            if len(reference.strip()) < 2:
                excluded["empty_or_tiny_reference"] += 1
                continue
            if _PHONE_OR_EMAIL.search(prompt) or _PHONE_OR_EMAIL.search(reference) or _URL.search(prompt) or _URL.search(reference):
                excluded["contact_or_url_pattern"] += 1
                continue
            normalized_pair = normalize_text(prompt + "\n" + reference)
            if normalized_pair in seen_pairs:
                excluded["duplicate_prompt_reference_pair"] += 1
                continue
            seen_pairs.add(normalized_pair)
            turn_index = user_index
            sample_id = hashlib.sha256(
                f"{SOURCE_REVISION}:{dialog_id}:{turn_index}".encode("utf-8")
            ).hexdigest()[:24]
            records.append({
                "sample_id": sample_id,
                "dialog_id": dialog_id,
                "turn_index": turn_index,
                "source": "CrossWOZ",
                "source_revision": SOURCE_REVISION,
                "source_split": "test",
                "license": SOURCE_LICENSE,
                "language_bucket": "zh",
                "domain": "task_oriented_cross_domain",
                "dialog_type": dialog_type,
                "prompt": prompt,
                "reference_continuation": reference,
            })
    return records, dict(excluded)


def load_test_payload(archive: Path):
    with zipfile.ZipFile(archive) as bundle:
        candidates = [name for name in bundle.namelist() if name.lower().endswith(".json")]
        if len(candidates) != 1:
            raise ValueError(f"expected exactly one JSON file in test archive, found {candidates}")
        with bundle.open(candidates[0]) as stream:
            payload = json.loads(stream.read().decode("utf-8"))
    return payload, candidates[0]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, help="Pinned CrossWOZ data/crosswoz/test.json.zip")
    parser.add_argument("--output", required=True, help="Evaluation-only prompt/reference JSONL")
    parser.add_argument("--manifest", help="Manifest path; defaults to OUTPUT.manifest.json")
    parser.add_argument("--exclude-documents", help="Optional pilot documents.jsonl for exact normalized-text exclusion")
    parser.add_argument("--max-context-messages", type=int, default=6)
    parser.add_argument("--minimum-pairs", type=int, default=50)
    parser.add_argument("--min-overlap-chars", type=int, default=48)
    args = parser.parse_args(argv)
    if args.minimum_pairs < 1:
        parser.error("--minimum-pairs must be positive")
    if args.min_overlap_chars < 16:
        parser.error("--min-overlap-chars must be at least 16")
    archive = Path(args.archive)
    output = Path(args.output)
    manifest_path = Path(args.manifest) if args.manifest else Path(str(output) + ".manifest.json")
    payload, member_name = load_test_payload(archive)
    records, excluded = extract_records(payload, max_context_messages=args.max_context_messages)

    overlap_index = build_pilot_overlap_index([])
    overlap_checked = False
    if args.exclude_documents:
        pilot_documents = []
        for line in Path(args.exclude_documents).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            document_text = row.get("text")
            if isinstance(document_text, str):
                pilot_documents.append(document_text)
        overlap_index = build_pilot_overlap_index(
            pilot_documents, min_overlap_chars=args.min_overlap_chars
        )
        overlap_checked = True
        kept = []
        for row in records:
            candidates = (
                row["prompt"],
                row["reference_continuation"],
                row["prompt"] + "\n" + row["reference_continuation"],
            )
            if any(has_pilot_overlap(candidate, overlap_index) for candidate in candidates):
                excluded["pilot_corpus_contiguous_overlap"] += 1
            else:
                kept.append(row)
        records = kept

    output.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="\n") as stream:
        for row in records:
            stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    dialog_count = len({row["dialog_id"] for row in records})
    by_type = Counter(row["dialog_type"] for row in records)
    corpus_digest = hashlib.sha256(output.read_bytes()).hexdigest()
    manifest = {
        "schema": "adgi-crosswoz-evaluation-prompts-v1",
        "source_repository": SOURCE_REPOSITORY,
        "source_revision": SOURCE_REVISION,
        "source_archive_path": SOURCE_ARCHIVE_PATH,
        "source_archive_sha256": sha256_file(archive),
        "source_archive_member": member_name,
        "license_declared": SOURCE_LICENSE,
        "source_split": "official_test_only",
        "training_eligibility": "EVALUATION_ONLY_NOT_TRAINING",
        "raw_archive_copied_to_repository": False,
        "record_count": len(records),
        "distinct_dialog_count": dialog_count,
        "minimum_required_distinct_dialogs": args.minimum_pairs,
        "sample_gate": (
            "READY_FOR_GENERATION_EVALUATION"
            if dialog_count >= args.minimum_pairs
            else "INSUFFICIENT_DISTINCT_DIALOG_COUNT"
        ),
        "record_count_by_dialog_type": dict(sorted(by_type.items())),
        "excluded_record_counts": dict(sorted(excluded.items())),
        "max_context_messages": args.max_context_messages,
        "output_sha256": corpus_digest,
        "privacy_review": "PATTERN_FILTER_APPLIED_MANUAL_REVIEW_REQUIRED",
        "pilot_overlap_filter": (
            "normalized_role_stripped_exact_document_and_contiguous_character_shingles"
            if overlap_checked else "NOT_RUN_NO_PILOT_DOCUMENTS_PROVIDED"
        ),
        "pilot_overlap_minimum_contiguous_chars": args.min_overlap_chars,
        "pilot_overlap_index_documents": len(overlap_index["documents"]),
        "pilot_overlap_index_shingles": len(overlap_index["shingles"]),
        "pilot_overlap_excluded_record_count": excluded.get("pilot_corpus_contiguous_overlap", 0),
        "near_duplicate_review": "REQUIRED_BEFORE_HUMAN_REVIEW",
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
