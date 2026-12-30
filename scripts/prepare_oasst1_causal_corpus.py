#!/usr/bin/env python3
"""Prepare a tree-isolated OASST1 text corpus for a causal-LM research pilot.

This deliberately emits one document per conversation tree so the downstream
document-level splitter cannot place sibling messages from one tree on both
sides of the train/validation boundary.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
from collections import Counter
from pathlib import Path


SOURCE_REVISION = "a2c461b87baf5f2c581c20ca75d13d4e7b21c5cb"
SOURCE_SHA256 = "2a9a8fd343e9b28e04a895a669d3253f82d93e9c174d440199ae19d5fafbdff7"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _positive_pii_label(value) -> bool:
    if isinstance(value, dict):
        value = value.get("value", None)
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return not math.isfinite(float(value)) or value > 0
    if isinstance(value, str):
        normalized = value.strip().casefold()
        if normalized in {"0", "false", "no", "negative"}:
            return False
        if normalized in {"1", "true", "yes", "positive"}:
            return True
        try:
            score = float(normalized)
        except ValueError:
            # Unknown PII label encodings fail closed instead of becoming negatives.
            return True
        return not math.isfinite(score) or score > 0
    return True


def usable(node: dict) -> bool:
    labels = node.get("labels", {})
    if labels is None:
        labels = {}
    if isinstance(labels, dict):
        pii_values = [labels["pii"]] if "pii" in labels else []
    elif isinstance(labels, list):
        # A malformed entry or duplicate/conflicting PII annotations must not
        # let an earlier negative label hide a later positive one.
        if any(not isinstance(item, dict) for item in labels):
            return False
        pii_values = [
            item["value"] if "value" in item else None
            for item in labels if item.get("name") == "pii"
        ]
    else:
        # Unknown label-container formats cannot be safely treated as "no PII".
        return False
    # These source fields are boolean flags. Python identity checks alone
    # silently accept malformed numeric/string encodings (for example 1 is
    # not True); fail closed rather than admitting a record whose eligibility
    # cannot be established from the declared schema.
    for flag_name in ("deleted", "synthetic", "review_result"):
        if flag_name in node and not isinstance(node[flag_name], bool):
            return False
    return (
        node.get("deleted", False) is False
        and node.get("review_result", True) is not False
        and node.get("synthetic", False) is False
        and not any(_positive_pii_label(value) for value in pii_values)
        and isinstance(node.get("text"), str)
        and bool(node["text"].strip())
    )


def tree_document(tree: dict) -> tuple[str, str, Counter, list[int], list[int]] | None:
    if not isinstance(tree, dict):
        raise ValueError("OASST1 tree record must be an object")
    tree_id = tree.get("message_tree_id")
    root = tree.get("prompt")
    if not isinstance(tree_id, str) or not tree_id or not isinstance(root, dict):
        return None

    def longest_valid_path(node, ancestors):
        # A retained path must be a contiguous dialogue, not merely a path
        # whose eligible messages remain after filtering. Prune the complete
        # descendant branch at the first unsupported role/language so later
        # messages cannot be relabelled as direct replies to earlier ones.
        if (
            not usable(node)
            or node.get("role") not in ("prompter", "assistant")
            or node.get("lang") not in ("en", "zh")
        ):
            return []
        message_id = node.get("message_id")
        if isinstance(message_id, str) and message_id:
            if message_id in ancestors:
                raise ValueError(f"cycle detected in tree {tree_id}")
            next_ancestors = ancestors | {message_id}
        else:
            next_ancestors = ancestors
        replies = node.get("replies", [])
        if replies is None:
            replies = []
        if not isinstance(replies, list):
            raise ValueError(f"tree {tree_id} has a non-list replies field")
        child_paths = []
        for child_index, child in enumerate(replies):
            if not isinstance(child, dict):
                raise ValueError(
                    f"tree {tree_id} has a non-object reply at index {child_index}"
                )
            path = longest_valid_path(child, next_ancestors)
            if path:
                child_paths.append(path)
        if not child_paths:
            return [node]
        # Pick one real root-to-leaf dialogue path rather than concatenating
        # mutually exclusive sibling replies into a false continuous document.
        def tie_break(path):
            ids = "\0".join(
                str(item.get("message_id", "")) for item in path
            )
            return hashlib.sha256(ids.encode("utf-8")).hexdigest()
        def path_quality(path):
            supported = sum(
                1 for item in path
                if item.get("role") in ("prompter", "assistant")
                and item.get("lang") in ("en", "zh")
            )
            return (supported, len(path), tie_break(path))
        best_child = max(child_paths, key=path_quality)
        return [node] + best_child

    path = longest_valid_path(root, set())
    if not path:
        return None
    assistant_positions = [
        index for index, item in enumerate(path)
        if item.get("role") == "assistant"
    ]
    if not assistant_positions:
        return None
    # Do not train the model to terminate immediately after an unanswered prompt.
    path = path[:assistant_positions[-1] + 1]

    if len(path) % 2 != 0 or any(
        item.get("role") != ("prompter" if index % 2 == 0 else "assistant")
        for index, item in enumerate(path)
    ):
        return None

    messages = []
    languages = Counter()
    assistant_turn_start_offsets = []
    assistant_turn_end_offsets = []
    document_length = 0
    for index in range(0, len(path), 2):
        user_node, assistant_node = path[index], path[index + 1]
        user_text = user_node["text"].strip()
        assistant_text = assistant_node["text"].strip()
        if messages:
            document_length += 2
        messages.append(f"User:\n{user_text}")
        document_length += len(messages[-1])
        # Keep the separator outside the user message, but include it in the
        # prefix ending at the exact Assistant header offset.
        document_length += 2
        assistant_turn_start_offsets.append(document_length)
        messages.append(f"Assistant:\n{assistant_text}")
        document_length += len(messages[-1])
        assistant_turn_end_offsets.append(document_length)
        languages[user_node["lang"]] += 1
        languages[assistant_node["lang"]] += 1

    if not messages or not assistant_turn_end_offsets:
        return None
    document_text = "\n\n".join(messages)
    if assistant_turn_end_offsets[-1] != len(document_text):
        raise AssertionError("final assistant turn offset must end the serialized document")
    return (
        tree_id, document_text, languages,
        assistant_turn_start_offsets, assistant_turn_end_offsets,
    )

def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--max-trees", type=int, default=3000)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args(argv)
    if args.max_trees < 2:
        parser.error("--max-trees must be at least two")
    archive = Path(args.archive)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)

    ranked = []
    source_tree_count = 0
    message_counts = Counter()
    seen_tree_ids = set()
    with gzip.open(archive, "rt", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            tree = json.loads(line)
            source_tree_count += 1
            tree_id = tree.get("message_tree_id") if isinstance(tree, dict) else None
            if isinstance(tree_id, str) and tree_id:
                if tree_id in seen_tree_ids:
                    raise ValueError(f"duplicate OASST1 message_tree_id: {tree_id}")
                seen_tree_ids.add(tree_id)
            parsed = tree_document(tree)
            if parsed is None:
                continue
            tree_id, text, languages, assistant_turn_start_offsets, assistant_turn_end_offsets = parsed
            message_counts.update(languages)
            rank = hashlib.sha256(f"{args.seed}\0{tree_id}".encode("utf-8")).hexdigest()
            ranked.append((
                rank, tree_id, text, dict(languages),
                assistant_turn_start_offsets, assistant_turn_end_offsets,
            ))


    if len(ranked) < 2:
        raise SystemExit("fewer than two usable bilingual OASST1 trees")
    ranked.sort(key=lambda row: (row[0], row[1]))
    # Stratify by language at the conversation-tree level. A tree containing
    # both languages is counted in both strata but is emitted only once.
    per_language_quota = {
        "zh": args.max_trees // 2,
        "en": args.max_trees - args.max_trees // 2,
    }
    selected_by_id = {}
    for language in ("zh", "en"):
        candidates = [row for row in ranked if row[3].get(language, 0) > 0]
        added = 0
        for row in candidates:
            if added >= per_language_quota[language]:
                break
            if row[1] not in selected_by_id:
                selected_by_id[row[1]] = row
            added += 1
    # Use any remaining capacity for other eligible trees, preserving the
    # deterministic hash order. The manifest records the realized language mix.
    for row in ranked:
        if len(selected_by_id) >= args.max_trees:
            break
        selected_by_id.setdefault(row[1], row)
    selected = sorted(selected_by_id.values(), key=lambda row: (row[0], row[1]))
    documents_path = output / "documents.jsonl"
    with documents_path.open("w", encoding="utf-8", newline="\n") as target:
        for _rank, tree_id, text, _languages, assistant_turn_start_offsets, assistant_turn_end_offsets in selected:
            row = {
                "id": f"oasst1-tree:{tree_id}",
                "text": text,
                "assistant_turn_start_offsets": assistant_turn_start_offsets,
                "assistant_turn_end_offsets": assistant_turn_end_offsets,
            }
            target.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


    selected_language_counts = Counter()
    selected_tree_counts_by_language = Counter()
    for _rank, _tree_id, _text, languages, _assistant_turn_start_offsets, _assistant_turn_end_offsets in selected:
        selected_language_counts.update(languages)
        for language in ("zh", "en"):
            if languages.get(language, 0) > 0:
                selected_tree_counts_by_language[language] += 1
    manifest = {
        "schema": "adgi-oasst1-causal-pretraining-corpus-v1",
        "source": "OpenAssistant/oasst1",
        "source_revision": SOURCE_REVISION,
        "source_archive_sha256": sha256_file(archive),
        "source_tree_count": source_tree_count,
        "usable_tree_count": len(ranked),
        "selected_tree_count": len(selected),
        "selected_assistant_turn_count": sum(len(row[5]) for row in selected),
        "selected_tree_ids_sha256": hashlib.sha256(
            "\n".join(sorted(row[1] for row in selected)).encode("utf-8")
        ).hexdigest(),
        "documents_sha256": sha256_file(documents_path),
        "selected_message_counts_by_language": dict(sorted(selected_language_counts.items())),
        "selected_tree_counts_by_language": dict(sorted(selected_tree_counts_by_language.items())),
        "filters": {
            "exclude_deleted": True,
            "exclude_review_result_false": True,
            "exclude_synthetic": True,
            "exclude_positive_pii": True,
            "languages": ["en", "zh"],
            "split_unit": "whole_conversation_tree",
            "one_document_per_tree": True,
            "drop_trailing_unanswered_user_turn": True,
            "assistant_turn_eos_boundaries": True,
            "branch_policy": "longest_valid_root_to_leaf_path; sha256_tie_break",
        },
        "license_declared": "Apache-2.0",
        "training_eligibility": "INTERNAL_RESEARCH_PILOT_ONLY",
        "production_training_eligibility": "NOT_APPROVED",
        "pretraining_objective": "causal_next_token_prediction_over_retained_dialogue_with_eos_after_each_assistant_turn",
        "seed": args.seed,
        "max_trees": args.max_trees,
    }
    (output / "source-manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
