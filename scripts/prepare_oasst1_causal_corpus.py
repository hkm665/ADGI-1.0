#!/usr/bin/env python3
"""Prepare a tree-isolated OASST1 text corpus for a causal-LM research pilot.

This emits bounded, separate root-to-leaf path documents. The downstream
group-aware splitter keeps sibling paths from one tree on the same split side.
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


def tree_documents(tree: dict, *, max_paths: int = 4) -> list[tuple[str, str, str, Counter, tuple[str, ...]]]:
    """Return bounded, deterministic, contiguous root-to-leaf paths."""
    if isinstance(max_paths, bool) or not isinstance(max_paths, int) or max_paths < 1:
        raise ValueError("max_paths must be a positive integer")
    if not isinstance(tree, dict):
        raise ValueError("OASST1 tree record must be an object")
    tree_id, root = tree.get("message_tree_id"), tree.get("prompt")
    if not isinstance(tree_id, str) or not tree_id or not isinstance(root, dict):
        return []
    paths = []
    def walk(node, ancestors, prefix):
        if len(paths) >= max_paths:
            return
        if (not usable(node) or node.get("role") not in ("prompter", "assistant")
                or node.get("lang") not in ("en", "zh")):
            return
        message_id = node.get("message_id")
        if isinstance(message_id, str) and message_id:
            if message_id in ancestors:
                raise ValueError(f"cycle detected in tree {tree_id}")
            ancestors = ancestors | {message_id}
        replies = node.get("replies", [])
        if replies is None:
            replies = []
        if not isinstance(replies, list):
            raise ValueError(f"tree {tree_id} has a non-list replies field")
        children = []
        for index, child in enumerate(replies):
            if not isinstance(child, dict):
                raise ValueError(f"tree {tree_id} has a non-object reply at index {index}")
            if (usable(child) and child.get("role") in ("prompter", "assistant")
                    and child.get("lang") in ("en", "zh")):
                key = str(child.get("message_id", index))
                rank = hashlib.sha256(f"{tree_id}\0{key}".encode("utf-8")).hexdigest()
                children.append((rank, child))
        if not children:
            paths.append(prefix + [node])
            return
        before = len(paths)
        for _rank, child in sorted(children, key=lambda item: item[0]):
            if len(paths) >= max_paths:
                break
            walk(child, ancestors, prefix + [node])
        if len(paths) == before:
            paths.append(prefix + [node])
    walk(root, set(), [])
    result = []
    for path in paths:
        messages, languages, ids, signatures = [], Counter(), [], []
        for position, item in enumerate(path):
            message_id = item.get("message_id")
            if not isinstance(message_id, str) or not message_id:
                fallback = json.dumps(
                    {"position": position, "role": item["role"], "lang": item["lang"],
                     "text": item["text"].strip()},
                    ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                )
                message_id = "missing:" + hashlib.sha256(fallback.encode("utf-8")).hexdigest()
            ids.append(message_id)
            lang = item["lang"]
            role = "User" if item["role"] == "prompter" else "Assistant"
            messages.append(f"{role}:\n{item['text'].strip()}")
            signatures.append(role + ": " + " ".join(item["text"].split()).casefold())
            languages[lang] += 1
        path_id = hashlib.sha256("\0".join(ids).encode("utf-8")).hexdigest()[:16]
        result.append((tree_id, path_id, "\n\n".join(messages), languages, tuple(signatures)))
    return result


def tree_document(tree: dict) -> tuple[str, str, Counter] | None:
    """Backward-compatible first-path view."""
    paths = tree_documents(tree, max_paths=1)
    return (paths[0][0], paths[0][2], paths[0][3]) if paths else None


def message_reuse_stats(paths) -> dict:
    """Measure exact normalized source-message reuse across retained paths."""
    occurrences = Counter(
        signature for path in paths for signature in path
        if isinstance(signature, str) and signature
    )
    total = sum(occurrences.values())
    unique = len(occurrences)
    reused = total - unique
    return {
        "message_occurrences": total,
        "unique_normalized_messages": unique,
        "reused_message_occurrences": reused,
        "max_occurrences_of_one_message": max(occurrences.values(), default=0),
        "reuse_ratio": (reused / total) if total else 0.0,
    }

def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--max-trees", type=int, default=3000)
    parser.add_argument("--max-paths-per-tree", type=int, default=4)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args(argv)
    if args.max_trees < 2:
        parser.error("--max-trees must be at least two")
    if args.max_paths_per_tree < 1:
        parser.error("--max-paths-per-tree must be at least one")
    archive, output = Path(args.archive), Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    trees, source_tree_count, seen_tree_ids = {}, 0, set()
    with gzip.open(archive, "rt", encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            tree = json.loads(line)
            source_tree_count += 1
            tree_id = tree.get("message_tree_id") if isinstance(tree, dict) else None
            if isinstance(tree_id, str) and tree_id:
                if tree_id in seen_tree_ids:
                    raise ValueError(f"duplicate OASST1 message_tree_id: {tree_id}")
                seen_tree_ids.add(tree_id)
                paths = tree_documents(tree, max_paths=args.max_paths_per_tree)
                if paths:
                    trees[tree_id] = paths
    if len(trees) < 2:
        raise SystemExit("fewer than two usable OASST1 conversation trees")
    tree_languages = {tid: Counter({lang: sum(p[3].get(lang, 0) for p in paths)
                                    for lang in ("en", "zh")})
                      for tid, paths in trees.items()}
    ranked_ids = sorted(trees, key=lambda tid: (
        hashlib.sha256(f"{args.seed}\0{tid}".encode("utf-8")).hexdigest(), tid))
    quotas = {"zh": args.max_trees // 2, "en": args.max_trees - args.max_trees // 2}
    selected_ids = set()
    for lang in ("zh", "en"):
        added = 0
        for tid in ranked_ids:
            if added >= quotas[lang]:
                break
            if tree_languages[tid][lang] > 0:
                selected_ids.add(tid)
                added += 1
    for tid in ranked_ids:
        if len(selected_ids) >= args.max_trees:
            break
        selected_ids.add(tid)
    selected_ids = [tid for tid in ranked_ids if tid in selected_ids]
    documents_path = output / "documents.jsonl"
    message_counts, tree_counts, retained_paths = Counter(), Counter(), 0
    selected_message_signatures = [path[4] for tid in selected_ids for path in trees[tid]]
    message_reuse = message_reuse_stats(selected_message_signatures)
    with documents_path.open("w", encoding="utf-8", newline="\n") as target:
        for tid in selected_ids:
            for _tree, path_id, text, languages, _message_signatures in trees[tid]:
                target.write(json.dumps({
                    "id": f"oasst1-path:{tid}:{path_id}",
                    "group_id": f"oasst1-tree:{tid}",
                    "tree_id": tid, "path_id": path_id, "text": text,
                }, ensure_ascii=False, separators=(",", ":")) + "\n")
                message_counts.update(languages)
                retained_paths += 1
            for lang in ("en", "zh"):
                if tree_languages[tid][lang] > 0:
                    tree_counts[lang] += 1
    manifest = {
        "schema": "adgi-oasst1-causal-pretraining-corpus-v2",
        "source": "OpenAssistant/oasst1", "source_revision": SOURCE_REVISION,
        "source_archive_sha256": sha256_file(archive),
        "source_tree_count": source_tree_count, "usable_tree_count": len(trees),
        "selected_tree_count": len(selected_ids), "selected_path_count": retained_paths,
        "selected_tree_ids_sha256": hashlib.sha256(
            "\n".join(sorted(selected_ids)).encode("utf-8")).hexdigest(),
        "documents_sha256": sha256_file(documents_path),
        "selected_path_message_counts_by_language": dict(sorted(message_counts.items())),
        "selected_path_message_reuse": message_reuse,
        "selected_tree_counts_by_language": dict(sorted(tree_counts.items())),
        "filters": {
            "exclude_deleted": True, "exclude_review_result_false": True,
            "exclude_synthetic": True, "exclude_positive_pii": True,
            "languages": ["en", "zh"], "split_unit": "whole_conversation_tree",
            "sample_unit": "contiguous_root_to_leaf_path",
            "max_paths_per_tree": args.max_paths_per_tree,
            "branch_selection": "deterministic_sha256_child_order",
        },
        "license_declared": "Apache-2.0",
        "training_eligibility": "INTERNAL_RESEARCH_PILOT_ONLY",
        "production_training_eligibility": "NOT_APPROVED",
        "pretraining_objective": "causal_next_token_prediction_over_all_retained_message_text",
        "seed": args.seed, "max_trees": args.max_trees,
    }
    (output / "source-manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
