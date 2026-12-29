#!/usr/bin/env python3
"""Compare byte-BPE vocabulary sizes on a held-out dialogue JSONL split."""
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

from adgi.native_tokenizer import ByteBPETokenizer


def read_rows(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_number}: expected JSON object")
            turns = row.get("turns")
            if not isinstance(turns, list) or len(turns) < 2:
                raise ValueError(f"{path}:{line_number}: turns must contain user and assistant")
            language = row.get("language")
            if not isinstance(language, str) or not language:
                raise ValueError(f"{path}:{line_number}: missing language")
            normalized = []
            for turn in turns:
                if (not isinstance(turn, dict)
                        or turn.get("role") not in ("user", "assistant")
                        or not isinstance(turn.get("content"), str)
                        or not turn["content"].strip()):
                    raise ValueError(f"{path}:{line_number}: invalid turn role/content")
                normalized.append((turn["role"], turn["content"]))
            if any(left[0] == right[0] for left, right in zip(normalized, normalized[1:])):
                raise ValueError(f"{path}:{line_number}: roles must alternate")
            if normalized[-1][0] != "assistant" or normalized[-2][0] != "user":
                raise ValueError(f"{path}:{line_number}: final turn must be assistant reply to user")
            for key in ("id", "tree_id"):
                if not isinstance(row.get(key), str) or not row[key]:
                    raise ValueError(f"{path}:{line_number}: missing {key}")
            domain = row.get("domain", "unknown")
            if not isinstance(domain, str) or not domain:
                raise ValueError(f"{path}:{line_number}: domain must be a non-empty string when present")
            rows.append({
                "id": row["id"], "tree_id": row["tree_id"],
                "language": language, "domain": domain,
                "texts": [text for _role, text in normalized],
            })
    if not rows:
        raise ValueError(f"no usable dialogue texts in {path}")
    return rows



def validate_split_independence(train_rows: list[dict[str, Any]], eval_rows: list[dict[str, Any]]) -> None:
    """Reject duplicate examples and conversation-tree leakage across splits."""
    for split_name, rows in (("train", train_rows), ("eval", eval_rows)):
        seen_ids = set()
        for row in rows:
            example_id = row["id"]
            if example_id in seen_ids:
                raise ValueError(f"duplicate id within {split_name} split: {example_id}")
            seen_ids.add(example_id)

    train_ids = {row["id"] for row in train_rows}
    eval_ids = {row["id"] for row in eval_rows}
    shared_ids = train_ids & eval_ids
    if shared_ids:
        sample = sorted(shared_ids)[:3]
        raise ValueError(f"train/eval example id leakage: {sample}")

    train_trees = {row["tree_id"] for row in train_rows}
    eval_trees = {row["tree_id"] for row in eval_rows}
    shared_trees = train_trees & eval_trees
    if shared_trees:
        sample = sorted(shared_trees)[:3]
        raise ValueError(f"train/eval conversation tree leakage: {sample}")


def proportional_sample(rows: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
    if limit <= 0 or limit >= len(rows):
        return rows
    buckets: dict[str, list[int]] = defaultdict(list)
    for index, row in enumerate(rows):
        buckets[row["language"]].append(index)
    exact = {key: limit * len(indices) / len(rows) for key, indices in buckets.items()}
    quotas = {key: math.floor(value) for key, value in exact.items()}
    remaining = limit - sum(quotas.values())
    order = sorted(buckets, key=lambda key: (-(exact[key] - quotas[key]), len(buckets[key]), key))
    for key in order[:remaining]:
        quotas[key] += 1
    chosen = []
    for key in sorted(buckets):
        indices = buckets[key]
        quota = quotas[key]
        for slot in range(quota):
            chosen.append(indices[min(len(indices) - 1, int((slot + 0.5) * len(indices) / quota))])
    return [rows[index] for index in sorted(chosen)]


def corpus_texts(rows: list[dict[str, Any]]) -> list[str]:
    return [text for row in rows for text in row["texts"]]


def length_bucket(utf8_bytes: int) -> str:
    if utf8_bytes < 128:
        return "short"
    if utf8_bytes < 1024:
        return "medium"
    return "long"


def _summarize_totals(totals: dict[str, dict[str, int]]) -> dict[str, Any]:
    groups = {}
    for key, item in sorted(totals.items()):
        groups[key] = {
            **item,
            "tokens_per_utf8_byte": round(item["tokens"] / max(1, item["utf8_bytes"]), 6),
            "utf8_bytes_per_token": round(item["utf8_bytes"] / max(1, item["tokens"]), 4),
        }
    all_bytes = sum(x["utf8_bytes"] for x in totals.values())
    all_tokens = sum(x["tokens"] for x in totals.values())
    return {
        "groups": groups,
        "overall": {
            "examples": sum(x["examples"] for x in totals.values()),
            "texts": sum(x["texts"] for x in totals.values()),
            "utf8_bytes": all_bytes,
            "tokens": all_tokens,
            "tokens_per_utf8_byte": round(all_tokens / max(1, all_bytes), 6),
            "utf8_bytes_per_token": round(all_bytes / max(1, all_tokens), 4),
            "roundtrip_failures": sum(x["roundtrip_failures"] for x in totals.values()),
            "replacement_characters": sum(x["replacement_characters"] for x in totals.values()),
        },
    }


def evaluate(tokenizer: ByteBPETokenizer, rows: list[dict[str, Any]]) -> dict[str, Any]:
    def blank():
        return {"examples": 0, "texts": 0, "utf8_bytes": 0, "tokens": 0,
                "roundtrip_failures": 0, "replacement_characters": 0}

    language_totals = defaultdict(blank)
    strata_totals = defaultdict(blank)
    for row in rows:
        seen_language = False
        seen_strata = set()
        for text in row["texts"]:
            ids = tokenizer.encode(text, add_bos=False, add_eos=False)
            decoded = tokenizer.decode(ids)
            byte_count = len(text.encode("utf-8"))
            length = length_bucket(byte_count)
            language = row["language"]
            domain = row.get("domain", "unknown")
            language_bucket = language_totals[language]
            strata_key = f"{language}|{length}|{domain}"
            strata_bucket = strata_totals[strata_key]
            if not seen_language:
                language_bucket["examples"] += 1
                seen_language = True
            if strata_key not in seen_strata:
                strata_bucket["examples"] += 1
                seen_strata.add(strata_key)
            for bucket in (language_bucket, strata_bucket):
                bucket["texts"] += 1
                bucket["utf8_bytes"] += byte_count
                bucket["tokens"] += len(ids)
                bucket["roundtrip_failures"] += int(decoded != text)
                bucket["replacement_characters"] += decoded.count(chr(0xFFFD))

    lang = _summarize_totals(language_totals)
    strata = _summarize_totals(strata_totals)
    # A single dialogue may contribute texts to several length buckets; count
    # each source example once in the stratified corpus-level summary.
    strata["overall"]["examples"] = len(rows)
    return {
        "vocab_size": tokenizer.vocab_size,
        "evaluation": lang["groups"],
        "stratified": strata["groups"],
        "overall": lang["overall"],
        "stratified_overall": strata["overall"],
        "stratification": {
            "length_buckets_utf8_bytes": {"short": "<128", "medium": "128-1023", "long": ">=1024"},
            "domain_missing_value": "unknown",
            "group_key": "language|length_bucket|domain",
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-jsonl", required=True, type=Path)
    parser.add_argument("--eval-jsonl", required=True, type=Path)
    parser.add_argument("--vocab-sizes", nargs="+", type=int, default=[4096, 8192, 16384, 32768])
    parser.add_argument("--tokenizer-examples", type=int, default=0,
                        help="maximum training examples used for BPE; 0 uses all training examples")
    parser.add_argument("--min-frequency", type=int, default=2)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.tokenizer_examples < 0:
        parser.error("--tokenizer-examples must be zero (all examples) or a positive integer")
    if args.min_frequency < 2:
        parser.error("--min-frequency must be at least 2")

    if args.train_jsonl.resolve() == args.eval_jsonl.resolve():
        parser.error("--train-jsonl and --eval-jsonl must be different files")
    train_rows = read_rows(args.train_jsonl)
    eval_rows = read_rows(args.eval_jsonl)
    try:
        validate_split_independence(train_rows, eval_rows)
    except ValueError as exc:
        parser.error(str(exc))
    selected = proportional_sample(train_rows, args.tokenizer_examples) if args.tokenizer_examples else train_rows
    texts = corpus_texts(selected)
    reports = []
    for size in args.vocab_sizes:
        if size < ByteBPETokenizer.BASE_VOCAB_SIZE:
            parser.error(f"vocab size must be at least {ByteBPETokenizer.BASE_VOCAB_SIZE}")
        tokenizer = ByteBPETokenizer.train(
            texts, vocab_size=size, min_frequency=args.min_frequency
        )
        reports.append({
            "tokenizer_training_examples": len(selected),
            "tokenizer_training_texts": len(texts),
            **evaluate(tokenizer, eval_rows),
        })
    payload = {
        "schema": "adgi-tokenizer-heldout-evaluation-v1",
        "train_file": str(args.train_jsonl),
        "eval_file": str(args.eval_jsonl),
        "results": reports,
        "interpretation": (
            "Lower tokens_per_utf8_byte means more compact encoding. "
            "Compare languages separately. Round-trip failures must be zero. "
            "This measures tokenizer efficiency, not model language ability."
        ),
    }
    rendered = json.dumps(payload, ensure_ascii=False, indent=2)
    if args.output:
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
