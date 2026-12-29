#!/usr/bin/env python3
"""Audit role and EOS coverage in the exact causal token windows used for training."""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

import torch

from adgi.native_tokenizer import ByteBPETokenizer

ROLE_RE = re.compile(r"(?m)^(User|Assistant):\\s*$")


def audit(documents_path: Path, checkpoint_path: Path, max_seq_len: int) -> dict:
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    metadata = payload.get("tokenizer_metadata")
    if not isinstance(metadata, dict):
        raise ValueError("checkpoint lacks tokenizer_metadata")
    tokenizer = ByteBPETokenizer.from_metadata(metadata)
    documents = []
    with documents_path.open(encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict) or not isinstance(row.get("text"), str):
                raise ValueError(f"invalid document row at line {line_no}")
            documents.append((str(row.get("id", line_no)), row["text"]))

    totals = Counter()
    by_role = Counter()
    window_examples = []
    for doc_id, text in documents:
        ids = tokenizer.encode(text, add_bos=True, add_eos=True)
        starts = list(range(0, max(0, len(ids) - 1), max_seq_len - 1))
        for start in starts:
            block = ids[start:start + max_seq_len]
            if len(block) < 2:
                continue
            decoded = tokenizer.decode(block[1:], errors="replace")
            roles = ROLE_RE.findall(decoded)
            has_user = "User" in roles
            has_assistant = "Assistant" in roles
            has_eos = tokenizer.EOS in block[1:]
            totals["windows"] += 1
            totals["target_tokens"] += len(block) - 1
            totals["windows_with_user_marker"] += int(has_user)
            totals["windows_with_assistant_marker"] += int(has_assistant)
            totals["windows_with_both_role_markers"] += int(has_user and has_assistant)
            totals["windows_with_assistant_without_user_marker"] += int(has_assistant and not has_user)
            totals["windows_with_eos_target"] += int(has_eos)
            totals["eos_targets"] += sum(token == tokenizer.EOS for token in block[1:])
            by_role["user_markers"] += roles.count("User")
            by_role["assistant_markers"] += roles.count("Assistant")
            if len(window_examples) < 20 and has_assistant and not has_user:
                window_examples.append({
                    "document_id": doc_id,
                    "token_start": start,
                    "target_tokens": len(block) - 1,
                    "decoded_target_preview": decoded[:500],
                })
    if not documents or not totals["windows"]:
        raise ValueError("no usable training windows found")
    return {
        "schema": "adgi-oasst1-window-role-eos-audit-v1",
        "documents": len(documents),
        "max_seq_len": max_seq_len,
        "tokenizer_vocab_size": tokenizer.vocab_size,
        "counts": dict(totals),
        "rates": {
            key.replace("windows_", ""): value / totals["windows"]
            for key, value in totals.items()
            if key.startswith("windows_with_")
        },
        "role_marker_counts_in_target_text": dict(by_role),
        "assistant_without_user_examples": window_examples,
        "interpretation_limit": (
            "Marker presence is a window-level diagnostic, not proof that a user marker "
            "is the semantically corresponding question for every assistant target. "
            "EOS counts are document EOS targets, not assistant-turn EOS targets."
        ),
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--documents", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--max-seq-len", type=int, default=128)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    if args.max_seq_len < 2:
        parser.error("--max-seq-len must be at least 2")
    report = audit(args.documents, args.checkpoint, args.max_seq_len)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
