#!/usr/bin/env python3
"""Measure real OASST1 dialogue/window/token exposure without training a model."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch

from adgi.dialogue_windows import build_pair_aware_answer_windows
from adgi.dialogue_weight_audit import audit_dialogue_window_exposure
from adgi.native_data import (
    document_ids_fingerprint,
    load_text_documents,
    ordered_document_ids_fingerprint,
    split_text_documents,
)
from adgi.native_tokenizer import ByteBPETokenizer
from scripts.audit_oasst1_prompt_replay_windows import (
    _authoritative_message_turns,
)


def _percentile(values: list[int], fraction: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return 0.0
    position = (len(ordered) - 1) * fraction
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return float(ordered[lower])
    return ordered[lower] * (upper - position) + ordered[upper] * (position - lower)


def _gini(values: list[int]) -> float:
    if not values or sum(values) == 0:
        return 0.0
    ordered = sorted(values)
    count = len(ordered)
    weighted = sum((index + 1) * value for index, value in enumerate(ordered))
    return (2.0 * weighted) / (count * sum(ordered)) - (count + 1) / count


def _distribution(rows: list[dict], key: str) -> dict:
    values = [int(row[key]) for row in rows]
    total = sum(values)
    ranked = sorted(rows, key=lambda row: int(row[key]), reverse=True)
    top_count = max(1, math.ceil(len(rows) * 0.1)) if rows else 0
    top_rows = ranked[:top_count]
    return {
        "total": total,
        "min": min(values) if values else 0,
        "p50": _percentile(values, 0.50),
        "p90": _percentile(values, 0.90),
        "p95": _percentile(values, 0.95),
        "p99": _percentile(values, 0.99),
        "max": max(values) if values else 0,
        "mean": total / len(values) if values else 0.0,
        "gini": _gini(values),
        "top_decile_dialogue_count": top_count,
        "top_decile_share": sum(int(row[key]) for row in top_rows) / total if total else 0.0,
        "top_1_percent_share": (
            sum(int(row[key]) for row in ranked[:max(1, math.ceil(len(rows) * 0.01))]) / total
            if total else 0.0
        ),
    }


def audit(
    documents_path: Path,
    checkpoint_path: Path,
    *,
    max_seq_len: int = 1024,
    history_cap: int = 256,
    continuation_context_cap: int = 128,
    validation_fraction: float = 0.1,
    seed: int = 17,
) -> dict:
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    metadata = payload.get("tokenizer_metadata")
    if not isinstance(metadata, dict):
        raise ValueError("checkpoint lacks tokenizer_metadata")
    tokenizer = ByteBPETokenizer.from_metadata(metadata)

    loaded = load_text_documents(documents_path)
    train_docs, validation_docs = split_text_documents(
        loaded, validation_fraction=validation_fraction, seed=seed
    )
    span_records = {}
    with documents_path.open("r", encoding="utf-8") as source:
        for line_number, line in enumerate(source, 1):
            if not line.strip():
                continue
            record = json.loads(line)
            document_id = record.get("id")
            spans = record.get("message_spans")
            if not isinstance(document_id, str) or not isinstance(spans, list):
                raise ValueError(f"line {line_number}: missing document id/message_spans")
            if document_id in span_records:
                raise ValueError(f"duplicate document id: {document_id}")
            span_records[document_id] = (record, spans)

    all_windows = []
    source_turns = 0
    source_answer_body_tokens = 0
    docs_without_pairs = 0
    for document in train_docs:
        pair = span_records.get(document.document_id)
        if pair is None:
            raise ValueError(f"{document.document_id}: authoritative spans missing")
        record, message_spans = pair
        turns = _authoritative_message_turns(
            document.text, message_spans, list(document.assistant_turn_end_offsets)
        )
        token_turns = []
        for user_span, assistant_span in turns:
            user_text = document.text[user_span["body_start"]:user_span["body_end"]]
            assistant_text = document.text[assistant_span["body_start"]:assistant_span["body_end"]]
            user_ids = tokenizer.encode(user_text, add_bos=False, add_eos=False)
            assistant_ids = tokenizer.encode(assistant_text, add_bos=False, add_eos=False)
            if not user_ids or not assistant_ids:
                continue
            token_turns.append({"user_ids": user_ids, "assistant_ids": assistant_ids})
            source_answer_body_tokens += len(assistant_ids)
        if not token_turns:
            docs_without_pairs += 1
            continue
        source_turns += len(token_turns)
        windows = build_pair_aware_answer_windows(
            token_turns,
            bos_token_id=tokenizer.BOS,
            eos_token_id=tokenizer.EOS,
            user_header_ids=tokenizer.encode("User:\n", add_bos=False),
            assistant_header_ids=tokenizer.encode("Assistant:\n", add_bos=False),
            max_seq_len=max_seq_len,
            history_cap=history_cap,
            allocation="balanced",
            continuation_context_cap=continuation_context_cap,
            dialogue_id=document.document_id,
        )
        all_windows.extend(windows)

    exposure = audit_dialogue_window_exposure(all_windows)
    dialogue_rows = exposure["dialogues"]
    unique_turns = {}
    for window in all_windows:
        key = (window["dialogue_id"][0], window["turn_index"][0])
        unique_turns.setdefault(key, {
            "original": window["user_tokens_original"][0],
            "retained": window["user_tokens_retained"][0],
            "truncated": window["user_truncated"][0],
        })
    truncated_turns = [item for item in unique_turns.values() if item["truncated"]]
    window_counts = [row["windows"] for row in dialogue_rows]
    target_counts = [row["target_tokens"] for row in dialogue_rows]
    total_windows = exposure["window_count"]
    total_targets = exposure["supervised_target_tokens"]
    uniform_dialogue_rows = sorted(dialogue_rows, key=lambda row: row["dialogue_id"])
    manifest_path = documents_path.parent / "source-manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {}
    summary = {
        "schema": "adgi-oasst1-dialogue-exposure-audit-v1",
        "source": {
            "documents_path": str(documents_path),
            "source_document_count": len(loaded),
            "train_document_count": len(train_docs),
            "validation_document_count": len(validation_docs),
            "train_document_ids_sha256": document_ids_fingerprint(train_docs),
            "train_document_order_sha256": ordered_document_ids_fingerprint(train_docs),
            "validation_document_ids_sha256": document_ids_fingerprint(validation_docs),
            "validation_document_order_sha256": ordered_document_ids_fingerprint(validation_docs),
            "tokenizer_vocab_size": tokenizer.vocab_size,
            "tokenizer_id": metadata.get("tokenizer"),
        },
        "window_policy": {
            "name": "pair-aware-balanced",
            "max_seq_len": max_seq_len,
            "history_cap": history_cap,
            "continuation_context_cap": continuation_context_cap,
            "tokenization_note": (
                "Each authoritative message body is tokenized independently; role headers are "
                "tokenized separately. Counts are therefore exact for this builder input, but "
                "may differ slightly from BPE tokenization across the original full serialized text."
            ),
        },
        "corpus_counts": {
            "dialogues_with_windows": len(dialogue_rows),
            "dialogues_without_nonempty_pairs": docs_without_pairs,
            "assistant_turns": source_turns,
            "assistant_answer_body_tokens_before_final_eos": source_answer_body_tokens,
            "windows": total_windows,
            "supervised_target_tokens_including_one_final_eos_per_answer": total_targets,
            "user_question_truncation": {
                "assistant_turns_with_user_question": len(unique_turns),
                "truncated_user_questions": len(truncated_turns),
                "truncated_user_question_fraction": len(truncated_turns) / len(unique_turns) if unique_turns else 0.0,
                "original_user_tokens_in_truncated_questions": sum(item["original"] for item in truncated_turns),
                "retained_user_tokens_in_truncated_questions": sum(item["retained"] for item in truncated_turns),
                "truncation_policy": "keep most recent suffix; explicit per-window metadata retained",
            },
        },
        "window_count_distribution_per_dialogue": _distribution(dialogue_rows, "windows"),
        "supervised_target_token_distribution_per_dialogue": _distribution(dialogue_rows, "target_tokens"),
        "sampling_policy_comparison": {
            "uniform_window_once_per_epoch": {
                "description": "Every generated window appears once; dialogue exposure share is proportional to its window count.",
                "dialogue_shares": [
                    {"dialogue_id": row["dialogue_id"], "share": row["window_sampling_share"]}
                    for row in uniform_dialogue_rows
                ],
            },
            "target_token_weighted": {
                "description": "Exposure share proportional to the number of supervised targets.",
                "dialogue_shares": [
                    {"dialogue_id": row["dialogue_id"], "share": row["target_token_share"]}
                    for row in uniform_dialogue_rows
                ],
            },
            "equal_dialogue_counterfactual": {
                "description": "Each dialogue receives equal total sampling mass, independent of its length.",
                "dialogue_shares": [
                    {"dialogue_id": row["dialogue_id"], "share": row["equal_dialogue_share"]}
                    for row in uniform_dialogue_rows
                ],
            },
        },
        "concentration": {
            "max_to_min_window_share_ratio": exposure["max_to_min_window_share_ratio"],
            "max_to_min_target_token_share_ratio": exposure["max_to_min_target_token_share_ratio"],
            "effective_dialogue_count_under_target_token_shares": exposure["target_token_effective_dialogue_count"],
            "effective_dialogue_count_under_equal_dialogue_shares": exposure["equal_dialogue_effective_count"],
            "window_count_gini": _gini(window_counts),
            "target_token_count_gini": _gini(target_counts),
        },
        "training_interpretation": (
            "These are per-epoch exposure shares if every generated window is consumed once. "
            "The native trainer normalizes gradients by supervised target tokens within each "
            "gradient-accumulation update; optimizer-step boundaries, batch composition, shuffling, "
            "and optimizer dynamics mean these shares are not a complete prediction of parameter influence. "
            "Equal-dialogue weighting is counterfactual and is not enabled."
        ),
        "eligibility": {
            "training_eligibility": manifest.get("training_eligibility", "see source-manifest.json"),
            "production_training_eligibility": "NOT_APPROVED",
            "training_started": False,
        },
    }
    return summary


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--documents", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--max-seq-len", type=int, default=1024)
    parser.add_argument("--history-cap", type=int, default=256)
    parser.add_argument("--continuation-context-cap", type=int, default=128)
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    result = audit(
        args.documents, args.checkpoint,
        max_seq_len=args.max_seq_len,
        history_cap=args.history_cap,
        continuation_context_cap=args.continuation_context_cap,
        validation_fraction=args.validation_fraction,
        seed=args.seed,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
