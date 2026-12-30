#!/usr/bin/env python3
"""Audit whether turn-anchored windows retain the complete current user question."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import torch

from adgi.native_data import (
    TurnAnchoredDialogueDataset,
    _DIALOGUE_ROLE_HEADER_RE,
    document_ids_fingerprint,
    load_text_documents,
    ordered_document_ids_fingerprint,
    split_text_documents,
)
from adgi.native_tokenizer import ByteBPETokenizer


def _byte_spans(tokenizer, token_ids):
    spans = []
    cursor = 0
    for token_id in token_ids:
        piece = tokenizer._pieces[token_id] if token_id >= 4 else b""
        end = cursor + len(piece)
        spans.append((cursor, end))
        cursor = end
    return spans


def _overlapping_indices(spans, start, end):
    return [
        index for index, (token_start, token_end) in enumerate(spans)
        if token_end > start and token_start < end
    ]


def _bucket(length):
    if length <= 32:
        return "1-32"
    if length <= 64:
        return "33-64"
    if length <= 127:
        return "65-127"
    if length <= 255:
        return "128-255"
    return "256+"


def audit_turn_anchored_question_visibility(
    documents, tokenizer, *, max_seq_len, question_context_tokens,
    answer_history_tokens,
):
    """Measure question visibility using the exact turn-anchored dataset policy."""
    dataset = TurnAnchoredDialogueDataset(
        documents,
        tokenizer=tokenizer,
        max_seq_len=max_seq_len,
        question_context_tokens=question_context_tokens,
        answer_history_tokens=answer_history_tokens,
    )
    target_counts = defaultdict(int)
    window_counts = Counter()
    for index, (document_id, turn_index) in enumerate(
        zip(dataset.document_ids, dataset.turn_indices)
    ):
        key = (document_id, turn_index)
        target_counts[key] += dataset.target_token_counts[index]
        window_counts[key] += 1

    totals = Counter()
    by_question = defaultdict(Counter)
    by_answer = defaultdict(Counter)
    turn_count = 0

    for document in documents:
        if not document.assistant_turn_end_offsets:
            raise ValueError(
                f"turn-anchored audit requires assistant turn offsets: {document.document_id}"
            )
        conversation_prefix_ids = [tokenizer.BOS]
        previous_end = 0
        for turn_index, turn_end in enumerate(document.assistant_turn_end_offsets):
            segment_text = document.text[previous_end:turn_end]
            markers = list(_DIALOGUE_ROLE_HEADER_RE.finditer(segment_text))
            if document.assistant_turn_start_offsets:
                if len(document.assistant_turn_start_offsets) != len(document.assistant_turn_end_offsets):
                    raise ValueError("assistant turn start/end offset counts differ")
                assistant_start = document.assistant_turn_start_offsets[turn_index] - previous_end
                user_marker = next(
                    (marker for marker in markers
                     if marker.group(1) == "User" and marker.start() < assistant_start),
                    None,
                )
                assistant_marker = next(
                    (marker for marker in markers
                     if marker.group(1) == "Assistant" and marker.start() >= assistant_start),
                    None,
                )
            else:
                user_marker = next(
                    (marker for marker in markers if marker.group(1) == "User"), None
                )
                assistant_marker = next(
                    (marker for marker in markers
                     if marker.group(1) == "Assistant" and user_marker is not None
                     and marker.start() > user_marker.start()),
                    None,
                )
            if user_marker is None or assistant_marker is None:
                raise ValueError(
                    f"turn {turn_index} in {document.document_id} lacks a User/Assistant pair"
                )

            prefix_segment_ids = tokenizer.encode(
                segment_text[:assistant_marker.end()],
                add_bos=False, add_eos=False,
            )
            prefix_len = len(conversation_prefix_ids)
            complete_prefix_len = prefix_len + len(prefix_segment_ids)
            context_start = max(0, complete_prefix_len - question_context_tokens)

            question_text = segment_text[user_marker.end():assistant_marker.start()]
            leading = len(question_text) - len(question_text.lstrip())
            trailing = len(question_text.rstrip())
            question_start = user_marker.end() + leading
            question_end = question_start + max(0, trailing - leading)
            question_start_byte = len(segment_text[:question_start].encode("utf-8"))
            question_end_byte = len(segment_text[:question_end].encode("utf-8"))
            spans = _byte_spans(tokenizer, prefix_segment_ids)
            question_indices = _overlapping_indices(
                spans, question_start_byte, question_end_byte
            )
            question_global_indices = [prefix_len + item for item in question_indices]
            visible_question_tokens = sum(
                item >= context_start for item in question_global_indices
            )
            question_token_count = len(question_indices)
            question_fraction = (
                visible_question_tokens / question_token_count
                if question_token_count else 0.0
            )

            marker_start_byte = len(segment_text[:user_marker.start()].encode("utf-8"))
            marker_end_byte = len(segment_text[:user_marker.end()].encode("utf-8"))
            marker_indices = _overlapping_indices(
                spans, marker_start_byte, marker_end_byte
            )
            marker_visible = bool(marker_indices) and (
                prefix_len + marker_indices[-1] >= context_start
            )

            answer_text = segment_text[assistant_marker.end():]
            answer_separator = ""
            if answer_text.startswith("\r\n"):
                answer_separator, answer_text = "\r\n", answer_text[2:]
            elif answer_text.startswith("\n"):
                answer_separator, answer_text = "\n", answer_text[1:]
            answer_ids = tokenizer.encode(
                answer_text, add_bos=False, add_eos=False
            ) + [tokenizer.EOS]
            key = (document.document_id, turn_index)
            answer_targets = target_counts[key]
            windows = window_counts[key]
            if answer_targets != len(answer_ids):
                raise AssertionError(
                    f"dataset target count mismatch for {document.document_id} turn {turn_index}: "
                    f"{answer_targets} != {len(answer_ids)}"
                )

            question_bucket = _bucket(question_token_count)
            answer_bucket = _bucket(answer_targets)
            for bucket, group in (
                (question_bucket, by_question),
                (answer_bucket, by_answer),
            ):
                row = group[bucket]
                row["turns"] += 1
                row["answer_target_tokens"] += answer_targets
                row["question_visibility_fraction_sum"] += question_fraction * answer_targets
                row["targets_with_any_question_visible"] += int(visible_question_tokens > 0) * answer_targets
                row["targets_with_full_question_visible"] += int(
                    visible_question_tokens == question_token_count
                ) * answer_targets
                row["targets_with_user_marker_visible"] += int(marker_visible) * answer_targets

            totals["assistant_turns"] += 1
            totals["answer_target_tokens"] += answer_targets
            totals["windows"] += windows
            totals["question_visibility_fraction_sum"] += question_fraction * answer_targets
            totals["targets_with_any_question_visible"] += int(visible_question_tokens > 0) * answer_targets
            totals["targets_with_full_question_visible"] += int(
                visible_question_tokens == question_token_count
            ) * answer_targets
            totals["targets_with_user_marker_visible"] += int(marker_visible) * answer_targets
            totals["question_tokens"] += question_token_count
            turn_count += 1

            conversation_prefix_ids.extend(prefix_segment_ids)
            if answer_separator:
                conversation_prefix_ids.extend(
                    tokenizer.encode(answer_separator, add_bos=False, add_eos=False)
                )
            conversation_prefix_ids.extend(answer_ids[:-1])
            conversation_prefix_ids.append(tokenizer.EOS)
            previous_end = turn_end

    def summarize(grouped):
        result = {}
        for bucket, row in sorted(grouped.items()):
            denominator = row["answer_target_tokens"]
            result[bucket] = {
                "turns": row["turns"],
                "answer_target_tokens": denominator,
                "mean_question_content_visible_fraction": (
                    row["question_visibility_fraction_sum"] / denominator
                ),
                "targets_with_any_question_visible_fraction": (
                    row["targets_with_any_question_visible"] / denominator
                ),
                "targets_with_full_question_visible_fraction": (
                    row["targets_with_full_question_visible"] / denominator
                ),
                "targets_with_user_marker_visible_fraction": (
                    row["targets_with_user_marker_visible"] / denominator
                ),
            }
        return result

    denominator = totals["answer_target_tokens"]
    return {
        "schema": "adgi-turn-anchored-question-visibility-audit-v1",
        "max_seq_len": max_seq_len,
        "question_context_tokens": question_context_tokens,
        "answer_history_tokens": answer_history_tokens,
        "documents": len(documents),
        "assistant_turns": turn_count,
        "windows": totals["windows"],
        "answer_target_tokens": denominator,
        "matching_user_marker_visible_fraction": (
            totals["targets_with_user_marker_visible"] / denominator
        ),
        "mean_question_content_visible_fraction": (
            totals["question_visibility_fraction_sum"] / denominator
        ),
        "targets_with_any_question_visible_fraction": (
            totals["targets_with_any_question_visible"] / denominator
        ),
        "targets_with_full_question_visible_fraction": (
            totals["targets_with_full_question_visible"] / denominator
        ),
        "by_question_length": summarize(by_question),
        "by_answer_length": summarize(by_answer),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--documents", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--max-seq-len", required=True, type=int)
    parser.add_argument("--question-context-tokens", required=True, type=int)
    parser.add_argument("--answer-history-tokens", type=int, default=16)
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--all-documents", action="store_true")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    tokenizer = ByteBPETokenizer.from_metadata(checkpoint["tokenizer_metadata"])
    loaded = load_text_documents(args.documents)
    if args.all_documents:
        train_documents = loaded
        validation_documents = []
    else:
        train_documents, validation_documents = split_text_documents(
            loaded, validation_fraction=args.validation_fraction, seed=args.seed
        )
    report = audit_turn_anchored_question_visibility(
        train_documents,
        tokenizer,
        max_seq_len=args.max_seq_len,
        question_context_tokens=args.question_context_tokens,
        answer_history_tokens=args.answer_history_tokens,
    )
    report["split"] = {
        "split_applied": not args.all_documents,
        "seed": None if args.all_documents else args.seed,
        "validation_fraction": None if args.all_documents else args.validation_fraction,
        "source_document_count": len(loaded),
        "audited_training_document_count": len(train_documents),
        "validation_document_count": len(validation_documents),
        "train_document_ids_sha256": document_ids_fingerprint(train_documents),
        "train_document_order_sha256": ordered_document_ids_fingerprint(train_documents),
        "validation_document_ids_sha256": document_ids_fingerprint(validation_documents),
        "validation_document_order_sha256": ordered_document_ids_fingerprint(validation_documents),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
