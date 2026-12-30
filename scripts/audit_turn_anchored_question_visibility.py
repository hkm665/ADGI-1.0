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



def _fast_encode(tokenizer, text, *, add_bos=True, add_eos=False):
    """Heap-based equivalent of ByteBPETokenizer.encode for corpus-scale audits."""
    tokens = [byte + 4 for byte in text.encode("utf-8")]
    size = len(tokens)
    if size:
        previous = [index - 1 for index in range(size)]
        following = [index + 1 for index in range(size)]
        following[-1] = -1
        alive = [True] * size
        heap = []
        ranks = tokenizer._merge_rank
        import heapq
        for index in range(size - 1):
            rank = ranks.get((tokens[index], tokens[index + 1]))
            if rank is not None:
                heapq.heappush(heap, (rank, index, tokens[index], tokens[index + 1]))
        while heap:
            rank, left, expected_left, expected_right = heapq.heappop(heap)
            right = following[left]
            if (
                not alive[left] or right < 0 or not alive[right]
                or tokens[left] != expected_left or tokens[right] != expected_right
                or ranks.get((tokens[left], tokens[right])) != rank
            ):
                continue
            tokens[left] = tokenizer.BASE_VOCAB_SIZE + rank
            alive[right] = False
            after = following[right]
            following[left] = after
            if after >= 0:
                previous[after] = left
            before = previous[left]
            if before >= 0:
                pair_rank = ranks.get((tokens[before], tokens[left]))
                if pair_rank is not None:
                    heapq.heappush(
                        heap, (pair_rank, before, tokens[before], tokens[left])
                    )
            if after >= 0:
                pair_rank = ranks.get((tokens[left], tokens[after]))
                if pair_rank is not None:
                    heapq.heappush(
                        heap, (pair_rank, left, tokens[left], tokens[after])
                    )
        encoded = []
        index = 0
        while index >= 0:
            encoded.append(tokens[index])
            index = following[index]
    else:
        encoded = []
    if add_bos:
        encoded.insert(0, tokenizer.BOS)
    if add_eos:
        encoded.append(tokenizer.EOS)
    return encoded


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
    answer_history_tokens, question_truncation_strategy="suffix",
):
    """Measure question visibility using the exact turn-anchored dataset policy."""
    # The reference BPE encoder scans every merge rank across the full sequence.
    # Use the rank/position heap implementation from the regular window audit;
    # it preserves merge order while avoiding a costly full-corpus quadratic pass.
    tokenizer.encode = lambda text, *, add_bos=True, add_eos=False: _fast_encode(
        tokenizer, text, add_bos=add_bos, add_eos=add_eos
    )
    dataset = TurnAnchoredDialogueDataset(
        documents,
        tokenizer=tokenizer,
        max_seq_len=max_seq_len,
        question_context_tokens=question_context_tokens,
        answer_history_tokens=answer_history_tokens,
        question_truncation_strategy=question_truncation_strategy,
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
            if question_truncation_strategy == "head_tail" and len(prefix_segment_ids) > question_context_tokens:
                truncation_marker = tokenizer.encode(
                    "\\n[...question truncated...]\\n",
                    add_bos=False, add_eos=False,
                )
                remaining = question_context_tokens - len(truncation_marker)
                head_count = (remaining + 1) // 2
                tail_count = remaining - head_count
                visible_prefix_indices = set(range(head_count))
                if tail_count:
                    visible_prefix_indices.update(
                        range(len(prefix_segment_ids) - tail_count, len(prefix_segment_ids))
                    )
            elif question_truncation_strategy == "head_tail":
                visible_prefix_indices = set(range(len(prefix_segment_ids)))
            else:
                visible_prefix_indices = {
                    index for index in range(len(prefix_segment_ids))
                    if prefix_len + index >= context_start
                }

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
                item in visible_prefix_indices for item in question_indices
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
            marker_visible = bool(marker_indices) and any(
                item in visible_prefix_indices for item in marker_indices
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
        "question_truncation_strategy": question_truncation_strategy,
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
    parser.add_argument(
        "--question-truncation-strategy",
        choices=("suffix", "head_tail"),
        default="suffix",
    )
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
        question_truncation_strategy=args.question_truncation_strategy,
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
