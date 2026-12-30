#!/usr/bin/env python3
"""Audit role and EOS coverage in the exact causal token windows used for training."""
from __future__ import annotations

import argparse
from bisect import bisect_left
import heapq
import json
import re
from collections import Counter
from pathlib import Path

import torch

from adgi.native_tokenizer import ByteBPETokenizer
from adgi.native_data import (
    document_ids_fingerprint, load_text_documents, ordered_document_ids_fingerprint,
    split_text_documents,
)

ROLE_RE = re.compile(r"(?m)^(User|Assistant):[ \t]*")


def _encode_fast(tokenizer: ByteBPETokenizer, text: str, *, add_bos: bool = True, add_eos: bool = True) -> list[int]:
    """Encode with a rank/position heap, preserving the reference encoder's merge order.

    The reference encoder scans the entire sequence once per merge rank. This
    implementation schedules only adjacent pairs that exist in the merge table.
    Heap ordering by (rank, original_position) preserves rank priority and the
    reference encoder's left-to-right handling of overlapping occurrences.
    """
    if not isinstance(text, str):
        raise TypeError("text must be str")
    tokens = [byte + 4 for byte in text.encode("utf-8")]
    size = len(tokens)
    if size:
        previous = [index - 1 for index in range(size)]
        following = [index + 1 for index in range(size)]
        following[-1] = -1
        alive = [True] * size
        heap = []
        ranks = tokenizer._merge_rank
        for index in range(size - 1):
            rank = ranks.get((tokens[index], tokens[index + 1]))
            if rank is not None:
                heapq.heappush(heap, (rank, index, tokens[index], tokens[index + 1]))
        while heap:
            rank, left, expected_left, expected_right = heapq.heappop(heap)
            right = following[left]
            if (not alive[left] or right < 0 or not alive[right]
                    or tokens[left] != expected_left or tokens[right] != expected_right
                    or ranks.get((tokens[left], tokens[right])) != rank):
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
                    heapq.heappush(heap, (pair_rank, before, tokens[before], tokens[left]))
            if after >= 0:
                pair_rank = ranks.get((tokens[left], tokens[after]))
                if pair_rank is not None:
                    heapq.heappush(heap, (pair_rank, left, tokens[left], tokens[after]))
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


def _encode_document_fast(tokenizer: ByteBPETokenizer, text: str, offsets: list[int]) -> list[int]:
    """Mirror native_data.encode_text_document, including per-turn EOS targets."""
    if not offsets:
        return _encode_fast(tokenizer, text, add_bos=True, add_eos=True)
    previous = 0
    for offset in offsets:
        if isinstance(offset, bool) or not isinstance(offset, int):
            raise ValueError("assistant turn offsets must be integers")
        if offset <= previous or offset > len(text):
            raise ValueError("assistant turn offsets must be strictly increasing and within text")
        previous = offset
    if offsets[-1] != len(text):
        raise ValueError("last assistant turn offset must end the document")
    ids = [tokenizer.BOS]
    cursor = 0
    for offset in offsets:
        ids.extend(_encode_fast(tokenizer, text[cursor:offset], add_bos=False, add_eos=False))
        ids.append(tokenizer.EOS)
        cursor = offset
    return ids


def _token_byte_spans(tokenizer: ByteBPETokenizer, token_ids: list[int]):
    """Return byte spans for ordinary tokens; special tokens have empty spans."""
    spans = []
    cursor = 0
    for token_id in token_ids:
        piece = tokenizer._pieces[token_id] if token_id >= 4 else b""
        end = cursor + len(piece)
        spans.append((cursor, end))
        cursor = end
    return spans


def _last_token_overlapping(spans, byte_start: int, byte_end: int):
    matches = [
        index for index, (start, end) in enumerate(spans)
        if end > byte_start and start < byte_end
    ]
    return matches[-1] if matches else None


def _assistant_target_context_coverage(
    text: str, tokenizer, token_ids: list[int], max_seq_len: int,
    assistant_turn_end_offsets: list[int] | None = None,
):
    """Measure matching user-marker and user-content visibility per answer target.

    A target at global token index t is predicted from the block beginning at
    floor((t - 1) / stride) * stride. Only tokens in that block's causal input
    prefix can condition the target.
    """
    spans = _token_byte_spans(tokenizer, token_ids)
    matches = list(ROLE_RE.finditer(text))
    if assistant_turn_end_offsets is not None:
        turn_markers = []
        previous_end = 0
        for turn_end in assistant_turn_end_offsets:
            candidates = [
                marker for marker in matches
                if previous_end <= marker.start() < turn_end
            ]
            user_markers = [marker for marker in candidates if marker.group(1) == "User"]
            assistant_markers = [marker for marker in candidates if marker.group(1) == "Assistant"]
            if not user_markers or not assistant_markers:
                raise ValueError(
                    "assistant turn offsets do not contain a matching User/Assistant role pair"
                )
            # The first role pair after the preceding assistant EOS belongs to
            # this turn. Restricting by the authoritative EOS offset prevents
            # role-like strings in the answer body from creating extra turns.
            user_marker = user_markers[0]
            assistant_marker = next(
                (marker for marker in assistant_markers if marker.start() > user_marker.start()),
                None,
            )
            if assistant_marker is None or assistant_marker.start() >= turn_end:
                raise ValueError("assistant turn offset has no Assistant header after its User header")
            turn_markers.append((user_marker, assistant_marker, turn_end))
            previous_end = turn_end
    else:
        turn_markers = []
        for index, marker in enumerate(matches):
            if marker.group(1) != "Assistant":
                continue
            previous_user = next(
                (candidate for candidate in reversed(matches[:index])
                 if candidate.group(1) == "User"),
                None,
            )
            next_marker = matches[index + 1] if index + 1 < len(matches) else None
            turn_end = next_marker.start() if next_marker is not None else len(text)
            if previous_user is not None:
                turn_markers.append((previous_user, marker, turn_end))
    byte_prefix = [0]
    for char in text:
        byte_prefix.append(byte_prefix[-1] + len(char.encode("utf-8")))

    counts = Counter()
    distances = []
    turn_records = []
    stride = max_seq_len - 1
    for previous_user, marker, answer_end_char in turn_markers:
        answer_start_byte = byte_prefix[marker.end()]
        answer_end_byte = byte_prefix[answer_end_char]
        user_token_index = None
        question_token_indices = []
        if previous_user is not None:
            user_token_index = _last_token_overlapping(
                spans, byte_prefix[previous_user.start()], byte_prefix[previous_user.end()]
            )
            question_start_char = previous_user.end()
            question_end_char = marker.start()
            question_text = text[question_start_char:question_end_char]
            leading = len(question_text) - len(question_text.lstrip())
            trailing = len(question_text.rstrip())
            question_start_char += leading
            question_end_char = question_start_char + max(0, trailing - leading)
            question_start_byte = byte_prefix[question_start_char]
            question_end_byte = byte_prefix[question_end_char]
            question_token_indices = [
                token_index for token_index, (start, end) in enumerate(spans)
                if end > question_start_byte and start < question_end_byte
            ]
        question_token_count = len(question_token_indices)
        turn_counts = Counter()
        for token_index, (token_start, token_end) in enumerate(spans):
            if token_end <= answer_start_byte or token_start >= answer_end_byte:
                continue
            # The first token can straddle the role marker and answer boundary;
            # it is still part of the model's next-token target sequence.
            if token_index == 0:
                continue
            counts["assistant_answer_target_tokens"] += 1
            turn_counts["answer_target_tokens"] += 1
            block_start = ((token_index - 1) // stride) * stride
            visible_question_count = (
                bisect_left(question_token_indices, token_index)
                - bisect_left(question_token_indices, block_start)
            )
            question_fraction = (
                visible_question_count / question_token_count
                if question_token_count else 0.0
            )
            counts["matching_user_content_visibility_fraction_sum"] += question_fraction
            turn_counts["question_visibility_fraction_sum"] += question_fraction
            if question_token_count:
                any_visible = visible_question_count > 0
                half_visible = question_fraction >= 0.5
                full_visible = visible_question_count == question_token_count
                counts["assistant_targets_with_any_matching_user_content_visible"] += int(any_visible)
                counts["assistant_targets_with_half_or_more_matching_user_content_visible"] += int(half_visible)
                counts["assistant_targets_with_full_matching_user_content_visible"] += int(full_visible)
                counts["assistant_targets_with_no_matching_user_content_visible"] += int(not any_visible)
                turn_counts["targets_with_any_question_content_visible"] += int(any_visible)
                turn_counts["targets_with_half_or_more_question_content_visible"] += int(half_visible)
                turn_counts["targets_with_full_question_content_visible"] += int(full_visible)
            visible = (
                user_token_index is not None
                and block_start <= user_token_index < token_index
            )
            if visible:
                counts["assistant_targets_with_matching_user_marker_visible"] += 1
                turn_counts["targets_with_user_marker_visible"] += 1
                distances.append(token_index - user_token_index)
            else:
                counts["assistant_targets_without_matching_user_marker_visible"] += 1
                if previous_user is None:
                    counts["assistant_targets_missing_prior_user_turn"] += 1
                elif user_token_index is not None and user_token_index < block_start:
                    counts["assistant_targets_question_truncated_by_window"] += 1
                else:
                    counts["assistant_targets_user_marker_not_in_causal_prefix"] += 1
        if turn_counts["answer_target_tokens"]:
            turn_records.append({
                "answer_target_tokens": turn_counts["answer_target_tokens"],
                "question_tokens": question_token_count,
                "question_visibility_fraction_sum": turn_counts["question_visibility_fraction_sum"],
                "targets_with_any_question_content_visible": turn_counts["targets_with_any_question_content_visible"],
                "targets_with_half_or_more_question_content_visible": turn_counts["targets_with_half_or_more_question_content_visible"],
                "targets_with_full_question_content_visible": turn_counts["targets_with_full_question_content_visible"],
                "targets_with_user_marker_visible": turn_counts["targets_with_user_marker_visible"],
            })
    return counts, distances, turn_records


def audit(
    documents_path: Path, checkpoint_path: Path, max_seq_len: int,
    *, validation_fraction: float = 0.1, seed: int = 17,
    split_training_data: bool = True,
) -> dict:
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    metadata = payload.get("tokenizer_metadata")
    if not isinstance(metadata, dict):
        raise ValueError("checkpoint lacks tokenizer_metadata")
    tokenizer = ByteBPETokenizer.from_metadata(metadata)
    loaded_documents = load_text_documents(documents_path)
    if split_training_data:
        train_documents, validation_documents = split_text_documents(
            loaded_documents, validation_fraction=validation_fraction, seed=seed
        )
        documents = train_documents
    else:
        train_documents = loaded_documents
        validation_documents = []
        documents = loaded_documents
    split_manifest = {
        "split_applied": split_training_data,
        "seed": seed if split_training_data else None,
        "validation_fraction": validation_fraction if split_training_data else None,
        "source_document_count": len(loaded_documents),
        "audited_training_document_count": len(train_documents),
        "validation_document_count": len(validation_documents),
        "train_document_ids_sha256": document_ids_fingerprint(train_documents),
        "train_document_order_sha256": ordered_document_ids_fingerprint(train_documents),
        "validation_document_ids_sha256": document_ids_fingerprint(validation_documents),
        "validation_document_order_sha256": ordered_document_ids_fingerprint(validation_documents),
    }
    documents = [
        (document.document_id, document.text, list(document.assistant_turn_end_offsets))
        for document in documents
    ]

    totals = Counter()
    by_role = Counter()
    window_examples = []
    conditioning_distances = []
    conditioning_turns = []
    for doc_id, text, offsets in documents:
        ids = _encode_document_fast(tokenizer, text, offsets)
        conditioning_counts, distances, turn_records = _assistant_target_context_coverage(
            text, tokenizer, ids, max_seq_len,
            assistant_turn_end_offsets=offsets,
        )
        totals.update(conditioning_counts)
        conditioning_distances.extend(distances)
        conditioning_turns.extend(turn_records)
        totals["assistant_turn_count"] += len(offsets)
        if offsets:
            totals["assistant_turn_eos_targets"] += sum(
                token == tokenizer.EOS for token in ids
            )
            totals["documents_with_turn_eos_metadata"] += 1
        starts = range(0, max(0, len(ids) - 1), max_seq_len - 1)
        for start in starts:
            block = ids[start:start + max_seq_len]
            if len(block) < 2:
                continue
            # Next-token supervision uses block[:-1] as model input and
            # block[1:] as labels. Keep the two sides separate: role markers
            # in labels do not prove that the model had those markers in context.
            input_text = tokenizer.decode(block[:-1], errors="replace")
            target_text = tokenizer.decode(block[1:], errors="replace")
            input_roles = ROLE_RE.findall(input_text)
            target_roles = ROLE_RE.findall(target_text)
            input_has_user = "User" in input_roles
            input_has_assistant = "Assistant" in input_roles
            target_has_user = "User" in target_roles
            target_has_assistant = "Assistant" in target_roles
            has_eos = tokenizer.EOS in block[1:]
            totals["windows"] += 1
            totals["target_tokens"] += len(block) - 1
            totals["windows_with_user_marker"] += int(target_has_user)
            totals["windows_with_assistant_marker"] += int(target_has_assistant)
            totals["windows_with_both_role_markers"] += int(target_has_user and target_has_assistant)
            totals["windows_with_assistant_without_user_marker"] += int(target_has_assistant and not target_has_user)
            totals["windows_with_user_marker_in_input_context"] += int(input_has_user)
            totals["windows_with_assistant_marker_in_input_context"] += int(input_has_assistant)
            totals["windows_with_both_role_markers_in_input_context"] += int(input_has_user and input_has_assistant)
            totals["windows_with_assistant_but_no_user_in_input_context"] += int(input_has_assistant and not input_has_user)
            totals["windows_with_eos_target"] += int(has_eos)
            totals["eos_targets"] += sum(token == tokenizer.EOS for token in block[1:])
            by_role["user_markers_in_target"] += target_roles.count("User")
            by_role["assistant_markers_in_target"] += target_roles.count("Assistant")
            by_role["user_markers_in_input_context"] += input_roles.count("User")
            by_role["assistant_markers_in_input_context"] += input_roles.count("Assistant")
            if len(window_examples) < 20 and input_has_assistant and not input_has_user:
                window_examples.append({
                    "document_id": doc_id,
                    "token_start": start,
                    "target_tokens": len(block) - 1,
                    "decoded_input_context_preview": input_text[:500],
                    "decoded_target_preview": target_text[:500],
                })
    if not documents or not totals["windows"]:
        raise ValueError("no usable training windows found")

    def bucket(length):
        if length <= 32:
            return "1-32"
        if length <= 64:
            return "33-64"
        if length <= 127:
            return "65-127"
        if length <= 255:
            return "128-255"
        return "256+"

    def summarize_turn_buckets(key):
        grouped = {}
        for turn in conditioning_turns:
            name = bucket(turn[key])
            row = grouped.setdefault(name, Counter())
            row["turns"] += 1
            row["answer_target_tokens"] += turn["answer_target_tokens"]
            row["question_visibility_fraction_sum"] += turn["question_visibility_fraction_sum"]
            row["targets_with_any_question_content_visible"] += turn["targets_with_any_question_content_visible"]
            row["targets_with_half_or_more_question_content_visible"] += turn["targets_with_half_or_more_question_content_visible"]
            row["targets_with_full_question_content_visible"] += turn["targets_with_full_question_content_visible"]
            row["targets_with_user_marker_visible"] += turn["targets_with_user_marker_visible"]
        return {
            name: {
                **dict(row),
                "mean_question_content_visible_fraction": (
                    row["question_visibility_fraction_sum"] / row["answer_target_tokens"]
                    if row["answer_target_tokens"] else 0.0
                ),
                "answer_targets_with_any_question_content_visible_fraction": (
                    row["targets_with_any_question_content_visible"] / row["answer_target_tokens"]
                    if row["answer_target_tokens"] else 0.0
                ),
            }
            for name, row in grouped.items()
        }

    return {
        "schema": "adgi-oasst1-window-role-eos-audit-v2",
        "documents": len(documents),
        "split": split_manifest,
        "max_seq_len": max_seq_len,
        "tokenizer_vocab_size": tokenizer.vocab_size,
        "counts": dict(totals),
        "rates": {
            key.replace("windows_", ""): value / totals["windows"]
            for key, value in totals.items()
            if key.startswith("windows_with_")
        },
        "assistant_target_conditioning": {
            "matching_user_marker_visible_fraction": (
                totals["assistant_targets_with_matching_user_marker_visible"]
                / totals["assistant_answer_target_tokens"]
                if totals["assistant_answer_target_tokens"] else 0.0
            ),
            "mean_matching_user_content_visible_fraction": (
                totals["matching_user_content_visibility_fraction_sum"]
                / totals["assistant_answer_target_tokens"]
                if totals["assistant_answer_target_tokens"] else 0.0
            ),
            "targets_with_any_matching_user_content_visible_fraction": (
                totals["assistant_targets_with_any_matching_user_content_visible"]
                / totals["assistant_answer_target_tokens"]
                if totals["assistant_answer_target_tokens"] else 0.0
            ),
            "targets_with_half_or_more_matching_user_content_visible_fraction": (
                totals["assistant_targets_with_half_or_more_matching_user_content_visible"]
                / totals["assistant_answer_target_tokens"]
                if totals["assistant_answer_target_tokens"] else 0.0
            ),
            "targets_with_full_matching_user_content_visible_fraction": (
                totals["assistant_targets_with_full_matching_user_content_visible"]
                / totals["assistant_answer_target_tokens"]
                if totals["assistant_answer_target_tokens"] else 0.0
            ),
            "assistant_turn_count_with_answer_targets": len(conditioning_turns),
            "answer_length_buckets": summarize_turn_buckets("answer_target_tokens"),
            "question_length_buckets": summarize_turn_buckets("question_tokens"),
            "mean_user_marker_to_target_token_distance": (
                sum(conditioning_distances) / len(conditioning_distances)
                if conditioning_distances else None
            ),
            "interpretation": (
                "Token-level causal-window availability of the most recent preceding User marker and its content. "
                "Content fractions are averaged across assistant answer target positions; they do not prove semantic relevance."
            ),
        },
        "role_marker_counts_by_side": dict(by_role),
        "input_context_assistant_without_user_examples": window_examples,
        "interpretation_limit": (
            "Target-side marker presence is not evidence that those markers were available "
            "in the model input. Input-context marker counts are still window-level diagnostics, "
            "not proof that the user marker is the semantically corresponding question for every assistant target. "
            "Documents with assistant_turn_end_offsets receive one EOS per assistant turn; legacy documents receive one document-end EOS."
        ),
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--documents", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--max-seq-len", type=int, default=128)
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--all-documents", action="store_true",
                        help="audit all source documents instead of reproducing the training split")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    if args.max_seq_len < 2:
        parser.error("--max-seq-len must be at least 2")
    report = audit(
        args.documents, args.checkpoint, args.max_seq_len,
        validation_fraction=args.validation_fraction, seed=args.seed,
        split_training_data=not args.all_documents,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
