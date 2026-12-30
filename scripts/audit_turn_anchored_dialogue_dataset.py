#!/usr/bin/env python3
"""Verify turn-anchored dataset targets exactly match assistant answers plus EOS."""
from __future__ import annotations

from collections import defaultdict

from adgi.native_data import (
    TurnAnchoredDialogueDataset,
    _DIALOGUE_ROLE_HEADER_RE,
)


def _expected_turn_targets(document, tokenizer):
    expected = {}
    previous_end = 0
    offsets = document.assistant_turn_end_offsets
    if not offsets:
        raise ValueError(
            f"turn-anchored audit requires assistant turn offsets: {document.document_id}"
        )
    for turn_index, turn_end in enumerate(offsets):
        segment_text = document.text[previous_end:turn_end]
        markers = list(_DIALOGUE_ROLE_HEADER_RE.finditer(segment_text))
        if document.assistant_turn_start_offsets:
            if len(document.assistant_turn_start_offsets) != len(offsets):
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
        answer_text = segment_text[assistant_marker.end():]
        if answer_text.startswith("\r\n"):
            answer_text = answer_text[2:]
        elif answer_text.startswith("\n"):
            answer_text = answer_text[1:]
        expected[(document.document_id, turn_index)] = (
            tokenizer.encode(answer_text, add_bos=False, add_eos=False)
            + [tokenizer.EOS]
        )
        previous_end = turn_end
    return expected


def audit_dataset(
    documents, tokenizer, *, max_seq_len,
    question_context_tokens=64, answer_history_tokens=16,
):
    """Return exact target/EOS accounting for a turn-anchored dataset."""
    dataset = TurnAnchoredDialogueDataset(
        documents,
        tokenizer=tokenizer,
        max_seq_len=max_seq_len,
        question_context_tokens=question_context_tokens,
        answer_history_tokens=answer_history_tokens,
    )
    expected = {}
    for document in documents:
        expected.update(_expected_turn_targets(document, tokenizer))

    actual = defaultdict(list)
    for index, (document_id, turn_index) in enumerate(
        zip(dataset.document_ids, dataset.turn_indices)
    ):
        _input_ids, labels = dataset.blocks[index]
        actual[(document_id, turn_index)].extend(
            token for token in labels if token != -100
        )

    if set(actual) != set(expected):
        raise AssertionError("dataset turn keys do not match source assistant turns")
    exact = all(actual[key] == expected[key] for key in expected)
    assistant_target_tokens = sum(len(tokens) for tokens in expected.values())
    eos_targets = sum(
        token == tokenizer.EOS
        for tokens in actual.values()
        for token in tokens
    )
    return {
        "target_sequence_exact_match": exact,
        "assistant_turns": len(expected),
        "assistant_target_tokens": assistant_target_tokens,
        "eos_targets": eos_targets,
        "window_count": len(dataset),
        "loss_target_policy": "assistant_response_tokens_and_turn_eos_only",
        "target_count_matches_dataset": (
            assistant_target_tokens == sum(dataset.target_token_counts)
        ),
    }
