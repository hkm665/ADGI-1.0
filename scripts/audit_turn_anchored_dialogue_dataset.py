#!/usr/bin/env python3
"""Verify turn-anchored dataset targets exactly match assistant answers plus EOS."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import torch

from adgi.native_data import (
    TurnAnchoredDialogueDataset,
    _DIALOGUE_ROLE_HEADER_RE,
    document_ids_fingerprint,
    load_text_documents,
    split_text_documents,
)
from adgi.native_tokenizer import ByteBPETokenizer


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


def _describe(values):
    if not values:
        return {"min": 0, "mean": 0.0, "max": 0}
    return {
        "min": min(values),
        "mean": sum(values) / len(values),
        "max": max(values),
    }


def audit_dataset(
    documents, tokenizer, *, max_seq_len,
    question_context_tokens=64, answer_history_tokens=16,
):
    """Return exact target/EOS accounting for a turn-anchored dataset."""
    if hasattr(tokenizer, "_merge_rank"):
        from scripts.audit_turn_anchored_question_visibility import _fast_encode
        tokenizer.encode = lambda text, *, add_bos=True, add_eos=False: _fast_encode(
            tokenizer, text, add_bos=add_bos, add_eos=add_eos
        )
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
    masked_prefix_tokens = 0
    input_token_count = 0
    for index, (document_id, turn_index) in enumerate(
        zip(dataset.document_ids, dataset.turn_indices)
    ):
        input_ids, labels = dataset.blocks[index]
        first_target = next(
            (position for position, token in enumerate(labels) if token != -100),
            None,
        )
        if first_target is None or first_target == 0:
            raise AssertionError("turn-anchored sample lacks a causal conditioning prefix")
        if any(token != -100 for token in labels[:first_target]):
            raise AssertionError("conditioning prefix contains supervised labels")
        if any(token == -100 for token in labels[first_target:]):
            raise AssertionError("assistant target chunk contains masked labels")
        if len(input_ids) > max_seq_len:
            raise AssertionError("turn-anchored sample exceeds max_seq_len")
        masked_prefix_tokens += first_target
        input_token_count += len(input_ids)
        actual[(document_id, turn_index)].extend(
            token for token in labels[first_target:] if token != -100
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
        "schema": "adgi-turn-anchored-dialogue-audit-v1",
        "dialogue_windowing": "turn_anchored",
        "documents": len(documents),
        "train_document_ids_sha256": document_ids_fingerprint(documents),
        "assistant_turns": len(expected),
        "max_seq_len": max_seq_len,
        "question_context_tokens": question_context_tokens,
        "answer_history_tokens": answer_history_tokens,
        "training_blocks": len(dataset),
        "window_count": len(dataset),
        "assistant_target_tokens": assistant_target_tokens,
        "assistant_response_tokens_excluding_eos": assistant_target_tokens - eos_targets,
        "eos_targets": eos_targets,
        "eos_target_fraction": eos_targets / assistant_target_tokens if assistant_target_tokens else 0.0,
        "masked_conditioning_prefix_tokens": masked_prefix_tokens,
        "input_tokens_including_repeated_context": input_token_count,
        "question_context_tokens_per_block": _describe(dataset.question_context_token_counts),
        "answer_history_tokens_per_block": _describe(dataset.answer_history_token_counts),
        "loss_target_policy": "assistant_response_tokens_and_turn_eos_only",
        "target_sequence_exact_match": exact,
        "target_count_matches_dataset": (
            assistant_target_tokens == sum(dataset.target_token_counts)
        ),
    }


def audit_paths(
    documents_path: Path,
    checkpoint_path: Path,
    *,
    max_seq_len: int,
    question_context_tokens: int,
    answer_history_tokens: int,
    validation_fraction: float = 0.1,
    seed: int = 17,
):
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    metadata = payload.get("tokenizer_metadata")
    if not isinstance(metadata, dict):
        raise ValueError("checkpoint lacks tokenizer metadata")
    tokenizer = ByteBPETokenizer.from_metadata(metadata)
    documents = load_text_documents(documents_path)
    train_documents, validation_documents = split_text_documents(
        documents, validation_fraction=validation_fraction, seed=seed
    )
    report = audit_dataset(
        train_documents,
        tokenizer,
        max_seq_len=max_seq_len,
        question_context_tokens=question_context_tokens,
        answer_history_tokens=answer_history_tokens,
    )
    report["split"] = {
        "source_documents": len(documents),
        "training_documents": len(train_documents),
        "validation_documents": len(validation_documents),
        "validation_fraction": validation_fraction,
        "seed": seed,
    }
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--documents", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--max-seq-len", required=True, type=int)
    parser.add_argument("--question-context-tokens", required=True, type=int)
    parser.add_argument("--answer-history-tokens", required=True, type=int)
    parser.add_argument("--validation-fraction", default=0.1, type=float)
    parser.add_argument("--seed", default=17, type=int)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    report = audit_paths(
        args.documents,
        args.checkpoint,
        max_seq_len=args.max_seq_len,
        question_context_tokens=args.question_context_tokens,
        answer_history_tokens=args.answer_history_tokens,
        validation_fraction=args.validation_fraction,
        seed=args.seed,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--documents", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--max-seq-len", required=True, type=int)
    parser.add_argument("--question-context-tokens", type=int, default=64)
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
    report = audit_dataset(
        train_documents,
        tokenizer,
        max_seq_len=args.max_seq_len,
        question_context_tokens=args.question_context_tokens,
        answer_history_tokens=args.answer_history_tokens,
    )
    report["documents"] = len(train_documents)
    report["train_document_ids_sha256"] = document_ids_fingerprint(train_documents)
    report["train_document_order_sha256"] = ordered_document_ids_fingerprint(train_documents)
    report["split"] = {
        "split_applied": not args.all_documents,
        "seed": None if args.all_documents else args.seed,
        "validation_fraction": None if args.all_documents else args.validation_fraction,
        "source_document_count": len(loaded),
        "validation_document_count": len(validation_documents),
        "validation_document_ids_sha256": document_ids_fingerprint(validation_documents),
        "validation_document_order_sha256": ordered_document_ids_fingerprint(validation_documents),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\\n", encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
