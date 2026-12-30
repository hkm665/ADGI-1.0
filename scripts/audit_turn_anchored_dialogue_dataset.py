#!/usr/bin/env python3
"""Audit the exact assistant-only targets produced by turn-anchored dialogue windowing."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from adgi.native_data import (
    TurnAnchoredDialogueDataset,
    document_ids_fingerprint,
    load_text_documents,
    split_text_documents,
)
from adgi.native_tokenizer import ByteBPETokenizer


def _assistant_body(segment: str, document_id: str) -> str:
    if not segment.startswith("Assistant:"):
        raise ValueError(f"assistant turn start offset does not point to Assistant header: {document_id}")
    body = segment[len("Assistant:"):]
    if body.startswith("\r\n"):
        return body[2:]
    if body.startswith("\n"):
        return body[1:]
    return body


def audit_dataset(
    documents,
    tokenizer,
    *,
    max_seq_len: int,
    question_context_tokens: int,
    answer_history_tokens: int,
) -> dict:
    dataset = TurnAnchoredDialogueDataset(
        documents,
        tokenizer=tokenizer,
        max_seq_len=max_seq_len,
        question_context_tokens=question_context_tokens,
        answer_history_tokens=answer_history_tokens,
    )
    expected_target_ids = []
    assistant_turn_count = 0
    for document in documents:
        starts = document.assistant_turn_start_offsets
        ends = document.assistant_turn_end_offsets
        if not starts or len(starts) != len(ends):
            raise ValueError(
                f"turn-anchored audit requires aligned assistant start/end offsets: {document.document_id}"
            )
        for start, end in zip(starts, ends):
            if start < 0 or end <= start or end > len(document.text):
                raise ValueError(f"invalid assistant turn span: {document.document_id}")
            body = _assistant_body(document.text[start:end], document.document_id)
            expected_target_ids.extend(
                tokenizer.encode(body, add_bos=False, add_eos=False)
            )
            expected_target_ids.append(tokenizer.EOS)
            assistant_turn_count += 1

    actual_target_ids = []
    masked_prefix_tokens = 0
    input_token_count = 0
    for input_ids, labels in dataset.blocks:
        first_target = next(
            (index for index, value in enumerate(labels) if value != -100),
            None,
        )
        if first_target is None or first_target == 0:
            raise AssertionError("turn-anchored sample has no causal conditioning prefix")
        if any(value != -100 for value in labels[:first_target]):
            raise AssertionError("conditioning prefix contains supervised labels")
        if any(value == -100 for value in labels[first_target:]):
            raise AssertionError("answer target chunk contains masked labels")
        if len(input_ids) > max_seq_len:
            raise AssertionError("turn-anchored sample exceeds max_seq_len")
        masked_prefix_tokens += first_target
        input_token_count += len(input_ids)
        actual_target_ids.extend(
            value for value in labels[first_target:] if value != -100
        )

    if actual_target_ids != expected_target_ids:
        raise AssertionError(
            "turn-anchored labels do not exactly match assistant response tokens plus one EOS per turn"
        )
    eos_targets = sum(token == tokenizer.EOS for token in actual_target_ids)
    if eos_targets != assistant_turn_count:
        raise AssertionError("turn-anchored EOS target count does not match assistant turn count")

    def describe(values):
        if not values:
            return {"min": 0, "mean": 0.0, "max": 0}
        return {
            "min": min(values),
            "mean": sum(values) / len(values),
            "max": max(values),
        }

    return {
        "schema": "adgi-turn-anchored-dialogue-audit-v1",
        "dialogue_windowing": "turn_anchored",
        "documents": len(documents),
        "assistant_turns": assistant_turn_count,
        "max_seq_len": max_seq_len,
        "question_context_tokens": question_context_tokens,
        "answer_history_tokens": answer_history_tokens,
        "training_blocks": len(dataset),
        "assistant_target_tokens": len(actual_target_ids),
        "assistant_response_tokens_excluding_eos": len(actual_target_ids) - eos_targets,
        "eos_targets": eos_targets,
        "eos_target_fraction": eos_targets / len(actual_target_ids) if actual_target_ids else 0.0,
        "masked_conditioning_prefix_tokens": masked_prefix_tokens,
        "input_tokens_including_repeated_context": input_token_count,
        "question_context_tokens_per_block": describe(dataset.question_context_token_counts),
        "answer_history_tokens_per_block": describe(dataset.answer_history_token_counts),
        "train_document_ids_sha256": document_ids_fingerprint(documents),
        "loss_target_policy": "assistant_response_tokens_and_turn_eos_only",
        "target_sequence_exact_match": True,
    }


def audit_paths(
    documents_path: Path,
    checkpoint_path: Path,
    *,
    max_seq_len: int,
    question_context_tokens: int,
    answer_history_tokens: int,
    validation_fraction: float,
    seed: int,
) -> dict:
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


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--documents", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--max-seq-len", type=int, required=True)
    parser.add_argument("--question-context-tokens", type=int, required=True)
    parser.add_argument("--answer-history-tokens", type=int, required=True)
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=17)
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
