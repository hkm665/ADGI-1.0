#!/usr/bin/env python3
"""Compare fixed causal windows with prompt-replayed answer chunks.

This is a data-conditioning/compute-overhead audit only. It does not train a
model or establish that prompt replay improves dialogue quality.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from collections import Counter

from scripts.audit_oasst1_training_windows import (
    ROLE_RE, _encode_document_fast, _token_byte_spans,
)
from adgi.native_tokenizer import ByteBPETokenizer
from adgi.native_data import (
    document_ids_fingerprint, load_text_documents,
    ordered_document_ids_fingerprint, split_text_documents,
)


def _byte_prefix(text: str) -> list[int]:
    prefix = [0]
    for char in text:
        prefix.append(prefix[-1] + len(char.encode("utf-8")))
    return prefix


def _overlapping_indices(spans, start: int, end: int) -> list[int]:
    return [
        i for i, (left, right) in enumerate(spans)
        if right > start and left < end
    ]


def _prompt_replay_turn(question_count: int, header_count: int, answer_count: int,
                        max_seq_len: int) -> dict:
    """Estimate prompt-preserving answer chunks with role headers retained."""
    input_budget = max_seq_len - 1
    # Reserve at least one next-token target in every chunk.
    question_budget = max(0, max_seq_len - header_count - 1)
    kept_question = min(question_count, question_budget)
    kept_prompt = header_count + kept_question
    answer_capacity = max_seq_len - kept_prompt
    if answer_capacity < 1:
        raise ValueError("prompt/header leaves no room for an answer target")
    chunks = (answer_count + answer_capacity - 1) // answer_capacity if answer_count else 0
    replayed_prompt_tokens = chunks * kept_prompt
    return {
        "answer_target_tokens": answer_count,
        "previous_answer_history_tokens_per_chunk": 0,
        "question_tokens": question_count,
        "prompt_header_tokens": header_count,
        "kept_question_tokens_per_chunk": kept_question,
        "question_visible_fraction": kept_question / question_count if question_count else 0.0,
        "answer_tokens_per_chunk": answer_capacity,
        "answer_chunks": chunks,
        "replayed_prompt_tokens": replayed_prompt_tokens,
        "extra_prompt_tokens_vs_once": max(0, chunks - 1) * kept_prompt,
        "total_input_tokens_for_answer_chunks": replayed_prompt_tokens + answer_count - chunks,
    }

def audit(documents_path: Path, checkpoint_path: Path, max_seq_len: int,
          validation_fraction: float = 0.1, seed: int = 17) -> dict:
    payload = __import__("torch").load(checkpoint_path, map_location="cpu", weights_only=True)
    metadata = payload.get("tokenizer_metadata")
    if not isinstance(metadata, dict):
        raise ValueError("checkpoint lacks tokenizer_metadata")
    tokenizer = ByteBPETokenizer.from_metadata(metadata)
    loaded = load_text_documents(documents_path)
    train_docs, validation_docs = split_text_documents(
        loaded, validation_fraction=validation_fraction, seed=seed
    )
    rows = []
    baseline = Counter()
    replay = []
    for document in train_docs:
        text = document.text
        offsets = list(document.assistant_turn_end_offsets)
        ids = _encode_document_fast(tokenizer, text, offsets)
        spans = _token_byte_spans(tokenizer, ids)
        prefix = _byte_prefix(text)
        markers = list(ROLE_RE.finditer(text))
        previous_end = 0
        for turn_end in offsets:
            candidates = [m for m in markers if previous_end <= m.start() < turn_end]
            users = [m for m in candidates if m.group(1) == "User"]
            assistants = [m for m in candidates if m.group(1) == "Assistant"]
            if not users or not assistants:
                raise ValueError(f"{document.document_id}: malformed role pair at EOS offset")
            user = users[0]
            assistant = next((m for m in assistants if m.start() > user.start()), None)
            if assistant is None or assistant.start() >= turn_end:
                raise ValueError(f"{document.document_id}: missing assistant header")
            question_start_char = user.end()
            question_end_char = assistant.start()
            question_text = text[question_start_char:question_end_char]
            leading = len(question_text) - len(question_text.lstrip())
            trailing = len(question_text.rstrip())
            question_start_char += leading
            question_end_char = question_start_char + max(0, trailing - leading)
            q_start = prefix[question_start_char]
            q_end = prefix[question_end_char]
            p_start = prefix[user.start()]
            p_end = prefix[assistant.end()]
            a_start = prefix[assistant.end()]
            a_end = prefix[turn_end]
            q_ids = _overlapping_indices(spans, q_start, q_end)
            p_ids = _overlapping_indices(spans, p_start, p_end)
            a_ids = _overlapping_indices(spans, a_start, a_end)
            # Only answer-body ordinary tokens are targets here. EOS remains
            # covered by the existing EOS audit, not this question-conditioning metric.
            q_ids = [i for i in q_ids if i > 0]
            p_ids = [i for i in p_ids if i > 0]
            a_ids = [i for i in a_ids if i > 0]
            if not a_ids:
                previous_end = turn_end
                continue
            q_set = set(q_ids)
            for target in a_ids:
                block_start = ((target - 1) // (max_seq_len - 1)) * (max_seq_len - 1)
                visible = sum(block_start <= q < target for q in q_set)
                baseline["answer_target_tokens"] += 1
                baseline["targets_with_any_question_token"] += int(visible > 0)
                baseline["targets_with_full_question"] += int(visible == len(q_ids) and bool(q_ids))
                baseline["visible_question_fraction_sum"] += visible / len(q_ids) if q_ids else 0.0
            prompt_count = len(set(p_ids))
            question_count = len(set(q_ids))
            header_count = len(set(p_ids) - set(q_ids))
            answer_count = len(a_ids)
            replay.append(_prompt_replay_turn(
                question_count, header_count, answer_count, max_seq_len
            ))
            rows.append({
                "document_id": document.document_id,
                "question_tokens": question_count,
                "prompt_tokens": prompt_count,
                "answer_tokens": answer_count,
            })
            previous_end = turn_end

    def summarize(items):
        total_targets = sum(x["answer_target_tokens"] for x in items)
        return {
            "assistant_turns": len(items),
            "answer_target_tokens": total_targets,
            "question_tokens_kept_weighted_fraction": (
                sum(x["question_visible_fraction"] * x["answer_target_tokens"] for x in items)
                / total_targets if total_targets else 0.0
            ),
            "answer_chunks": sum(x["answer_chunks"] for x in items),
            "replayed_prompt_tokens": sum(x["replayed_prompt_tokens"] for x in items),
            "extra_prompt_tokens_vs_once": sum(x["extra_prompt_tokens_vs_once"] for x in items),
            "total_input_tokens_for_answer_chunks": sum(x["total_input_tokens_for_answer_chunks"] for x in items),
            "input_tokens_per_supervised_target_token": (
                sum(x["total_input_tokens_for_answer_chunks"] for x in items) / total_targets
                if total_targets else 0.0
            ),
            "mean_answer_tokens_per_chunk": (
                total_targets / sum(x["answer_chunks"] for x in items)
                if sum(x["answer_chunks"] for x in items) else 0.0
            ),
            "turns_where_question_exceeds_prompt_budget": sum(
                x["question_tokens"] > x["kept_question_tokens_per_chunk"] for x in items
            ),
        }

    total = baseline["answer_target_tokens"]
    return {
        "schema": "adgi-oasst1-prompt-replay-window-audit-v1",
        "max_seq_len": max_seq_len,
        "tokenizer_vocab_size": tokenizer.vocab_size,
        "split": {
            "source_document_count": len(loaded),
            "train_document_count": len(train_docs),
            "validation_document_count": len(validation_docs),
            "train_document_ids_sha256": document_ids_fingerprint(train_docs),
            "train_document_order_sha256": ordered_document_ids_fingerprint(train_docs),
            "validation_document_ids_sha256": document_ids_fingerprint(validation_docs),
            "validation_document_order_sha256": ordered_document_ids_fingerprint(validation_docs),
            "seed": seed,
            "validation_fraction": validation_fraction,
        },
        "baseline_fixed_stride": {
            "answer_target_tokens": total,
            "targets_with_any_question_token_fraction": baseline["targets_with_any_question_token"] / total if total else 0.0,
            "targets_with_full_question_fraction": baseline["targets_with_full_question"] / total if total else 0.0,
            "mean_question_content_visible_fraction": baseline["visible_question_fraction_sum"] / total if total else 0.0,
        },
        "prompt_replay_preserve_headers_and_question_tail": summarize(replay),
        "interpretation_limit": (
            "Prompt replay is a hypothetical window-construction strategy. "
            "This audit estimates conditioning coverage and token overhead only; "
            "it does not train models, measure loss, or establish dialogue-quality gains. "
            "The replay estimate assumes role headers plus the latest question tokens are "
            "repeated before each answer chunk and carries no prior answer history. "
        ),
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--documents", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--max-seq-len", required=True, type=int)
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    if args.max_seq_len < 2:
        parser.error("--max-seq-len must be at least 2")
    report = audit(args.documents, args.checkpoint, args.max_seq_len,
                   args.validation_fraction, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
