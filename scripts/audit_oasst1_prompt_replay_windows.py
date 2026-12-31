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
    _encode_document_fast, _token_byte_spans,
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


def _prior_dialogue_token_indices(
    spans, prior_text_byte_end: int, eos_token_indices: list[int],
    prior_assistant_turn_count: int,
) -> list[int]:
    """Include zero-width EOS tokens when counting prior serialized dialogue."""
    if isinstance(prior_assistant_turn_count, bool) or not isinstance(prior_assistant_turn_count, int):
        raise ValueError("prior_assistant_turn_count must be an integer")
    if not 0 <= prior_assistant_turn_count <= len(eos_token_indices):
        raise ValueError("prior_assistant_turn_count is outside EOS metadata")
    ordinary = {
        index for index in _overlapping_indices(spans, 0, prior_text_byte_end)
        if index > 0
    }
    prior_eos = set(eos_token_indices[:prior_assistant_turn_count])
    if any(isinstance(index, bool) or not isinstance(index, int) or index <= 0 for index in prior_eos):
        raise ValueError("EOS token indices must be positive integers")
    return sorted(ordinary | prior_eos)


def _overlapping_indices(spans, start: int, end: int) -> list[int]:
    return [
        i for i, (left, right) in enumerate(spans)
        if right > start and left < end
    ]


def _authoritative_message_turns(text: str, message_spans: list[dict],
                                 assistant_turn_end_offsets: list[int]) -> list[tuple[dict, dict]]:
    """Validate serialized User/Assistant pairs without parsing role-like body text."""
    if not isinstance(message_spans, list) or len(message_spans) != 2 * len(assistant_turn_end_offsets):
        raise ValueError("message span count must equal two messages per assistant turn")
    turns = []
    previous_end = 0
    for index, turn_end in enumerate(assistant_turn_end_offsets):
        user, assistant = message_spans[index * 2:index * 2 + 2]
        for item, role in ((user, "User"), (assistant, "Assistant")):
            if not isinstance(item, dict) or item.get("role") != role:
                raise ValueError(f"expected authoritative {role} message span")
            values = [item.get(key) for key in
                      ("header_start", "body_start", "body_end", "message_end")]
            if any(isinstance(value, bool) or not isinstance(value, int) for value in values):
                raise ValueError(f"{role} message span offsets must be integers")
            header_start, body_start, body_end, message_end = values
            if not (previous_end <= header_start <= body_start <= body_end <= message_end <= len(text)):
                raise ValueError(f"invalid authoritative {role} message span bounds")
            if text[header_start:body_start] != f"{role}:\n":
                raise ValueError(f"{role} message span header does not match serialization")
            if header_start > previous_end and text[previous_end:header_start] != "\n\n":
                raise ValueError("message spans must be separated by the canonical delimiter")
            if index == 0 and role == "User" and header_start != 0:
                raise ValueError("first user message must start at document offset zero")
            previous_end = message_end
        if assistant["message_end"] != turn_end:
            raise ValueError("assistant message span must match its EOS turn offset")
        if index + 1 < len(assistant_turn_end_offsets):
            if assistant["message_end"] >= message_spans[(index + 1) * 2]["header_start"]:
                raise ValueError("message spans must be ordered and separated")
        turns.append((user, assistant))
    if assistant_turn_end_offsets and assistant_turn_end_offsets[-1] != len(text):
        raise ValueError("final assistant message span must end the document")
    return turns


def _prior_turn_suffix_coverage(
    total_prior_tokens: int,
    previous_user_range: tuple[int, int],
    previous_assistant_range: tuple[int, int],
    retained_tokens: int,
) -> dict:
    """Measure which parts of the latest prior turn survive a history suffix.

    Ranges are half-open token offsets within the complete prior-dialogue
    token sequence. The retained context is its latest retained_tokens.
    """
    if min(total_prior_tokens, retained_tokens) < 0:
        raise ValueError("token counts must be non-negative")
    if retained_tokens > total_prior_tokens:
        raise ValueError("retained_tokens cannot exceed total_prior_tokens")
    for name, bounds in (("previous_user_range", previous_user_range),
                         ("previous_assistant_range", previous_assistant_range)):
        if len(bounds) != 2 or not (0 <= bounds[0] <= bounds[1] <= total_prior_tokens):
            raise ValueError(f"{name} must be a valid half-open range")
    suffix_start = total_prior_tokens - retained_tokens

    def coverage(bounds):
        start, end = bounds
        length = end - start
        kept = max(0, end - max(start, suffix_start))
        return {
            "total_tokens": length,
            "retained_tokens": kept,
            "retained_fraction": kept / length if length else 0.0,
            "status": "absent" if kept == 0 else "complete" if kept == length else "partial",
        }

    user = coverage(previous_user_range)
    assistant = coverage(previous_assistant_range)
    paired = user["retained_tokens"] > 0 and assistant["retained_tokens"] > 0
    return {
        "previous_user": user,
        "previous_assistant": assistant,
        "both_sides_present": paired,
        "complete_pair": user["status"] == "complete" and assistant["status"] == "complete",
    }



def _prior_pair_selected_coverage(
    previous_user_tokens: int, previous_assistant_tokens: int,
    retained_user_tokens: int, retained_assistant_tokens: int,
) -> dict:
    """Describe independently selected suffixes from the two sides of a prior turn."""
    values = (previous_user_tokens, previous_assistant_tokens,
              retained_user_tokens, retained_assistant_tokens)
    if any(isinstance(value, bool) or not isinstance(value, int) or value < 0
           for value in values):
        raise ValueError("prior-pair token counts must be non-negative integers")
    if retained_user_tokens > previous_user_tokens or retained_assistant_tokens > previous_assistant_tokens:
        raise ValueError("retained prior-pair tokens cannot exceed their source sides")

    def side(total, retained):
        return {
            "total_tokens": total,
            "retained_tokens": retained,
            "retained_fraction": retained / total if total else 0.0,
            "status": "absent" if retained == 0 else "complete" if retained == total else "partial",
        }

    user = side(previous_user_tokens, retained_user_tokens)
    assistant = side(previous_assistant_tokens, retained_assistant_tokens)
    return {
        "previous_user": user,
        "previous_assistant": assistant,
        "both_sides_present": retained_user_tokens > 0 and retained_assistant_tokens > 0,
        "complete_pair": user["status"] == "complete" and assistant["status"] == "complete",
    }


def _allocate_previous_pair_budget(
    previous_user_tokens: int, previous_assistant_tokens: int,
    budget: int, priority: str = "balanced",
) -> tuple[int, int]:
    """Allocate one fixed history budget to both sides, redistributing unused quota."""
    if priority not in ("balanced", "user_priority", "assistant_priority"):
        raise ValueError("priority must be balanced, user_priority, or assistant_priority")
    if min(previous_user_tokens, previous_assistant_tokens, budget) < 0:
        raise ValueError("prior-pair counts and budget must be non-negative")
    if priority == "balanced":
        user_quota = (budget + 1) // 2
    elif priority == "user_priority":
        user_quota = (2 * budget + 2) // 3
    else:
        user_quota = budget // 3
    assistant_quota = budget - user_quota
    user_kept = min(previous_user_tokens, user_quota)
    assistant_kept = min(previous_assistant_tokens, assistant_quota)
    remaining = budget - user_kept - assistant_kept
    # Redistribute unused quota to the side with remaining source tokens.
    order = ("user", "assistant") if priority == "user_priority" else (
        ("assistant", "user") if priority == "assistant_priority" else ("user", "assistant")
    )
    for side_name in order:
        if remaining <= 0:
            break
        if side_name == "user":
            extra = min(remaining, previous_user_tokens - user_kept)
            user_kept += extra
        else:
            extra = min(remaining, previous_assistant_tokens - assistant_kept)
            assistant_kept += extra
        remaining -= extra
    return user_kept, assistant_kept


def _prompt_replay_turn_with_pair_history(
    question_count: int, header_count: int,
    previous_user_tokens: int, previous_assistant_tokens: int,
    answer_count: int, max_seq_len: int, history_cap: int,
    previous_pair_structure_tokens: int = 0,
    pair_priority: str = "balanced", same_answer_history_cap: int = 32,
    min_answer_targets: int = 32,
) -> dict:
    """Replay the current question plus independently selected prior Q/A tails.

    The fixed history budget is split between the previous user and assistant
    bodies, with unused quota redistributed. The current question remains first;
    same-answer rolling context is last. Only new answer tokens are supervised.
    """
    if min(history_cap, same_answer_history_cap, previous_pair_structure_tokens) < 0:
        raise ValueError("history caps and pair structure tokens must be non-negative")
    if min_answer_targets < 1:
        raise ValueError("min_answer_targets must be positive")
    if pair_priority not in ("balanced", "user_priority", "assistant_priority"):
        raise ValueError("invalid pair_priority")
    consumed = 0
    chunks = 0
    question_target_weighted = 0
    pair_history_total = 0
    pair_structure_total = 0
    same_answer_history_total = 0
    input_positions = 0
    chunk_target_tokens = []
    pair_history_tokens_per_chunk = []
    pair_coverage_per_chunk = []
    while consumed < answer_count:
        target_reserve = min(min_answer_targets, answer_count - consumed)
        kept_question = min(question_count, max(0, max_seq_len - header_count - target_reserve))
        remaining = max(0, max_seq_len - header_count - kept_question - target_reserve)
        pair_source_tokens = (
            previous_pair_structure_tokens + previous_user_tokens + previous_assistant_tokens
        )
        pair_budget = min(history_cap, pair_source_tokens, remaining)
        # Keep the prior User/Assistant headers and inter-message delimiter as
        # an indivisible structure. Never expose selected body fragments without
        # the role markers that tell the model which side each fragment belongs to.
        if pair_budget < previous_pair_structure_tokens:
            # A partial header/delimiter budget is not a valid prior turn. Drop
            # the whole pair rather than retaining unlabelled body fragments.
            structure_kept = 0
            user_kept = assistant_kept = 0
        else:
            structure_kept = previous_pair_structure_tokens
            body_budget = pair_budget - structure_kept
            user_kept, assistant_kept = _allocate_previous_pair_budget(
                previous_user_tokens, previous_assistant_tokens, body_budget, pair_priority
            )
        pair_tokens = structure_kept + user_kept + assistant_kept
        remaining -= pair_tokens
        same_answer_history = min(same_answer_history_cap, consumed, remaining)
        prefix_tokens = header_count + kept_question + pair_tokens + same_answer_history
        answer_capacity = max_seq_len - prefix_tokens
        if answer_capacity < 1:
            raise ValueError("context leaves no room for an answer target")
        take = min(answer_capacity, answer_count - consumed)
        input_positions += prefix_tokens + take - 1
        question_target_weighted += kept_question * take
        pair_history_total += pair_tokens
        pair_structure_total += structure_kept
        same_answer_history_total += same_answer_history
        pair_history_tokens_per_chunk.append(pair_tokens)
        pair_coverage_per_chunk.append(_prior_pair_selected_coverage(
            previous_user_tokens, previous_assistant_tokens, user_kept, assistant_kept
        ))
        chunk_target_tokens.append(take)
        consumed += take
        chunks += 1
    return {
        "answer_target_tokens": answer_count,
        "answer_chunks": chunks,
        "minimum_answer_targets_per_nonfinal_chunk": min_answer_targets,
        "pair_priority": pair_priority,
        "question_tokens_kept_weighted_fraction": (
            question_target_weighted / (question_count * answer_count)
            if question_count and answer_count else 0.0
        ),
        "prior_pair_history_tokens_per_chunk_total": pair_history_total,
        "previous_pair_structure_tokens_per_chunk_total": pair_structure_total,
        "pair_history_tokens_per_chunk": pair_history_tokens_per_chunk,
        "mean_prior_pair_history_tokens_per_chunk": pair_history_total / chunks if chunks else 0.0,
        "mean_previous_pair_structure_tokens_per_chunk": pair_structure_total / chunks if chunks else 0.0,
        "same_answer_history_tokens_per_chunk_total": same_answer_history_total,
        "mean_same_answer_history_tokens_per_chunk": same_answer_history_total / chunks if chunks else 0.0,
        "chunk_target_tokens": chunk_target_tokens,
        "prior_turn_pair_coverage_per_chunk": pair_coverage_per_chunk,
        "total_model_input_tokens": input_positions,
        "model_input_tokens_per_supervised_target_token": (
            input_positions / answer_count if answer_count else 0.0
        ),
    }


def _summarize_pair_history_records(records: list[dict]) -> dict:
    target_total = sum(item["answer_target_tokens"] for item in records)
    chunk_total = sum(item["answer_chunks"] for item in records)
    return {
        "assistant_turns": len(records),
        "answer_target_tokens": target_total,
        "answer_chunks": chunk_total,
        "question_tokens_kept_weighted_fraction": (
            sum(item["question_tokens_kept_weighted_fraction"] * item["answer_target_tokens"]
                for item in records) / target_total if target_total else 0.0
        ),
        "mean_prior_pair_history_tokens_per_chunk": (
            sum(item["prior_pair_history_tokens_per_chunk_total"] for item in records)
            / chunk_total if chunk_total else 0.0
        ),
        "mean_previous_pair_structure_tokens_per_chunk": (
            sum(item["previous_pair_structure_tokens_per_chunk_total"] for item in records)
            / chunk_total if chunk_total else 0.0
        ),
        "mean_same_answer_history_tokens_per_chunk": (
            sum(item["same_answer_history_tokens_per_chunk_total"] for item in records)
            / chunk_total if chunk_total else 0.0
        ),
        "total_model_input_tokens": sum(item["total_model_input_tokens"] for item in records),
        "model_input_tokens_per_supervised_target_token": (
            sum(item["total_model_input_tokens"] for item in records) / target_total
            if target_total else 0.0
        ),
        "previous_turn_question_answer_pair_coverage": _summarize_prior_turn_pair_coverage(records),
    }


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


def _prompt_replay_turn_with_history(
    question_count: int, header_count: int, answer_count: int,
    max_seq_len: int, history_cap: int, history_priority: str = "reserve",
) -> dict:
    """Simulate answer chunks with repeated question and rolling same-answer history.

    The history is the latest suffix of the already-seen part of this same
    assistant answer. It is context-only; this estimator does not count it as
    a newly supervised target. Earlier dialogue turns are not included.
    """
    if history_cap < 0:
        raise ValueError("history_cap must be non-negative")
    if history_priority not in ("reserve", "question_first"):
        raise ValueError("history_priority must be reserve or question_first")
    consumed = 0
    chunks = 0
    replayed_question = 0
    target_weighted_question = 0
    replayed_headers = 0
    replayed_history = 0
    total_model_input_tokens = 0
    question_kept_min = question_count
    history_tokens_per_chunk = []
    answer_tokens_per_chunk = []
    while consumed < answer_count:
        if history_priority == "reserve":
            history = min(history_cap, consumed, max(0, max_seq_len - header_count - 2))
            question_budget = max(0, max_seq_len - header_count - history - 1)
            kept_question = min(question_count, question_budget)
        else:
            question_budget = max(0, max_seq_len - header_count - 1)
            kept_question = min(question_count, question_budget)
            history_budget = max(0, max_seq_len - header_count - kept_question - 1)
            history = min(history_cap, consumed, history_budget)
        prefix_tokens = header_count + history + kept_question
        answer_capacity = max_seq_len - prefix_tokens
        if answer_capacity < 1:
            raise ValueError("context leaves no room for an answer target")
        take = min(answer_capacity, answer_count - consumed)
        # A training row has prefix + answer chunk tokens; shifted next-token
        # loss consumes sequence_length - 1 model input positions.
        total_model_input_tokens += prefix_tokens + take - 1
        replayed_question += kept_question
        target_weighted_question += kept_question * take
        replayed_headers += header_count
        replayed_history += history
        history_tokens_per_chunk.append(history)
        answer_tokens_per_chunk.append(take)
        question_kept_min = min(question_kept_min, kept_question)
        consumed += take
        chunks += 1
    return {
        "answer_target_tokens": answer_count,
        "question_tokens": question_count,
        "history_cap": history_cap,
        "history_priority": history_priority,
        "answer_chunks": chunks,
        "question_tokens_kept_weighted_fraction": (
            target_weighted_question / (answer_count * question_count)
            if question_count and answer_count else 0.0
        ),
        "minimum_question_tokens_kept_per_chunk": question_kept_min,
        "replayed_question_tokens": replayed_question,
        "replayed_role_header_tokens": replayed_headers,
        "replayed_previous_answer_history_tokens": replayed_history,
        "mean_previous_answer_history_tokens_per_chunk": (
            replayed_history / chunks if chunks else 0.0
        ),
        "mean_answer_tokens_per_chunk": answer_count / chunks if chunks else 0.0,
        "total_model_input_tokens": total_model_input_tokens,
        "model_input_tokens_per_supervised_target_token": (
            total_model_input_tokens / answer_count if answer_count else 0.0
        ),
    }


def _prompt_replay_turn_with_multiturn_history(
    question_count: int, header_count: int, prior_dialogue_count: int,
    answer_count: int, max_seq_len: int, prior_history_cap: int,
    same_answer_history_cap: int = 32, min_answer_targets: int = 32,
) -> dict:
    """Estimate question-first windows with prior-turn and same-answer context.

    Current question is retained first (up to the available budget), then the
    latest prior-dialogue suffix, then the latest suffix of this same answer.
    Both history segments are context-only; each answer target is supervised
    exactly once. This is a geometry audit, not a dataset writer.
    """
    if min(prior_history_cap, same_answer_history_cap) < 0:
        raise ValueError("history caps must be non-negative")
    if min_answer_targets < 1:
        raise ValueError("min_answer_targets must be positive")
    consumed = 0
    chunks = 0
    question_target_weighted = 0
    prior_history_total = 0
    same_answer_history_total = 0
    input_positions = 0
    prior_history_tokens_per_chunk = []
    chunk_target_tokens = []
    while consumed < answer_count:
        target_reserve = min(min_answer_targets, answer_count - consumed)
        question_budget = max(0, max_seq_len - header_count - target_reserve)
        kept_question = min(question_count, question_budget)
        remaining = max(0, max_seq_len - header_count - kept_question - target_reserve)
        prior_history = min(prior_history_cap, prior_dialogue_count, remaining)
        remaining -= prior_history
        same_answer_history = min(same_answer_history_cap, consumed, remaining)
        prefix = header_count + kept_question + prior_history + same_answer_history
        answer_capacity = max_seq_len - prefix
        if answer_capacity < 1:
            raise ValueError("context leaves no room for an answer target")
        take = min(answer_capacity, answer_count - consumed)
        input_positions += prefix + take - 1
        question_target_weighted += kept_question * take
        prior_history_total += prior_history
        same_answer_history_total += same_answer_history
        prior_history_tokens_per_chunk.append(prior_history)
        chunk_target_tokens.append(take)
        consumed += take
        chunks += 1
    return {
        "answer_target_tokens": answer_count,
        "answer_chunks": chunks,
        "minimum_answer_targets_per_nonfinal_chunk": min_answer_targets,
        "question_tokens_kept_weighted_fraction": (
            question_target_weighted / (question_count * answer_count)
            if question_count and answer_count else 0.0
        ),
        "prior_dialogue_history_tokens_per_chunk_total": prior_history_total,
        "prior_history_tokens_per_chunk": prior_history_tokens_per_chunk,
        "chunk_target_tokens": chunk_target_tokens,
        "mean_prior_dialogue_history_tokens_per_chunk": prior_history_total / chunks if chunks else 0.0,
        "same_answer_history_tokens_per_chunk_total": same_answer_history_total,
        "mean_same_answer_history_tokens_per_chunk": same_answer_history_total / chunks if chunks else 0.0,
        "total_model_input_tokens": input_positions,
        "model_input_tokens_per_supervised_target_token": (
            input_positions / answer_count if answer_count else 0.0
        ),
    }

def _summarize_prior_turn_pair_coverage(records: list[dict]) -> dict:
    target_total = 0
    user_retained = 0.0
    assistant_retained = 0.0
    both_present_targets = 0
    complete_pair_targets = 0
    eligible_target_total = 0
    eligible_both_present_targets = 0
    eligible_complete_pair_targets = 0
    complete_user_question_targets = 0
    complete_assistant_answer_targets = 0
    complete_user_with_assistant_present_targets = 0
    chunks = 0
    for record in records:
        for coverage, targets in zip(
            record.get("prior_turn_pair_coverage_per_chunk", []),
            record.get("chunk_target_tokens", []),
        ):
            user = coverage["previous_user"]
            assistant = coverage["previous_assistant"]
            has_previous_pair = user["total_tokens"] > 0 and assistant["total_tokens"] > 0
            target_total += targets
            user_retained += user["retained_fraction"] * targets
            assistant_retained += assistant["retained_fraction"] * targets
            both_present_targets += targets * int(coverage["both_sides_present"])
            complete_pair_targets += targets * int(coverage["complete_pair"])
            if has_previous_pair:
                eligible_target_total += targets
                eligible_both_present_targets += targets * int(coverage["both_sides_present"])
                eligible_complete_pair_targets += targets * int(coverage["complete_pair"])
                complete_user_question_targets += targets * int(user["status"] == "complete")
                complete_assistant_answer_targets += targets * int(assistant["status"] == "complete")
                complete_user_with_assistant_present_targets += targets * int(
                    user["status"] == "complete" and assistant["retained_tokens"] > 0
                )
            chunks += 1
    return {
        "chunks": chunks,
        "answer_targets_with_previous_pair": eligible_target_total,
        "answer_target_fraction_with_previous_pair": eligible_target_total / target_total if target_total else 0.0,
        "target_weighted_previous_user_content_retention": user_retained / target_total if target_total else 0.0,
        "target_weighted_previous_assistant_content_retention": assistant_retained / target_total if target_total else 0.0,
        "target_fraction_with_both_previous_turn_sides_present": both_present_targets / target_total if target_total else 0.0,
        "target_fraction_with_complete_previous_question_answer_pair": complete_pair_targets / target_total if target_total else 0.0,
        "eligible_target_weighted_previous_user_content_retention": user_retained / eligible_target_total if eligible_target_total else 0.0,
        "eligible_target_weighted_previous_assistant_content_retention": assistant_retained / eligible_target_total if eligible_target_total else 0.0,
        "eligible_target_fraction_with_both_previous_turn_sides_present": eligible_both_present_targets / eligible_target_total if eligible_target_total else 0.0,
        "eligible_target_fraction_with_complete_previous_question_answer_pair": eligible_complete_pair_targets / eligible_target_total if eligible_target_total else 0.0,
        "eligible_target_fraction_with_complete_previous_user_question": complete_user_question_targets / eligible_target_total if eligible_target_total else 0.0,
        "eligible_target_fraction_with_complete_previous_assistant_answer": complete_assistant_answer_targets / eligible_target_total if eligible_target_total else 0.0,
        "eligible_target_fraction_with_complete_user_question_and_assistant_context": complete_user_with_assistant_present_targets / eligible_target_total if eligible_target_total else 0.0,
        "interpretation": (
            "Coverage is token-suffix inclusion only, weighted by new answer targets in each chunk; "
            "it does not measure semantic relevance or whether the prior turn is needed."
        ),
    }


def audit(documents_path: Path, checkpoint_path: Path, max_seq_len: int,
          validation_fraction: float = 0.1, seed: int = 17) -> dict:
    payload = __import__("torch").load(checkpoint_path, map_location="cpu", weights_only=True)
    metadata = payload.get("tokenizer_metadata")
    if not isinstance(metadata, dict):
        raise ValueError("checkpoint lacks tokenizer_metadata")
    tokenizer = ByteBPETokenizer.from_metadata(metadata)
    loaded = load_text_documents(documents_path)
    span_records = {}
    with documents_path.open("r", encoding="utf-8") as source:
        for line_number, line in enumerate(source, 1):
            if not line.strip():
                continue
            record = json.loads(line)
            document_id = record.get("id")
            message_spans = record.get("message_spans")
            if not isinstance(document_id, str) or not isinstance(message_spans, list):
                raise ValueError(
                    f"document record at line {line_number} lacks authoritative message_spans"
                )
            if document_id in span_records:
                raise ValueError(f"duplicate document id in message span metadata: {document_id}")
            span_records[document_id] = message_spans
    train_docs, validation_docs = split_text_documents(
        loaded, validation_fraction=validation_fraction, seed=seed
    )
    rows = []
    baseline = Counter()
    replay = []
    history_replay = {cap: [] for cap in (16, 32, 64, 128)}
    history_replay_question_first = {cap: [] for cap in (16, 32, 64, 128)}
    multiturn_replay = {cap: [] for cap in (32, 64, 128, 256)}
    multiturn_replay_min16 = {cap: [] for cap in (32, 64, 128, 256)}
    pair_history_replay = {
        priority: {cap: [] for cap in (32, 64, 128, 256)}
        for priority in ("balanced", "user_priority", "assistant_priority")
    }
    for document in train_docs:
        text = document.text
        offsets = list(document.assistant_turn_end_offsets)
        ids = _encode_document_fast(tokenizer, text, offsets)
        spans = _token_byte_spans(tokenizer, ids)
        prefix = _byte_prefix(text)
        message_spans = span_records.get(document.document_id)
        if not isinstance(message_spans, list):
            raise ValueError(f"{document.document_id}: authoritative message_spans are missing")
        turns = _authoritative_message_turns(text, message_spans, offsets)
        eos_token_indices = [index for index, token_id in enumerate(ids) if token_id == tokenizer.EOS]
        if len(eos_token_indices) != len(turns):
            raise ValueError(f"{document.document_id}: tokenized EOS count does not match assistant turns")
        last_turn_user = None
        last_turn_assistant = None
        for turn_index, (user, assistant) in enumerate(turns):
            turn_end = assistant["message_end"]
            question_start_char, question_end_char = user["body_start"], user["body_end"]
            q_start = prefix[question_start_char]
            q_end = prefix[question_end_char]
            p_start = prefix[user["header_start"]]
            p_end = prefix[assistant["body_start"]]
            a_start = prefix[assistant["body_start"]]
            a_end = prefix[assistant["body_end"]]
            q_ids = _overlapping_indices(spans, q_start, q_end)
            p_ids = _overlapping_indices(spans, p_start, p_end)
            a_ids = _overlapping_indices(spans, a_start, a_end)
            # Only answer-body ordinary tokens are targets here. EOS remains
            # covered by the existing EOS audit, not this question-conditioning metric.
            q_ids = [i for i in q_ids if i > 0]
            p_ids = [i for i in p_ids if i > 0]
            a_ids = [i for i in a_ids if i > 0]
            if not a_ids:
                last_turn_user = user
                last_turn_assistant = assistant
                continue
            q_set = set(q_ids)
            for target in a_ids:
                block_start = ((target - 1) // (max_seq_len - 1)) * (max_seq_len - 1)
                visible = sum(block_start <= q < target for q in q_set)
                baseline["answer_target_tokens"] += 1
                baseline["targets_with_any_question_token"] += int(visible > 0)
                baseline["targets_with_full_question"] += int(visible == len(q_ids) and bool(q_ids))
                baseline["visible_question_fraction_sum"] += visible / len(q_ids) if q_ids else 0.0
            prior_ids = _prior_dialogue_token_indices(
                spans, p_start, eos_token_indices, turn_index
            )
            prior_dialogue_count = len(prior_ids)
            # Use the preceding pair already resolved within its authoritative
            # assistant-turn offset segment. Never rediscover historical roles
            # with a document-wide regex: quoted role-like lines in message
            # bodies are ordinary text, not serialized turn boundaries.
            previous_user_range = (0, 0)
            previous_assistant_range = (0, 0)
            if last_turn_user is not None and last_turn_assistant is not None:
                ordinal = {token_id: index for index, token_id in enumerate(prior_ids)}
                previous_user_ids = set(_overlapping_indices(
                    spans, prefix[last_turn_user["body_start"]], prefix[last_turn_user["body_end"]]
                ))
                previous_assistant_body_ids = set(_overlapping_indices(
                    spans, prefix[last_turn_assistant["body_start"]], prefix[last_turn_assistant["body_end"]]
                ))
                previous_assistant_ids = previous_assistant_body_ids | {
                    eos_token_indices[turn_index - 1]
                }
                previous_user_positions = [ordinal[i] for i in previous_user_ids if i in ordinal]
                previous_assistant_positions = [ordinal[i] for i in previous_assistant_ids if i in ordinal]
                if previous_user_positions:
                    previous_user_range = (min(previous_user_positions), max(previous_user_positions) + 1)
                if previous_assistant_positions:
                    previous_assistant_range = (min(previous_assistant_positions), max(previous_assistant_positions) + 1)
            prompt_count = len(set(p_ids))
            question_count = len(set(q_ids))
            header_count = len(set(p_ids) - set(q_ids))
            answer_count = len(a_ids)
            replay.append(_prompt_replay_turn(
                question_count, header_count, answer_count, max_seq_len
            ))
            for history_cap, records in history_replay.items():
                records.append(_prompt_replay_turn_with_history(
                    question_count, header_count, answer_count, max_seq_len, history_cap
                ))
            for history_cap, records in history_replay_question_first.items():
                records.append(_prompt_replay_turn_with_history(
                    question_count, header_count, answer_count, max_seq_len, history_cap,
                    history_priority="question_first",
                ))
            for history_cap, records in multiturn_replay.items():
                result = _prompt_replay_turn_with_multiturn_history(
                    question_count, header_count, prior_dialogue_count, answer_count,
                    max_seq_len, history_cap, same_answer_history_cap=32,
                )
                result["prior_turn_pair_coverage_per_chunk"] = [
                    _prior_turn_suffix_coverage(
                        prior_dialogue_count, previous_user_range,
                        previous_assistant_range, retained,
                    )
                    for retained in result["prior_history_tokens_per_chunk"]
                ]
                records.append(result)
            previous_user_tokens = 0
            previous_assistant_tokens = 0
            previous_pair_structure_tokens = 0
            if last_turn_user is not None and last_turn_assistant is not None:
                structure_token_ids = set()
                for left_char, right_char in (
                    (last_turn_user["header_start"], last_turn_user["body_start"]),
                    (last_turn_user["body_end"], last_turn_assistant["header_start"]),
                    (last_turn_assistant["header_start"], last_turn_assistant["body_start"]),
                ):
                    structure_token_ids.update(_overlapping_indices(
                        spans, prefix[left_char], prefix[right_char]
                    ))
                structure_token_ids = {token_id for token_id in structure_token_ids if token_id > 0}
                # A BPE token can straddle a body/header byte boundary. Classify
                # such a token as structure exactly once rather than charging it
                # to both the fixed role overhead and a truncatable body budget.
                previous_user_tokens = len(previous_user_ids - structure_token_ids)
                previous_assistant_tokens = len(previous_assistant_body_ids - structure_token_ids)
                structure_token_ids.add(eos_token_indices[turn_index - 1])
                previous_pair_structure_tokens = len(structure_token_ids)
            for pair_priority, cap_records in pair_history_replay.items():
                for history_cap, records in cap_records.items():
                    records.append(_prompt_replay_turn_with_pair_history(
                        question_count, header_count, previous_user_tokens,
                        previous_assistant_tokens, answer_count, max_seq_len,
                        history_cap, previous_pair_structure_tokens=previous_pair_structure_tokens,
                        pair_priority=pair_priority, same_answer_history_cap=32,
                        min_answer_targets=32,
                    ))
            for history_cap, records in multiturn_replay_min16.items():
                result = _prompt_replay_turn_with_multiturn_history(
                    question_count, header_count, prior_dialogue_count, answer_count,
                    max_seq_len, history_cap, same_answer_history_cap=32,
                    min_answer_targets=16,
                )
                result["prior_turn_pair_coverage_per_chunk"] = [
                    _prior_turn_suffix_coverage(
                        prior_dialogue_count, previous_user_range,
                        previous_assistant_range, retained,
                    )
                    for retained in result["prior_history_tokens_per_chunk"]
                ]
                records.append(result)
            rows.append({
                "document_id": document.document_id,
                "question_tokens": question_count,
                "prompt_tokens": prompt_count,
                "answer_tokens": answer_count,
            })
            last_turn_user = user
            last_turn_assistant = assistant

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
        "prompt_replay_with_rolling_same_answer_history": {
            str(cap): {
                "assistant_turns": len(records),
                "answer_target_tokens": sum(x["answer_target_tokens"] for x in records),
                "answer_chunks": sum(x["answer_chunks"] for x in records),
                "question_tokens_kept_weighted_fraction": (
                    sum(x["question_tokens_kept_weighted_fraction"] * x["answer_target_tokens"] for x in records)
                    / sum(x["answer_target_tokens"] for x in records)
                    if records else 0.0
                ),
                "replayed_question_tokens": sum(x["replayed_question_tokens"] for x in records),
                "replayed_role_header_tokens": sum(x["replayed_role_header_tokens"] for x in records),
                "replayed_previous_answer_history_tokens": sum(x["replayed_previous_answer_history_tokens"] for x in records),
                "mean_previous_answer_history_tokens_per_chunk": (
                    sum(x["replayed_previous_answer_history_tokens"] for x in records)
                    / sum(x["answer_chunks"] for x in records) if records else 0.0
                ),
                "mean_answer_tokens_per_chunk": (
                    sum(x["answer_target_tokens"] for x in records)
                    / sum(x["answer_chunks"] for x in records) if records else 0.0
                ),
                "total_model_input_tokens": sum(x["total_model_input_tokens"] for x in records),
                "model_input_tokens_per_supervised_target_token": (
                    sum(x["total_model_input_tokens"] for x in records)
                    / sum(x["answer_target_tokens"] for x in records) if records else 0.0
                ),
            } for cap, records in history_replay.items()
        },
        "prompt_replay_with_question_first_same_answer_history": {
            str(cap): {
                "assistant_turns": len(records),
                "answer_target_tokens": sum(x["answer_target_tokens"] for x in records),
                "answer_chunks": sum(x["answer_chunks"] for x in records),
                "question_tokens_kept_weighted_fraction": (
                    sum(x["question_tokens_kept_weighted_fraction"] * x["answer_target_tokens"] for x in records)
                    / sum(x["answer_target_tokens"] for x in records)
                    if records else 0.0
                ),
                "replayed_question_tokens": sum(x["replayed_question_tokens"] for x in records),
                "replayed_role_header_tokens": sum(x["replayed_role_header_tokens"] for x in records),
                "replayed_previous_answer_history_tokens": sum(x["replayed_previous_answer_history_tokens"] for x in records),
                "mean_previous_answer_history_tokens_per_chunk": (
                    sum(x["replayed_previous_answer_history_tokens"] for x in records)
                    / sum(x["answer_chunks"] for x in records) if records else 0.0
                ),
                "mean_answer_tokens_per_chunk": (
                    sum(x["answer_target_tokens"] for x in records)
                    / sum(x["answer_chunks"] for x in records) if records else 0.0
                ),
                "total_model_input_tokens": sum(x["total_model_input_tokens"] for x in records),
                "model_input_tokens_per_supervised_target_token": (
                    sum(x["total_model_input_tokens"] for x in records)
                    / sum(x["answer_target_tokens"] for x in records) if records else 0.0
                ),
            } for cap, records in history_replay_question_first.items()
        },
        "prompt_replay_with_prior_multiturn_history": {
            str(cap): {
                "minimum_answer_targets_per_nonfinal_chunk": 32,
                "assistant_turns": len(records),
                "answer_target_tokens": sum(x["answer_target_tokens"] for x in records),
                "answer_chunks": sum(x["answer_chunks"] for x in records),
                "question_tokens_kept_weighted_fraction": (
                    sum(x["question_tokens_kept_weighted_fraction"] * x["answer_target_tokens"] for x in records)
                    / sum(x["answer_target_tokens"] for x in records) if records else 0.0
                ),
                "mean_prior_dialogue_history_tokens_per_chunk": (
                    sum(x["prior_dialogue_history_tokens_per_chunk_total"] for x in records)
                    / sum(x["answer_chunks"] for x in records) if records else 0.0
                ),
                "mean_same_answer_history_tokens_per_chunk": (
                    sum(x["same_answer_history_tokens_per_chunk_total"] for x in records)
                    / sum(x["answer_chunks"] for x in records) if records else 0.0
                ),
                "total_model_input_tokens": sum(x["total_model_input_tokens"] for x in records),
                "model_input_tokens_per_supervised_target_token": (
                    sum(x["total_model_input_tokens"] for x in records)
                    / sum(x["answer_target_tokens"] for x in records) if records else 0.0
                ),
                "previous_turn_question_answer_pair_coverage": _summarize_prior_turn_pair_coverage(records),
            } for cap, records in multiturn_replay.items()
        },

        "prompt_replay_with_explicit_previous_pair_selection": {
            priority: {
                str(cap): _summarize_pair_history_records(records)
                for cap, records in cap_records.items()
            }
            for priority, cap_records in pair_history_replay.items()
        },
        "prompt_replay_with_prior_multiturn_history_min16_targets": {
            str(cap): {
                "minimum_answer_targets_per_nonfinal_chunk": 16,
                "assistant_turns": len(records),
                "answer_target_tokens": sum(x["answer_target_tokens"] for x in records),
                "answer_chunks": sum(x["answer_chunks"] for x in records),
                "question_tokens_kept_weighted_fraction": (
                    sum(x["question_tokens_kept_weighted_fraction"] * x["answer_target_tokens"] for x in records)
                    / sum(x["answer_target_tokens"] for x in records) if records else 0.0
                ),
                "mean_prior_dialogue_history_tokens_per_chunk": (
                    sum(x["prior_dialogue_history_tokens_per_chunk_total"] for x in records)
                    / sum(x["answer_chunks"] for x in records) if records else 0.0
                ),
                "mean_same_answer_history_tokens_per_chunk": (
                    sum(x["same_answer_history_tokens_per_chunk_total"] for x in records)
                    / sum(x["answer_chunks"] for x in records) if records else 0.0
                ),
                "total_model_input_tokens": sum(x["total_model_input_tokens"] for x in records),
                "model_input_tokens_per_supervised_target_token": (
                    sum(x["total_model_input_tokens"] for x in records)
                    / sum(x["answer_target_tokens"] for x in records) if records else 0.0
                ),
                "previous_turn_question_answer_pair_coverage": _summarize_prior_turn_pair_coverage(records),
            } for cap, records in multiturn_replay_min16.items()
        },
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
