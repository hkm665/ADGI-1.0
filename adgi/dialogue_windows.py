"""Pair-aware dialogue windows with explicit answer-only supervision.

This module is an isolated dataset prototype. It does not alter the default
TokenBlockDataset or authorize a training run.
"""
from __future__ import annotations

from typing import Sequence


def _ids(values, name: str) -> list[int]:
    if not isinstance(values, (list, tuple)):
        raise TypeError(f"{name} must be a list or tuple of token ids")
    result = []
    for value in values:
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"{name} must contain non-negative integer token ids")
        result.append(value)
    return result


def _history_pair(
    previous_turn,
    *,
    user_header_ids: list[int],
    assistant_header_ids: list[int],
    eos_token_id: int,
    history_cap: int,
    allocation: str,
) -> list[int]:
    if previous_turn is None or history_cap == 0:
        return []
    user_ids = _ids(previous_turn.get("user_ids"), "previous user_ids")
    assistant_ids = _ids(previous_turn.get("assistant_ids"), "previous assistant_ids")
    structural = len(user_header_ids) + len(assistant_header_ids) + 1
    body_budget = history_cap - structural
    if body_budget < 2 or not user_ids or not assistant_ids:
        return []
    if allocation == "balanced":
        user_budget = body_budget // 2
    elif allocation == "user_priority":
        user_budget = (2 * body_budget + 2) // 3
    elif allocation == "assistant_priority":
        user_budget = body_budget // 3
    else:
        raise ValueError("allocation must be balanced, user_priority, or assistant_priority")
    assistant_budget = body_budget - user_budget
    # A pair is atomic at the role-structure level: both bodies get at least one
    # token. Redistribute unused quota when either body is shorter than its share.
    user_budget = min(len(user_ids), user_budget)
    assistant_budget = min(len(assistant_ids), assistant_budget)
    spare = body_budget - user_budget - assistant_budget
    if spare:
        add_user = min(spare, len(user_ids) - user_budget)
        user_budget += add_user
        spare -= add_user
        assistant_budget += min(spare, len(assistant_ids) - assistant_budget)
    if user_budget < 1 or assistant_budget < 1:
        return []
    return (
        user_header_ids + user_ids[-user_budget:]
        + assistant_header_ids + assistant_ids[-assistant_budget:]
        + [eos_token_id]
    )


def build_pair_aware_answer_windows(
    turns: Sequence[dict],
    *,
    bos_token_id: int,
    eos_token_id: int,
    user_header_ids: Sequence[int],
    assistant_header_ids: Sequence[int],
    max_seq_len: int,
    history_cap: int,
    allocation: str = "balanced",
    continuation_context_cap: int = 128,
    min_answer_tokens_per_window: int = 128,
    dialogue_id: str = "dialogue",
) -> list[dict[str, list[int]]]:
    """Build answer-only windows with prior-turn and rolling answer context.

    Every assistant answer token is supervised exactly once. For chunks after
    the first, the preceding answer suffix is replayed as context and masked
    from loss; the final EOS is supervised exactly once on the final chunk.
    """
    for name, value in (("bos_token_id", bos_token_id), ("eos_token_id", eos_token_id)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"{name} must be a non-negative integer")
    if isinstance(max_seq_len, bool) or not isinstance(max_seq_len, int) or max_seq_len < 4:
        raise ValueError("max_seq_len must be an integer >= 4")
    for name, value in (("history_cap", history_cap),
                        ("continuation_context_cap", continuation_context_cap),
                        ("min_answer_tokens_per_window", min_answer_tokens_per_window)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"{name} must be a non-negative integer")
    user_header = _ids(user_header_ids, "user_header_ids")
    assistant_header = _ids(assistant_header_ids, "assistant_header_ids")
    if not user_header or not assistant_header:
        raise ValueError("role headers must not be empty")
    if allocation not in ("balanced", "user_priority", "assistant_priority"):
        raise ValueError("unknown history allocation")
    if not isinstance(dialogue_id, str) or not dialogue_id.strip():
        raise ValueError("dialogue_id must be a non-empty string")
    if not isinstance(turns, (list, tuple)) or not turns:
        raise ValueError("turns must be a non-empty sequence")
    normalized = []
    for index, turn in enumerate(turns):
        if not isinstance(turn, dict):
            raise TypeError(f"turn {index} must be a dict")
        user = _ids(turn.get("user_ids"), f"turn {index} user_ids")
        assistant = _ids(turn.get("assistant_ids"), f"turn {index} assistant_ids")
        if not user:
            raise ValueError(f"turn {index} user_ids must not be empty")
        if not assistant:
            raise ValueError(f"turn {index} assistant_ids must not be empty")
        normalized.append({"user_ids": user, "assistant_ids": assistant})

    # Scale the answer reservation with sequence length while allowing callers
    # to configure larger/smaller budgets. One eighth leaves room for role history
    # on short test sequences while reserving 128 targets at seq_len=1024.
    answer_reserve = min(min_answer_tokens_per_window, max(1, max_seq_len // 8))
    windows = []
    for turn_index, turn in enumerate(normalized):
        # Reserve answer capacity before allocating the current question or history.
        # Long questions are suffix-truncated rather than consuming the answer budget.
        user_ids_original = turn["user_ids"]
        max_user_tokens = max_seq_len - 2 - len(user_header) - len(assistant_header) - answer_reserve
        if max_user_tokens < 1:
            raise ValueError("max_seq_len is too small for role headers and one answer target")
        user_ids = user_ids_original[-max_user_tokens:]
        user_truncated = len(user_ids) != len(user_ids_original)
        # Bound prior-turn history by the room left after the retained question.
        fixed_prefix_tokens = 1 + len(user_header) + len(user_ids) + len(assistant_header)
        available_prior_history = max(0, max_seq_len - fixed_prefix_tokens - answer_reserve - 1)
        history = _history_pair(
            normalized[turn_index - 1] if turn_index else None,
            user_header_ids=user_header,
            assistant_header_ids=assistant_header,
            eos_token_id=eos_token_id,
            history_cap=min(history_cap, available_prior_history),
            allocation=allocation,
        )
        prefix = [bos_token_id] + history + user_header + user_ids + assistant_header
        answer = turn["assistant_ids"]
        consumed = 0
        chunk_index = 0
        while consumed < len(answer):
            # Keep continuation context only when it fits alongside one new
            # target token and the reserved final-EOS position.
            available_context = max(0, max_seq_len - len(prefix) - answer_reserve - 1)
            context_count = min(continuation_context_cap, consumed, available_context)
            continuation = answer[consumed - context_count:consumed]
            capacity = max_seq_len - len(prefix) - len(continuation) - 1
            if capacity < 1:
                raise ValueError(
                    f"turn {turn_index} current question/history leave no answer capacity"
                )
            chunk = answer[consumed:consumed + capacity]
            if not chunk:
                raise AssertionError("answer chunk must contain at least one target token")
            consumed += len(chunk)
            final = consumed == len(answer)
            input_ids = prefix + continuation + chunk + ([eos_token_id] if final else [])
            labels = (
                [-100] * (len(prefix) + len(continuation))
                + chunk + ([eos_token_id] if final else [])
            )
            if len(input_ids) > max_seq_len or len(input_ids) != len(labels):
                raise AssertionError("window length or label alignment invariant failed")
            windows.append({
                "input_ids": input_ids,
                "labels": labels,
                "attention_mask": [1] * len(input_ids),
                "dialogue_id": [dialogue_id],
                "turn_index": [turn_index],
                "chunk_index": [chunk_index],
                "supervised_target_tokens": [sum(label != -100 for label in labels[1:])],
                "continuation_context_tokens": [len(continuation)],
                "user_tokens_original": [len(user_ids_original)],
                "user_tokens_retained": [len(user_ids)],
                "user_truncated": [user_truncated],
            })
            chunk_index += 1
    return windows
