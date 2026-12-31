"""Pair-aware dialogue windows with explicit answer-only supervision.

This is an isolated dataset prototype. It does not alter the default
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
    # Never let a priority policy consume the entire body budget on one role.
    user_budget = min(max(user_budget, 1), body_budget - 1)
    assistant_budget = body_budget - user_budget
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
    answer_context_cap: int | None = None,
) -> list[dict[str, list[int]]]:
    """Build windows; labels supervise each assistant body token and final EOS once."""
    for name, value in (("bos_token_id", bos_token_id), ("eos_token_id", eos_token_id)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"{name} must be a non-negative integer")
    if isinstance(max_seq_len, bool) or not isinstance(max_seq_len, int) or max_seq_len < 4:
        raise ValueError("max_seq_len must be an integer >= 4")
    if isinstance(history_cap, bool) or not isinstance(history_cap, int) or history_cap < 0:
        raise ValueError("history_cap must be a non-negative integer")
    if answer_context_cap is not None and (
        isinstance(answer_context_cap, bool)
        or not isinstance(answer_context_cap, int)
        or answer_context_cap < 0
    ):
        raise ValueError("answer_context_cap must be a non-negative integer or None")
    user_header = _ids(user_header_ids, "user_header_ids")
    assistant_header = _ids(assistant_header_ids, "assistant_header_ids")
    if not user_header or not assistant_header:
        raise ValueError("role headers must not be empty")
    if allocation not in ("balanced", "user_priority", "assistant_priority"):
        raise ValueError("unknown history allocation")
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
        normalized.append({"user_ids": user, "assistant_ids": assistant})

    windows = []
    for turn_index, turn in enumerate(normalized):
        base_prefix = [bos_token_id] + user_header + turn["user_ids"] + assistant_header
        # History is optional; shrink it before sacrificing the current question
        # or leaving no room for an answer token and its final EOS.
        available_history_cap = max(0, max_seq_len - len(base_prefix) - 2)
        history = _history_pair(
            normalized[turn_index - 1] if turn_index else None,
            user_header_ids=user_header,
            assistant_header_ids=assistant_header,
            eos_token_id=eos_token_id,
            history_cap=min(history_cap, available_history_cap),
            allocation=allocation,
        )
        prefix = [bos_token_id] + history + user_header + turn["user_ids"] + assistant_header
        capacity = max_seq_len - len(prefix) - 1
        if capacity < 1:
            raise ValueError(
                f"turn {turn_index} current question and history leave no answer capacity"
            )
        answer = turn["assistant_ids"]
        continuation_cap = (
            max_seq_len // 4 if answer_context_cap is None else answer_context_cap
        )
        continuation_cap = min(
            continuation_cap, max(0, max_seq_len - len(prefix) - 2)
        )
        cursor = 0
        chunk_index = 0
        while cursor < len(answer) or chunk_index == 0:
            # Later chunks see the immediately preceding answer tail as context,
            # while those already-supervised tokens remain masked.
            continuation = (
                answer[max(0, cursor - continuation_cap):cursor] if cursor else []
            )
            chunk_prefix = prefix + continuation
            chunk_capacity = max_seq_len - len(chunk_prefix) - 1
            if chunk_capacity < 1:
                raise ValueError(
                    f"turn {turn_index} leaves no answer capacity after continuation context"
                )
            chunk = answer[cursor:cursor + chunk_capacity]
            final = cursor + len(chunk) >= len(answer)
            input_ids = chunk_prefix + chunk + ([eos_token_id] if final else [])
            labels = [-100] * len(chunk_prefix) + chunk + ([eos_token_id] if final else [])
            if len(input_ids) > max_seq_len or len(input_ids) != len(labels):
                raise AssertionError("window length or label alignment invariant failed")
            windows.append({
                "input_ids": input_ids,
                "labels": labels,
                "attention_mask": [1] * len(input_ids),
                "turn_index": [turn_index],
                "chunk_index": [chunk_index],
            })
            cursor += len(chunk)
            chunk_index += 1
            if final:
                break
    return windows
