"""Single canonical dialogue prompt renderer shared by training and evaluation.

Before alpha.90 the training path rendered ``"\n{role}: {content}\n"`` per turn while
the evaluation path rendered ``"\n{role}: {content}"``; the two disagreed by one
newline immediately before ``assistant:``. Any drift between the two paths silently
degrades generation, so both now import this module and nothing else renders turns.
"""

from __future__ import annotations

from typing import Iterable, Sequence, Tuple

# Marker that opens the supervised assistant response. Rendered once, never duplicated.
ASSISTANT_MARKER = "\nassistant:"


def render_completed_turns(turns: Sequence[Tuple[str, str]]) -> str:
    """Render already-finished turns as one contiguous single-newline block."""
    if not turns:
        raise ValueError("at least one completed turn is required")
    parts = []
    for role, content in turns:
        if role not in ("user", "assistant"):
            raise ValueError(f"unsupported dialogue role: {role!r}")
        if not isinstance(content, str) or not content.strip():
            raise ValueError("dialogue turn content must be non-empty text")
        parts.append(f"\n{role}: {content}")
    return "".join(parts)


def render_prompt(turns: Sequence[Tuple[str, str]]) -> str:
    """Full prompt up to and including the assistant marker."""
    return render_completed_turns(turns) + ASSISTANT_MARKER


def iter_turn_ids(tokenizer, turns: Iterable[Tuple[str, str]]):
    """Yield ``(role, token_ids)`` for each turn using the canonical rendering."""
    for role, content in turns:
        yield role, tokenizer.encode(f"\n{role}: {content}", add_bos=False)


def dialogue_context_budget(tokenizer, max_seq_len: int, min_context_tokens: int = 24) -> int:
    """Return the shared context budget used by SFT construction and inference."""
    if max_seq_len < 32 or min_context_tokens < 1:
        raise ValueError("invalid dialogue context budget settings")
    marker_len = len(tokenizer.encode(ASSISTANT_MARKER, add_bos=False))
    usable = max_seq_len - 1 - marker_len
    if usable - min_context_tokens < 2:
        raise ValueError("max_seq_len leaves no room for a supervised target token")
    budget = min(usable - 2, max(min_context_tokens, usable // 3))
    if usable - budget < 4:
        raise ValueError("max_seq_len leaves no room for target plus reply history")
    return budget


def encode_bounded_context(tokenizer, turns: Sequence[Tuple[str, str]], context_budget: int):
    """Keep newest turns; if needed, truncate the latest turn's head, not its tail."""
    if context_budget < 1:
        raise ValueError("context_budget must be positive")
    role_ids = list(iter_turn_ids(tokenizer, turns))
    if not role_ids:
        raise ValueError("at least one context turn is required")
    parts = []
    used = 0
    truncated = False
    nearest_index = len(role_ids) - 1
    for index in range(nearest_index, -1, -1):
        role, ids = role_ids[index]
        if used + len(ids) <= context_budget:
            parts.insert(0, list(ids))
            used += len(ids)
            continue
        remaining = context_budget - used
        if remaining > 0 and index == nearest_index:
            content = turns[index][1]
            role_prefix = f"\\n{role}: "
            prefix_ids = tokenizer.encode(role_prefix, add_bos=False)
            if len(prefix_ids) > remaining:
                raise ValueError("context budget cannot preserve the latest role marker")
            low, high = 0, len(content)
            while low < high:
                middle = (low + high + 1) // 2
                suffix = content[-middle:] if middle else ""
                candidate = tokenizer.encode(role_prefix + suffix, add_bos=False)
                if len(candidate) <= remaining:
                    low = middle
                else:
                    high = middle - 1
            suffix = content[-low:] if low else ""
            tail_ids = tokenizer.encode(role_prefix + suffix, add_bos=False)
            if len(tail_ids) > remaining:
                raise AssertionError("bounded context tail exceeded its token budget")
            parts.insert(0, list(tail_ids))
            used += len(tail_ids)
        truncated = True
        break
    context_ids = [token for part in parts for token in part]
    if not context_ids:
        raise ValueError("dialogue prompt lost its user context")
    return context_ids, truncated


def bounded_prompt_ids(tokenizer, turns: Sequence[Tuple[str, str]], max_seq_len: int,
                       min_context_tokens: int = 24):
    """Build the exact bounded inference prefix used by DialogueSFTDataset."""
    budget = dialogue_context_budget(tokenizer, max_seq_len, min_context_tokens)
    context_ids, truncated = encode_bounded_context(tokenizer, turns, budget)
    marker_ids = tokenizer.encode(ASSISTANT_MARKER, add_bos=False)
    prompt_ids = [tokenizer.BOS] + context_ids + marker_ids
    if len(prompt_ids) > max_seq_len:
        raise AssertionError("bounded dialogue prompt exceeds max_seq_len")
    return prompt_ids, {"context_budget": budget, "context_truncated": truncated}
