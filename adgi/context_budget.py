"""Token-accounted request context budgeting for the canonical ADGI window.

This module budgets the *whole prompt*, not just the current user message.
It deliberately does not truncate, summarize, or silently drop any supplied
section. Callers must resolve an over-budget request explicitly.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any


CANONICAL_CONTEXT_WINDOW_TOKENS = 256 * 1024
FIRST_STABLE_CONTEXT_MILESTONE_TOKENS = 128 * 1024


class ContextBudgetError(ValueError):
    """Raised when a complete request cannot fit its declared token budget."""


@dataclass(frozen=True)
class ContextBudget:
    window_tokens: int
    output_reserve_tokens: int
    system_tokens: int
    history_tokens: int
    current_input_tokens: int
    retrieved_memory_tokens: int
    tool_tokens: int

    @property
    def prompt_tokens(self) -> int:
        return (
            self.system_tokens
            + self.history_tokens
            + self.current_input_tokens
            + self.retrieved_memory_tokens
            + self.tool_tokens
        )

    @property
    def total_reserved_tokens(self) -> int:
        return self.prompt_tokens + self.output_reserve_tokens

    @property
    def remaining_prompt_tokens(self) -> int:
        return self.window_tokens - self.output_reserve_tokens - self.prompt_tokens


def _count(tokenizer: Any, value: str, section: str) -> int:
    if not isinstance(value, str):
        raise TypeError(f"{section} must be str")
    ids = tokenizer.encode(value, add_bos=False, add_eos=False)
    count = len(ids)
    if count < 0:
        raise ContextBudgetError(f"tokenizer returned an invalid count for {section}")
    return count


def calculate_context_budget(
    tokenizer: Any,
    *,
    system: str = "",
    history: str = "",
    current_input: str = "",
    retrieved_memory: str = "",
    tools: str = "",
    window_tokens: int = CANONICAL_CONTEXT_WINDOW_TOKENS,
    output_reserve_tokens: int = 8192,
) -> ContextBudget:
    """Count every prompt section with the production tokenizer and fail closed.

    The output reserve is part of the window. All prompt sections are counted
    independently with the same tokenizer. No section is implicitly truncated.
    """
    for name, value in (
        ("window_tokens", window_tokens),
        ("output_reserve_tokens", output_reserve_tokens),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ContextBudgetError(f"{name} must be a non-negative integer")
    if window_tokens <= 0:
        raise ContextBudgetError("window_tokens must be positive")
    if output_reserve_tokens >= window_tokens:
        raise ContextBudgetError("output_reserve_tokens must be smaller than window_tokens")

    budget = ContextBudget(
        window_tokens=window_tokens,
        output_reserve_tokens=output_reserve_tokens,
        system_tokens=_count(tokenizer, system, "system"),
        history_tokens=_count(tokenizer, history, "history"),
        current_input_tokens=_count(tokenizer, current_input, "current_input"),
        retrieved_memory_tokens=_count(tokenizer, retrieved_memory, "retrieved_memory"),
        tool_tokens=_count(tokenizer, tools, "tools"),
    )
    if budget.total_reserved_tokens > window_tokens:
        raise ContextBudgetError(
            "complete request exceeds context window: "
            f"prompt={budget.prompt_tokens}, output_reserve={output_reserve_tokens}, "
            f"window={window_tokens}; no content was truncated"
        )
    return budget
