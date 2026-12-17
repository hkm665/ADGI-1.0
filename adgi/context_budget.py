"""Exact token accounting for a complete serialized ADGI request."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Any

CANONICAL_CONTEXT_WINDOW_TOKENS = 256 * 1024
FIRST_STABLE_CONTEXT_MILESTONE_TOKENS = 128 * 1024

class ContextBudgetError(ValueError):
    """The complete serialized request does not fit its token budget."""

@dataclass(frozen=True)
class ContextBudget:
    window_tokens: int
    prompt_tokens: int
    output_reserve_tokens: int
    @property
    def total_reserved_tokens(self) -> int:
        return self.prompt_tokens + self.output_reserve_tokens
    @property
    def remaining_prompt_tokens(self) -> int:
        return self.window_tokens - self.total_reserved_tokens

def calculate_context_budget_from_token_count(
    prompt_tokens: int,
    *,
    window_tokens: int = CANONICAL_CONTEXT_WINDOW_TOKENS,
    output_reserve_tokens: int = 8192,
) -> ContextBudget:
    """Validate an already-tokenized complete prompt without tokenizing it again."""
    for name, value in (("prompt_tokens", prompt_tokens),
                        ("window_tokens", window_tokens),
                        ("output_reserve_tokens", output_reserve_tokens)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ContextBudgetError(name + " must be a non-negative integer")
    if window_tokens <= 0:
        raise ContextBudgetError("window_tokens must be positive")
    if output_reserve_tokens >= window_tokens:
        raise ContextBudgetError("output_reserve_tokens must be smaller than window_tokens")
    budget = ContextBudget(window_tokens, prompt_tokens, output_reserve_tokens)
    if budget.total_reserved_tokens > window_tokens:
        raise ContextBudgetError(
            "complete serialized request exceeds context window: prompt="
            + str(prompt_tokens) + ", output_reserve=" + str(output_reserve_tokens)
            + ", window=" + str(window_tokens) + "; no content was truncated"
        )
    return budget


def calculate_context_budget(tokenizer: Any, *, serialized_prompt: str,
                             window_tokens: int = CANONICAL_CONTEXT_WINDOW_TOKENS,
                             output_reserve_tokens: int = 8192) -> ContextBudget:
    """Count the exact fully serialized prompt; never truncate or summarize.

    Callers must serialize system instructions, history, current input, retrieved
    memory, tool schemas/results and all role/separator tokens before calling.
    Counting sections independently is unsafe for BPE tokenizers because merges
    across boundaries and framing tokens change the true total.
    """
    if not isinstance(serialized_prompt, str):
        raise TypeError("serialized_prompt must be str")
    ids = tokenizer.encode(serialized_prompt, add_bos=False, add_eos=False)
    return calculate_context_budget_from_token_count(
        len(ids), window_tokens=window_tokens,
        output_reserve_tokens=output_reserve_tokens,
    )
