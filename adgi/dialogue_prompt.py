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
