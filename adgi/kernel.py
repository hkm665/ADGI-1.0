"""Small, explicit D/C/T kernel interfaces.

These are software-level abstractions, not claims that D/C/T are proven
irreducible mathematical primitives.
"""
from __future__ import annotations
from typing import Callable, TypeVar

T = TypeVar("T")


def distinguish(left: T, right: T, predicate: Callable[[T, T], bool] | None = None) -> bool | None:
    """Return whether two values are distinguishable under a supplied test.

    None means no comparison rule was supplied (unknown), not equal.
    """
    if predicate is None:
        return None
    return bool(predicate(left, right))


def construct(*parts: T) -> tuple[T, ...]:
    """Construct a composite structure while preserving part order."""
    return tuple(parts)


def transform(value: T, operation: Callable[[T], T]) -> T:
    """Apply one explicitly supplied transformation."""
    return operation(value)
