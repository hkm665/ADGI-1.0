"""Verified episodic experience retrieval and guarded plan transfer.

Past runs are suggestions, never trusted answers: every recalled sequence is
reconstructed under the current problem and must pass the current verifier.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

from .models import Plan, Problem, State


class ExperienceMemory:
    def __init__(self, path: str | Path):
        self.path = Path(path)

    def sequences(self, problem: Problem, limit: int = 20) -> list[tuple[str, ...]]:
        if not self.path.exists() or limit <= 0:
            return []
        available = {op.name for op in problem.operators}
        found: list[tuple[str, ...]] = []
        seen: set[tuple[str, ...]] = set()
        try:
            lines = self.path.read_text(encoding="utf-8").splitlines()
        except OSError:
            return []
        # Recent successful experiences are considered first.
        for line in reversed(lines):
            try:
                item: dict[str, Any] = json.loads(line)
            except (json.JSONDecodeError, TypeError):
                continue
            if item.get("verification", {}).get("valid") is not True:
                continue
            raw = item.get("plan")
            if not isinstance(raw, list) or not raw or len(raw) > problem.max_depth:
                continue
            if not all(isinstance(name, str) and name in available for name in raw):
                continue
            sequence = tuple(raw)
            if sequence in seen:
                continue
            seen.add(sequence)
            found.append(sequence)
            if len(found) >= limit:
                break
        return found


def reconstruct_candidate(problem: Problem, sequence: Iterable[str]) -> Plan | None:
    """Rebuild a recalled sequence against the current compiled problem."""
    by_name = {operator.name: operator for operator in problem.operators}
    state = problem.initial
    states = [state]
    names = tuple(sequence)
    if len(names) > problem.max_depth:
        return None
    try:
        for name in names:
            operator = by_name.get(name)
            if operator is None or not operator.precondition(state):
                return None
            state = operator.transition(state)
            states.append(state)
    except (ValueError, TypeError, KeyError, IndexError):
        return None
    # Sum per occurrence, not per unique operator.
    by_name = {operator.name: operator for operator in problem.operators}
    total_cost = sum(by_name[name].cost for name in names)
    return Plan(problem.problem_id, names, tuple(states), 0, total_cost)
