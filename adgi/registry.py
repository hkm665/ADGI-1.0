"""Runtime registry for declarative operator definitions."""
from __future__ import annotations
from copy import deepcopy
from typing import Any
from .dsl import compile_spec, DSLValidationError


class OperatorRegistry:
    """A validated, mutable registry backed by source-level operator specs.

    Registration validates the complete candidate problem before committing,
    so a malformed operator cannot partially mutate the live registry.
    """
    def __init__(self, problem_spec: dict[str, Any]):
        self._base = deepcopy(problem_spec)
        self._operators = {item["name"]: deepcopy(item) for item in problem_spec["operators"]}
        self._validate()

    def _candidate(self) -> dict[str, Any]:
        candidate = deepcopy(self._base)
        candidate["operators"] = [deepcopy(v) for v in self._operators.values()]
        return candidate

    def _validate(self) -> None:
        compile_spec(self._candidate())

    def register(self, operator_spec: dict[str, Any]) -> None:
        name = operator_spec.get("name") if isinstance(operator_spec, dict) else None
        if not isinstance(name, str) or not name:
            raise DSLValidationError("operator.name: must be a non-empty string")
        if name in self._operators:
            raise DSLValidationError(f"operator.name: duplicate operator {name!r}")
        self._operators[name] = deepcopy(operator_spec)
        try:
            self._validate()
        except Exception:
            del self._operators[name]
            raise

    def unregister(self, name: str) -> None:
        if name not in self._operators:
            raise KeyError(f"unknown operator: {name}")
        old = self._operators.pop(name)
        try:
            self._validate()
        except Exception:
            self._operators[name] = old
            raise

    def names(self) -> tuple[str, ...]:
        return tuple(self._operators)

    def export_spec(self) -> dict[str, Any]:
        return self._candidate()

    def compile_problem(self):
        return compile_spec(self._candidate())
