from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any, Callable


@dataclass(frozen=True)
class State:
    values: tuple[int | float | bool, ...]

    def to_dict(self) -> dict[str, Any]:
        return {"values": list(self.values)}


@dataclass(frozen=True)
class Operator:
    name: str
    precondition: Callable[[State], bool] = field(compare=False, repr=False)
    transition: Callable[[State], State] = field(compare=False, repr=False)
    description: str = ""
    cost: float = 1.0


@dataclass(frozen=True)
class Problem:
    problem_id: str
    title: str
    initial: State
    goal_test: Callable[[State], bool] = field(compare=False, repr=False)
    operators: tuple[Operator, ...]
    max_depth: int = 20
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Plan:
    problem_id: str
    operator_names: tuple[str, ...]
    states: tuple[State, ...]
    expanded_nodes: int
    total_cost: float = 0.0

    @property
    def steps(self) -> int:
        return len(self.operator_names)


@dataclass
class VerificationResult:
    status: str
    valid: bool
    checks: list[dict[str, Any]]
    reason: str


@dataclass
class RunRecord:
    problem_id: str
    title: str
    initial_state: dict[str, Any]
    plan: list[str]
    final_state: dict[str, Any] | None
    verification: dict[str, Any]
    metrics: dict[str, Any]
    capability_status: str = "candidate"
    source_spec: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
