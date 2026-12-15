from __future__ import annotations
from .models import Plan, Problem, State


def execute_plan(problem: Problem, plan: Plan) -> State:
    if plan.problem_id != problem.problem_id:
        raise ValueError("Plan/problem ID mismatch")
    state = problem.initial
    operators = {op.name: op for op in problem.operators}
    for name in plan.operator_names:
        if name not in operators:
            raise ValueError(f"Unknown operator: {name}")
        op = operators[name]
        if not op.precondition(state):
            raise ValueError(f"Precondition failed for operator: {name}")
        state = op.transition(state)
    return state
