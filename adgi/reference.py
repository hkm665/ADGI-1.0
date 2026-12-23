"""Independent, deliberately small reference interpreter for DSL verification.

This module does not call the planner's compiled Python callables. It interprets
source-level JSON expressions directly with a separate implementation.
"""
from __future__ import annotations
from typing import Any


class ReferenceExecutionError(ValueError):
    pass


def _value(node: Any, state: dict[str, Any]) -> Any:
    if not isinstance(node, dict):
        return node
    if set(node) == {"var"}:
        key = node["var"]
        if key not in state:
            raise ReferenceExecutionError(f"unknown variable: {key}")
        return state[key]
    if len(node) != 1:
        raise ReferenceExecutionError("malformed expression")
    operator, payload = next(iter(node.items()))
    if operator == "not":
        return not bool(_value(payload, state))
    if operator == "if":
        branch = "then" if _value(payload["cond"], state) else "else"
        return _value(payload[branch], state)
    values = [_value(item, state) for item in payload]
    if operator == "eq": return values[0] == values[1]
    if operator == "ne": return values[0] != values[1]
    if operator == "lt": return values[0] < values[1]
    if operator == "le": return values[0] <= values[1]
    if operator == "gt": return values[0] > values[1]
    if operator == "ge": return values[0] >= values[1]
    if operator == "add": return sum(values)
    if operator == "sub": return values[0] - sum(values[1:])
    if operator == "mul":
        result = 1
        for value in values: result *= value
        return result
    if operator == "div":
        if any(value == 0 for value in values[1:]): raise ReferenceExecutionError("division by zero")
        result = values[0]
        for value in values[1:]: result /= value
        return result
    if operator == "abs": return abs(values[0])
    if operator == "min": return min(values)
    if operator == "max": return max(values)
    if operator == "and": return all(bool(v) for v in values)
    if operator == "or": return any(bool(v) for v in values)
    raise ReferenceExecutionError(f"unsupported operator: {operator}")


def _check_state(state: dict[str, Any], schema: dict[str, Any], where: str) -> None:
    if set(state) != set(schema):
        raise ReferenceExecutionError(f"{where}: state keys do not match schema")
    for key, definition in schema.items():
        value = state[key]
        expected = {"int": int, "float": float, "bool": bool}[definition["type"]]
        valid_float = definition["type"] == "float" and not isinstance(value, bool) and isinstance(value, (int, float)) and __import__("math").isfinite(value)
        if not (valid_float if definition["type"] == "float" else type(value) is expected):
            raise ReferenceExecutionError(f"{where}: {key} has wrong type")
        if "min" in definition and value < definition["min"]:
            raise ReferenceExecutionError(f"{where}: {key} below minimum")
        if "max" in definition and value > definition["max"]:
            raise ReferenceExecutionError(f"{where}: {key} above maximum")


def replay_source_spec(spec: dict[str, Any], operator_names: tuple[str, ...]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Replay by interpreting the original DSL contract, not compiled callables."""
    schema = spec["state_schema"]
    state = dict(spec["initial_state"])
    _check_state(state, schema, "initial state")
    invariants = spec.get("invariants", [])
    for index, invariant in enumerate(invariants):
        if not bool(_value(invariant, state)):
            raise ReferenceExecutionError(f"initial state violates invariant {index}")
    by_name = {item["name"]: item for item in spec["operators"]}
    audit: list[dict[str, Any]] = [{"check": "reference_initial_state", "passed": True, "state": dict(state)}]
    total_cost = 0.0
    for index, name in enumerate(operator_names, 1):
        action = by_name.get(name)
        if action is None:
            raise ReferenceExecutionError(f"unknown operator at step {index}: {name}")
        if not bool(_value(action["precondition"], state)):
            raise ReferenceExecutionError(f"precondition failed at step {index}: {name}")
        action_cost = action.get("cost", 1)
        if type(action_cost) not in (int, float) or action_cost <= 0:
            raise ReferenceExecutionError(f"invalid operator cost at step {index}: {name}")
        total_cost += float(action_cost)
        # All right-hand sides see the same pre-transition state (parallel effects).
        updates = {effect["var"]: _value(effect["value"], state) for effect in action["effects"]}
        next_state = dict(state)
        next_state.update(updates)
        _check_state(next_state, schema, f"step {index}")
        for invariant_index, invariant in enumerate(invariants):
            if not bool(_value(invariant, next_state)):
                raise ReferenceExecutionError(f"invariant {invariant_index} violated at step {index}")
        audit.append({"check": "reference_transition", "step": index, "operator": name,
                      "passed": True, "from": dict(state), "to": dict(next_state)})
        state = next_state
    goal = bool(_value(spec["goal"], state))
    audit.append({"check": "reference_goal", "passed": goal, "state": dict(state)})
    if not goal:
        raise ReferenceExecutionError("final state does not satisfy source-level goal")
    audit.append({"check": "reference_total_cost", "passed": True, "total_cost": total_cost})
    return state, audit
