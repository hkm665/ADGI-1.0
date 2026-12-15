"""Bounded constant-delta operator induction from observed state transitions.

This is an explicit, narrow hypothesis class. A generated operator is only a
candidate; held-out examples are required before it is marked validated.
"""
from __future__ import annotations

from copy import deepcopy
from typing import Any

from .dsl import compile_spec, DSLValidationError


class InductionError(ValueError):
    pass


def _validate_observation(observation: Any, schema: dict[str, Any], where: str) -> tuple[dict, dict]:
    if not isinstance(observation, dict) or set(observation) != {"before", "after"}:
        raise InductionError(f"{where}: each observation requires before and after objects")
    before, after = observation["before"], observation["after"]
    if not isinstance(before, dict) or not isinstance(after, dict):
        raise InductionError(f"{where}: before and after must be objects")
    if set(before) != set(schema) or set(after) != set(schema):
        raise InductionError(f"{where}: state keys must exactly match schema")
    for side, state in (("before", before), ("after", after)):
        for name, definition in schema.items():
            value = state[name]
            expected = int if definition.get("type") == "int" else bool
            if type(value) is not expected:
                raise InductionError(f"{where}.{side}.{name}: wrong value type")
            if "min" in definition and value < definition["min"]:
                raise InductionError(f"{where}.{side}.{name}: below schema minimum")
            if "max" in definition and value > definition["max"]:
                raise InductionError(f"{where}.{side}.{name}: above schema maximum")
    return before, after


def induce_constant_delta_operator(dataset: dict[str, Any]) -> dict[str, Any]:
    """Infer a per-variable constant delta and test it on held-out transitions."""
    if not isinstance(dataset, dict) or not isinstance(dataset.get("state_schema"), dict):
        raise InductionError("$: state_schema object is required")
    schema = dataset["state_schema"]
    if not schema or any(not isinstance(cfg, dict) or cfg.get("type") != "int" for cfg in schema.values()):
        raise InductionError("$.state_schema: this induction version supports non-empty integer-only state schemas")
    for variable, definition in schema.items():
        for bound in ("min", "max"):
            if bound in definition and type(definition[bound]) is not int:
                raise InductionError(f"$.state_schema.{variable}.{bound}: must be an integer")
        if "min" in definition and "max" in definition and definition["min"] > definition["max"]:
            raise InductionError(f"$.state_schema.{variable}: min cannot exceed max")
    training = dataset.get("training")
    validation = dataset.get("validation")
    if not isinstance(training, list) or len(training) < 2:
        raise InductionError("$.training: at least two observations are required")
    if not isinstance(validation, list) or not validation:
        raise InductionError("$.validation: at least one held-out observation is required")

    deltas: dict[str, int] = {}
    for index, item in enumerate(training):
        before, after = _validate_observation(item, schema, f"$.training[{index}]")
        current = {name: after[name] - before[name] for name in schema}
        if index == 0:
            deltas = current
        elif current != deltas:
            raise InductionError(f"$.training[{index}]: transition does not match the constant-delta hypothesis")

    changed = {name: delta for name, delta in deltas.items() if delta != 0}
    if not changed:
        raise InductionError("training observations contain no state change")

    effects = []
    safe_conditions = []
    for name, delta in changed.items():
        effects.append({"var": name, "value": {"add": [{"var": name}, delta]}})
        definition = schema[name]
        if delta > 0 and "max" in definition:
            safe_conditions.append({"le": [{"add": [{"var": name}, delta]}, definition["max"]]})
        elif delta < 0 and "min" in definition:
            safe_conditions.append({"ge": [{"add": [{"var": name}, delta]}, definition["min"]]})

    precondition: Any = True
    if len(safe_conditions) == 1:
        precondition = safe_conditions[0]
    elif safe_conditions:
        precondition = {"and": safe_conditions}

    name = dataset.get("operator_name", "induced_constant_delta")
    if not isinstance(name, str) or not name:
        raise InductionError("$.operator_name: must be a non-empty string")
    candidate = {
        "name": name,
        "description": f"Induced constant-delta candidate from {len(training)} training observations; requires independent validation.",
        "precondition": precondition,
        "effects": effects,
    }

    # Compile through the production DSL validator; never create executable code.
    validation_spec = {
        "problem_id": "induction.validation", "title": "induction validation",
        "state_schema": schema,
        "initial_state": training[0]["before"],
        "goal": True,
        "operators": [candidate],
    }
    try:
        problem = compile_spec(validation_spec)
    except (DSLValidationError, KeyError, TypeError) as exc:
        raise InductionError(f"candidate failed DSL validation: {exc}") from exc
    operator = problem.operators[0]

    checks = []
    passed = True
    for index, item in enumerate(validation):
        before, after = _validate_observation(item, schema, f"$.validation[{index}]")
        env_state = tuple(before[name] for name in schema)
        from .models import State
        state = State(env_state)
        try:
            applicable = operator.precondition(state)
            predicted = operator.transition(state) if applicable else None
            predicted_map = dict(zip(schema, predicted.values)) if predicted is not None else None
            ok = predicted_map == after
        except (ValueError, TypeError, KeyError, IndexError):
            applicable, predicted_map, ok = False, None, False
        checks.append({"index": index, "applicable": bool(applicable), "predicted": predicted_map,
                       "observed": after, "passed": bool(ok)})
        passed = passed and bool(ok)

    return {
        "candidate": candidate,
        "hypothesis": {"class": "constant_integer_delta", "deltas": changed,
                       "training_examples": len(training)},
        "validation": {"status": "validated_on_held_out_examples" if passed else "rejected",
                       "passed": passed, "examples": checks},
        "limitations": [
            "Only constant integer deltas are considered; this is not open-ended algorithm invention.",
            "Held-out examples test consistency but do not prove the rule is universally true.",
            "The candidate must still be reviewed and registered in the target problem's DSL."
        ]
    }
