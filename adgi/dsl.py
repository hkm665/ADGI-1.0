"""Safe JSON Problem DSL compiler. No eval/exec or user-supplied Python."""
from __future__ import annotations
import json
from pathlib import Path
from typing import Any
from .models import Operator, Problem, State

_ALLOWED_TYPES = {"int": int, "float": float, "bool": bool}
_COMPARE = {"eq", "ne", "lt", "le", "gt", "ge"}
_ARITH = {"add", "sub", "mul", "div", "min", "max", "abs"}
_BOOL = {"and", "or"}

class DSLValidationError(ValueError):
    pass

def _fail(path: str, message: str):
    raise DSLValidationError(f"{path}: {message}")

def _check_expr(expr: Any, path: str, variables: dict[str, dict]):
    if isinstance(expr, (int, float, bool)) or expr is None:
        return
    if not isinstance(expr, dict) or len(expr) != 1:
        _fail(path, "expression must be a literal or a one-key object")
    if "var" in expr:
        name = expr["var"]
        if name not in variables: _fail(path + ".var", f"unknown variable {name!r}")
        return
    op = next(iter(expr))
    if op == "not":
        _check_expr(expr[op], path + ".not", variables); return
    if op == "if":
        node = expr[op]
        if not isinstance(node, dict) or set(node) != {"cond", "then", "else"}: _fail(path + ".if", "requires cond/then/else")
        for k in ("cond", "then", "else"): _check_expr(node[k], path + ".if." + k, variables)
        return
    if op not in _COMPARE | _ARITH | _BOOL: _fail(path, f"unsupported operator {op!r}")
    args = expr[op]
    if op == "abs":
        if not isinstance(args, list) or len(args) != 1: _fail(path + ".abs", "args must contain exactly one operand")
    elif not isinstance(args, list) or len(args) < (1 if op in _BOOL else 2): _fail(path + "." + op, "args must be a list with enough operands")
    for i, arg in enumerate(args): _check_expr(arg, f"{path}.{op}[{i}]", variables)

def _eval(expr: Any, env: dict[str, Any]) -> Any:
    if not isinstance(expr, dict): return expr
    if "var" in expr: return env[expr["var"]]
    op, arg = next(iter(expr.items()))
    if op == "not": return not bool(_eval(arg, env))
    if op == "if": return _eval(arg["then"] if _eval(arg["cond"], env) else arg["else"], env)
    vals = [_eval(x, env) for x in arg]
    if op == "eq": return vals[0] == vals[1]
    if op == "ne": return vals[0] != vals[1]
    if op == "lt": return vals[0] < vals[1]
    if op == "le": return vals[0] <= vals[1]
    if op == "gt": return vals[0] > vals[1]
    if op == "ge": return vals[0] >= vals[1]
    if op == "add": return sum(vals)
    if op == "sub": return vals[0] - sum(vals[1:])
    if op == "mul":
        result = 1
        for value in vals: result *= value
        return result
    if op == "div":
        if any(value == 0 for value in vals[1:]): raise DSLValidationError("division by zero")
        result = vals[0]
        for value in vals[1:]: result /= value
        return result
    if op == "abs":
        if len(vals) != 1: raise DSLValidationError("abs requires exactly one operand")
        return abs(vals[0])
    if op == "min": return min(vals)
    if op == "max": return max(vals)
    if op == "and": return all(vals)
    if op == "or": return any(vals)
    raise DSLValidationError(f"unsupported expression operator {op!r}")

def _state_env(state: State, names: list[str]) -> dict[str, Any]:
    return dict(zip(names, state.values))

def compile_spec(spec: dict[str, Any]) -> Problem:
    required = {"problem_id", "title", "state_schema", "initial_state", "goal", "operators"}
    missing = required - set(spec)
    if missing: _fail("$", "missing required fields: " + ", ".join(sorted(missing)))
    schema = spec["state_schema"]
    if not isinstance(schema, dict) or not schema: _fail("$.state_schema", "must be a non-empty object")
    names = list(schema)
    for name, cfg in schema.items():
        if not isinstance(cfg, dict) or cfg.get("type") not in _ALLOWED_TYPES: _fail(f"$.state_schema.{name}", "type must be int, float, or bool")
        if cfg.get("type") == "float" and not {"min", "max"} <= set(cfg): _fail(f"$.state_schema.{name}", "float variables require finite min and max bounds")
        if cfg.get("type") == "float" and (not all(isinstance(cfg[k], (int, float)) and not isinstance(cfg[k], bool) and __import__("math").isfinite(cfg[k]) for k in ("min", "max")) or cfg["min"] > cfg["max"]): _fail(f"$.state_schema.{name}", "float bounds must be finite numeric values with min <= max")
    initial = spec["initial_state"]
    if set(initial) != set(names): _fail("$.initial_state", "keys must exactly match state_schema")
    for name, cfg in schema.items():
        value = initial[name]; typ = _ALLOWED_TYPES[cfg["type"]]
        if cfg["type"] == "float":
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not __import__("math").isfinite(value): _fail(f"$.initial_state.{name}", "must be a finite number")
            initial[name] = float(value)
        elif type(value) is not typ: _fail(f"$.initial_state.{name}", f"must be {cfg['type']}")
        if "min" in cfg and value < cfg["min"] or "max" in cfg and value > cfg["max"]: _fail(f"$.initial_state.{name}", "outside declared bounds")
    _check_expr(spec["goal"], "$.goal", schema)
    invariants = spec.get("invariants", [])
    if not isinstance(invariants, list): _fail("$.invariants", "must be a list of state predicates")
    for i, invariant in enumerate(invariants):
        _check_expr(invariant, f"$.invariants[{i}]", schema)
    initial_env = dict(initial)
    for i, invariant in enumerate(invariants):
        if not bool(_eval(invariant, initial_env)):
            _fail(f"$.invariants[{i}]", "initial state violates invariant")
    ops = []
    if not isinstance(spec["operators"], list) or not spec["operators"]: _fail("$.operators", "must be a non-empty list")
    seen = set()
    for i, raw in enumerate(spec["operators"]):
        path = f"$.operators[{i}]"
        if not isinstance(raw, dict) or not {"name", "precondition", "effects"} <= set(raw): _fail(path, "requires name, precondition, effects")
        cost = raw.get("cost", 1)
        if type(cost) not in (int, float) or cost <= 0 or cost == float("inf") or cost != cost:
            _fail(path + ".cost", "must be a finite positive number")
        name = raw["name"]
        if not isinstance(name, str) or not name or name in seen: _fail(path + ".name", "must be a unique non-empty string")
        seen.add(name)
        _check_expr(raw["precondition"], path + ".precondition", schema)
        if not isinstance(raw["effects"], list) or not raw["effects"]: _fail(path + ".effects", "must be a non-empty list")
        effects = []
        for j, effect in enumerate(raw["effects"]):
            ep = f"{path}.effects[{j}]"
            if not isinstance(effect, dict) or set(effect) != {"var", "value"}: _fail(ep, "requires exactly var and value")
            var = effect["var"]
            if var not in schema: _fail(ep + ".var", f"unknown variable {var!r}")
            _check_expr(effect["value"], ep + ".value", schema)
            effects.append((var, effect["value"]))
        def _candidate(s, eff=tuple(effects), op_name=name):
            original = _state_env(s, names)
            updates = {var: _eval(expr, original) for var, expr in eff}
            env = original.copy()
            for var, value in updates.items():
                cfg = schema[var]; typ = _ALLOWED_TYPES[cfg["type"]]
                if cfg["type"] == "float":
                    if isinstance(value, bool) or not isinstance(value, (int, float)) or not __import__("math").isfinite(value): raise ValueError(f"operator {op_name}: effect for {var} must produce a finite number")
                    value = float(value)
                elif type(value) is not typ: raise ValueError(f"operator {op_name}: effect for {var} produced wrong type")
                if ("min" in cfg and value < cfg["min"]) or ("max" in cfg and value > cfg["max"]): raise ValueError(f"operator {op_name}: effect for {var} outside bounds")
                env[var] = value
            return env
        def pre(s, expr=raw["precondition"], candidate_fn=_candidate, invs=tuple(invariants)):
            if not bool(_eval(expr, _state_env(s, names))): return False
            try: candidate = candidate_fn(s)
            except (TypeError, ValueError, KeyError): return False
            return all(bool(_eval(inv, candidate)) for inv in invs)
        def trans(s, candidate_fn=_candidate):
            env = candidate_fn(s)
            return State(tuple(env[n] for n in names))
        ops.append(Operator(name, pre, trans, raw.get("description", ""), float(cost)))
    search = spec.get("search", {})
    max_depth = search.get("max_depth", 30)
    if type(max_depth) is not int or max_depth < 0: _fail("$.search.max_depth", "must be a non-negative integer")
    max_nodes = search.get("max_nodes", 100000)
    strategy = search.get("strategy", "breadth_first")
    if strategy not in {"breadth_first", "uniform_cost"}: _fail("$.search.strategy", "must be breadth_first or uniform_cost")
    if type(max_nodes) is not int or max_nodes < 1: _fail("$.search.max_nodes", "must be a positive integer")
    def goal(s): return bool(_eval(spec["goal"], _state_env(s, names)))
    # Metadata preserves the source-level contract for inspection and later independent replay.
    return Problem(spec["problem_id"], spec["title"], State(tuple(initial[n] for n in names)), goal, tuple(ops), max_depth, {"state_variables": names, "state_schema": schema, "dsl": spec, "max_nodes": max_nodes, "search_strategy": strategy})

def load_problem(path: str | Path) -> Problem:
    path = Path(path)
    try:
        with path.open("r", encoding="utf-8") as f: spec = json.load(f)
    except json.JSONDecodeError as e: raise DSLValidationError(f"{path}:{e.lineno}:{e.colno}: invalid JSON: {e.msg}") from e
    if not isinstance(spec, dict): _fail("$", "top-level JSON value must be an object")
    return compile_spec(spec)
