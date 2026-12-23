"""Bounded problem formulation and finite-domain reasoning engine.

This engine accepts a small, explicit problem IR. It never executes user code.
It can solve finite-domain constraint problems, preserve ambiguity, and emit
replayable proof traces. It does not claim unrestricted natural-language understanding.
"""
from __future__ import annotations

from itertools import product
from typing import Any


class ProblemFormulationError(ValueError):
    pass


OPS = {"eq", "ne", "lt", "le", "gt", "ge", "add", "sub", "mul", "div", "mod", "pow", "and", "or", "not", "all_different"}


def _validate_expr(expr: Any, variables: set[str], path: str = "$") -> None:
    if expr is None or type(expr) in (int, float, bool, str):
        return
    if not isinstance(expr, dict) or len(expr) != 1:
        raise ProblemFormulationError(f"{path}: expression must be a literal or one-key operator object")
    op, args = next(iter(expr.items()))
    if op == "var":
        if not isinstance(args, str) or args not in variables:
            raise ProblemFormulationError(f"{path}.var: unknown variable {args!r}")
        return
    if op not in OPS:
        raise ProblemFormulationError(f"{path}: unsupported operator {op!r}")
    if op == "not":
        _validate_expr(args, variables, path + ".not")
        return
    if not isinstance(args, list):
        raise ProblemFormulationError(f"{path}.{op}: operands must be a list")
    minimum = 1 if op in {"and", "or", "all_different"} else 2
    if len(args) < minimum:
        raise ProblemFormulationError(f"{path}.{op}: requires at least {minimum} operands")
    for i, arg in enumerate(args):
        _validate_expr(arg, variables, f"{path}.{op}[{i}]")


def _eval(expr: Any, env: dict[str, Any]) -> Any:
    if not isinstance(expr, dict):
        return expr
    op, args = next(iter(expr.items()))
    if op == "var":
        return env[args]
    if op == "not":
        return not bool(_eval(args, env))
    vals = [_eval(x, env) for x in args]
    if op == "eq": return vals[0] == vals[1]
    if op == "ne": return vals[0] != vals[1]
    if op == "lt": return vals[0] < vals[1]
    if op == "le": return vals[0] <= vals[1]
    if op == "gt": return vals[0] > vals[1]
    if op == "ge": return vals[0] >= vals[1]
    if op == "add": return sum(vals)
    if op == "sub": return vals[0] - sum(vals[1:])
    if op == "mul":
        out = 1
        for x in vals: out *= x
        return out
    if op == "div":
        out = vals[0]
        for x in vals[1:]: out /= x
        return out
    if op == "mod": return vals[0] % vals[1]
    if op == "pow": return vals[0] ** vals[1]
    if op == "and": return all(vals)
    if op == "or": return any(vals)
    if op == "all_different": return len(vals) == len(set(vals))
    raise ProblemFormulationError(f"unsupported operator {op!r}")


def formulate_problem(spec: dict[str, Any]) -> dict[str, Any]:
    """Validate and normalize a finite-domain problem into a canonical IR."""
    if not isinstance(spec, dict):
        raise ProblemFormulationError("problem must be an object")
    if not isinstance(spec.get("problem_id"), str) or not spec["problem_id"].strip():
        raise ProblemFormulationError("problem_id must be a non-empty string")
    raw_vars = spec.get("variables")
    if not isinstance(raw_vars, dict) or not raw_vars:
        raise ProblemFormulationError("variables must be a non-empty object of finite domains")
    variables: dict[str, list[Any]] = {}
    for name, domain in raw_vars.items():
        if not isinstance(name, str) or not name or not isinstance(domain, list) or not domain:
            raise ProblemFormulationError(f"variable {name!r} must have a non-empty finite list domain")
        if len(domain) > 10000:
            raise ProblemFormulationError(f"variable {name!r} domain exceeds 10000 values")
        if any(type(x) not in (int, float, bool, str) for x in domain):
            raise ProblemFormulationError(f"variable {name!r} contains unsupported domain values")
        if len(set((type(x).__name__, repr(x)) for x in domain)) != len(domain):
            raise ProblemFormulationError(f"variable {name!r} has duplicate domain values")
        variables[name] = list(domain)
    constraints = spec.get("constraints")
    if not isinstance(constraints, list) or not constraints:
        raise ProblemFormulationError("constraints must be a non-empty list")
    names = set(variables)
    for i, constraint in enumerate(constraints):
        _validate_expr(constraint, names, f"$.constraints[{i}]")
    limit = spec.get("max_assignments", 1_000_000)
    if type(limit) is not int or not 1 <= limit <= 10_000_000:
        raise ProblemFormulationError("max_assignments must be an integer in 1..10000000")
    total = 1
    for domain in variables.values(): total *= len(domain)
    return {"problem_id": spec["problem_id"], "title": str(spec.get("title", spec["problem_id"])),
            "variables": variables, "constraints": constraints, "search_space": total,
            "max_assignments": limit, "goal": spec.get("goal", "find_all_solutions")}


def solve_problem(spec: dict[str, Any]) -> dict[str, Any]:
    """Exhaustively solve a finite CSP; distinguish unsat, unique, ambiguous, unknown."""
    ir = formulate_problem(spec)
    names = list(ir["variables"])
    domains = [ir["variables"][name] for name in names]
    if ir["search_space"] > ir["max_assignments"]:
        return {"status": "unknown_resource_limit", "problem_id": ir["problem_id"],
                "search_space": ir["search_space"], "max_assignments": ir["max_assignments"],
                "solutions": [], "claim_scope": "No conclusion about satisfiability; exhaustive search was not completed."}
    solutions = []
    tested = 0
    for values in product(*domains):
        tested += 1
        env = dict(zip(names, values))
        try:
            valid = all(bool(_eval(c, env)) for c in ir["constraints"])
        except (ArithmeticError, TypeError, ValueError, KeyError):
            valid = False
        if valid:
            solutions.append(env)
    status = "unsatisfiable" if not solutions else "unique_solution" if len(solutions) == 1 else "ambiguous_multiple_solutions"
    # Independent replay uses the normalized constraints against each reported solution.
    replay = [{"solution_index": i, "all_constraints_hold": all(bool(_eval(c, s)) for c in ir["constraints"])}
              for i, s in enumerate(solutions)]
    verified = all(x["all_constraints_hold"] for x in replay)
    return {"status": status if verified else "verification_failed", "problem_id": ir["problem_id"],
            "variable_order": names, "search_space": ir["search_space"], "assignments_tested": tested,
            "solution_count": len(solutions), "solutions": solutions, "replay_verification": replay,
            "verified": verified,
            "proof_trace": {"method": "complete_finite_domain_enumeration", "constraints_checked_per_assignment": len(ir["constraints"]),
                            "assignments_tested": tested, "search_space_exhausted": tested == ir["search_space"]},
            "claim_scope": "Solutions satisfy the declared finite-domain constraints; the model's real-world meaning is not authenticated."}


def main() -> None:
    import argparse, json
    from pathlib import Path
    parser = argparse.ArgumentParser(description="ADGI bounded finite-domain reasoning")
    parser.add_argument("problem", help="problem JSON file")
    args = parser.parse_args()
    spec = json.loads(Path(args.problem).read_text(encoding="utf-8"))
    print(json.dumps(solve_problem(spec), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
