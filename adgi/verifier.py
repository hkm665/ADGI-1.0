from __future__ import annotations
from .models import Plan, Problem, VerificationResult
from .reference import ReferenceExecutionError, replay_source_spec


def verify_plan(problem: Problem, plan: Plan) -> VerificationResult:
    """Verify by independently interpreting the original DSL source contract.

    Unlike the planner/executor, this path does not call compiled Operator
    precondition/transition callables. It also checks the planner's state trace
    against the independently replayed trace.
    """
    checks: list[dict] = []
    if plan.problem_id != problem.problem_id:
        return VerificationResult("rejected", False, checks, "problem ID mismatch")
    spec = problem.metadata.get("dsl")
    if not isinstance(spec, dict):
        return VerificationResult("unknown", False, checks, "source DSL contract unavailable")
    try:
        final_named, audit = replay_source_spec(spec, plan.operator_names)
        checks.extend(audit)
        names = problem.metadata["state_variables"]
        expected_trace = [tuple(spec["initial_state"][name] for name in names)]
        for item in audit:
            if item.get("check") == "reference_transition":
                expected_trace.append(tuple(item["to"][name] for name in names))
        if len(plan.states) != len(expected_trace):
            checks.append({"check": "planner_trace_length", "passed": False,
                           "expected": len(expected_trace), "actual": len(plan.states)})
            return VerificationResult("rejected", False, checks, "planner trace length differs from independent replay")
        for index, (reported, expected) in enumerate(zip(plan.states, expected_trace)):
            if reported.values != expected:
                checks.append({"check": "planner_trace_consistency", "step": index, "passed": False,
                               "planner_state": list(reported.values), "reference_state": list(expected)})
                return VerificationResult("rejected", False, checks, f"planner trace differs from independent replay at state {index}")
        checks.append({"check": "planner_trace_consistency", "passed": True, "states_checked": len(expected_trace)})
        cost_record = next((item for item in audit if item.get("check") == "reference_total_cost"), None)
        if cost_record is None or abs(float(plan.total_cost) - float(cost_record["total_cost"])) > 1e-9:
            checks.append({"check": "plan_cost_consistency", "passed": False, "reported": plan.total_cost,
                           "reference": None if cost_record is None else cost_record["total_cost"]})
            return VerificationResult("rejected", False, checks, "plan cost differs from independent source replay")
        checks.append({"check": "plan_cost_consistency", "passed": True, "total_cost": plan.total_cost})
        return VerificationResult("validated", True, checks, "independent source-level replay satisfied goal and cost")
    except (ReferenceExecutionError, KeyError, TypeError, ValueError, IndexError) as exc:
        checks.append({"check": "independent_replay", "passed": False, "reason": str(exc)})
        return VerificationResult("rejected", False, checks, str(exc))
