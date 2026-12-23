"""Fail-closed compiler from reviewed NLP candidates to finite-domain CSP proposals.

This compiler is deliberately narrow: it accepts only explicit comparison
constraints over caller-supplied trusted finite domains. It never authenticates
model claims, chooses capabilities, mutates world state, or executes a solver.
"""
from __future__ import annotations

import hashlib
import json
import math
from typing import Any, Mapping


class TaskCandidateCompileError(ValueError):
    """The candidate cannot be compiled without guessing or losing semantics."""


_ALLOWED_OPERATORS = {"eq", "ne", "lt", "le", "gt", "ge"}
_NUMERIC = (int, float)


def _canonical_digest(value: Mapping[str, Any]) -> str:
    payload = {key: item for key, item in value.items() if key != "candidate_digest"}
    try:
        encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True,
                             separators=(",", ":"), allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise TaskCandidateCompileError("candidate is not canonical finite JSON") from exc
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _validate_domains(domains: Any) -> dict[str, list[Any]]:
    if not isinstance(domains, Mapping) or not domains:
        raise TaskCandidateCompileError("trusted_domains must be a non-empty object")
    normalized: dict[str, list[Any]] = {}
    for name, values in domains.items():
        if not isinstance(name, str) or not name.strip():
            raise TaskCandidateCompileError("domain variable names must be non-empty strings")
        if not isinstance(values, list) or not values:
            raise TaskCandidateCompileError(f"trusted domain {name!r} must be a non-empty list")
        if len(values) > 10000:
            raise TaskCandidateCompileError(f"trusted domain {name!r} exceeds 10000 values")
        for value in values:
            if type(value) not in (int, float, bool, str):
                raise TaskCandidateCompileError(
                    f"trusted domain {name!r} contains a non-primitive value")
            if isinstance(value, float) and not math.isfinite(value):
                raise TaskCandidateCompileError(
                    f"trusted domain {name!r} contains a non-finite number")
        signatures = [(type(value).__name__, repr(value)) for value in values]
        if len(signatures) != len(set(signatures)):
            raise TaskCandidateCompileError(f"trusted domain {name!r} contains duplicate values")
        value_types = {type(value) for value in values}
        if len(value_types) != 1:
            raise TaskCandidateCompileError(
                f"trusted domain {name!r} must use one consistent primitive type")
        normalized[name] = list(values)
    return normalized


def compile_task_candidate_to_csp(
    candidate: Mapping[str, Any],
    *,
    problem_id: str,
    trusted_domains: Mapping[str, list[Any]],
    max_assignments: int = 1_000_000,
) -> dict[str, Any]:
    """Compile supported candidate constraints into a review-only CSP proposal.

    Supported frame contract:
      {"kind":"comparison","variable":"x","operator":"ge","value":3}

    Every variable domain is supplied by the trusted caller, not inferred from
    model text. If any candidate constraint is unsupported, conflicting,
    malformed, or out of domain/type, the entire compilation is rejected.
    """
    if not isinstance(candidate, Mapping):
        raise TaskCandidateCompileError("candidate must be an object")
    if candidate.get("schema") != "adgi-task-model-candidate-v1":
        raise TaskCandidateCompileError("unsupported TaskCandidate schema")
    if candidate.get("review_status") != "awaiting_user_confirmation":
        raise TaskCandidateCompileError("candidate must be clarification-free and awaiting confirmation")
    if candidate.get("unresolved_slots") != []:
        raise TaskCandidateCompileError("candidate has unresolved slots; clarify before compilation")
    provenance = candidate.get("provenance")
    if not isinstance(provenance, Mapping):
        raise TaskCandidateCompileError("candidate provenance is required")
    if provenance.get("source") != "persisted_user_input":
        raise TaskCandidateCompileError("candidate must be bound to persisted user input")
    source_text = candidate.get("source_text")
    source_text_digest = provenance.get("source_text_digest")
    if not isinstance(source_text, str) or not source_text.strip():
        raise TaskCandidateCompileError("candidate source_text must be a non-empty persisted utterance")
    if not isinstance(source_text_digest, str) or hashlib.sha256(
        source_text.encode("utf-8")
    ).hexdigest() != source_text_digest:
        raise TaskCandidateCompileError("candidate source_text does not match its provenance digest")
    for field in ("conversation_id", "turn_id", "interpretation_id", "source_text_digest"):
        if not isinstance(provenance.get(field), str) or not provenance[field]:
            raise TaskCandidateCompileError(f"candidate provenance {field} is required")
    if provenance.get("context_truncated") is not False:
        raise TaskCandidateCompileError("truncated or unknown context cannot be compiled")
    if candidate.get("executable") is not False or candidate.get("user_confirmed") is not False:
        raise TaskCandidateCompileError("candidate authority flags are inconsistent")
    if candidate.get("world_state_mutated") is not False or candidate.get("dispatch_authority") != "none":
        raise TaskCandidateCompileError("candidate must have no world-state or dispatch authority")
    supplied_digest = candidate.get("candidate_digest")
    if not isinstance(supplied_digest, str) or supplied_digest != _canonical_digest(candidate):
        raise TaskCandidateCompileError("candidate digest mismatch; candidate may have been modified")
    if not isinstance(problem_id, str) or not problem_id.strip():
        raise TaskCandidateCompileError("problem_id must be a non-empty string")
    if type(max_assignments) is not int or not 1 <= max_assignments <= 10_000_000:
        raise TaskCandidateCompileError("max_assignments must be an integer in 1..10000000")

    domains = _validate_domains(trusted_domains)
    constraints = candidate.get("constraints")
    if not isinstance(constraints, list) or not constraints:
        raise TaskCandidateCompileError("candidate must contain at least one supported constraint")

    compiled: list[dict[str, Any]] = []
    field_map: list[dict[str, Any]] = []
    for index, item in enumerate(constraints):
        path = f"constraints[{index}]"
        if not isinstance(item, Mapping):
            raise TaskCandidateCompileError(f"{path} must be an object")
        if set(item) != {"kind", "variable", "operator", "value"}:
            raise TaskCandidateCompileError(
                f"{path} must contain exactly kind, variable, operator, and value")
        if item.get("kind") != "comparison":
            raise TaskCandidateCompileError(f"{path} uses an unsupported constraint kind")
        variable = item.get("variable")
        operator = item.get("operator")
        value = item.get("value")
        if not isinstance(variable, str) or variable not in domains:
            raise TaskCandidateCompileError(f"{path}.variable is not declared by trusted_domains")
        if not isinstance(operator, str) or operator not in _ALLOWED_OPERATORS:
            raise TaskCandidateCompileError(f"{path}.operator is unsupported")
        domain = domains[variable]
        domain_type = type(domain[0])
        if type(value) is not domain_type:
            raise TaskCandidateCompileError(
                f"{path}.value type does not match trusted domain {variable!r}")
        if isinstance(value, float) and not math.isfinite(value):
            raise TaskCandidateCompileError(f"{path}.value must be finite")
        if operator in {"lt", "le", "gt", "ge"} and domain_type not in (int, float):
            raise TaskCandidateCompileError(
                f"{path} ordering comparisons require a numeric trusted domain")
        expression = {operator: [{"var": variable}, value]}
        compiled.append(expression)
        field_map.append({
            "candidate_constraint_index": index,
            "trusted_variable": variable,
            "compiled_operator": operator,
            "source_turn_id": provenance["turn_id"],
            "source_interpretation_id": provenance["interpretation_id"],
            "epistemic_status": "model_candidate_not_verified_fact",
        })

    search_space = 1
    for values in domains.values():
        search_space *= len(values)
    if search_space > max_assignments:
        raise TaskCandidateCompileError(
            f"trusted finite-domain search space {search_space} exceeds max_assignments {max_assignments}")
    problem_spec = {
        "problem_id": problem_id.strip(),
        "title": f"Review-only CSP proposal from {problem_id.strip()}",
        "variables": domains,
        "constraints": compiled,
        "max_assignments": max_assignments,
        "goal": "find_all_solutions",
    }
    return {
        "schema": "adgi-task-candidate-csp-proposal-v1",
        "status": "ready_for_review",
        "problem_spec": problem_spec,
        "field_map": field_map,
        "provenance": {
            "conversation_id": provenance["conversation_id"],
            "turn_id": provenance["turn_id"],
            "interpretation_id": provenance["interpretation_id"],
            "source_text_digest": provenance["source_text_digest"],
            "candidate_digest": supplied_digest,
        },
        "search_space": search_space,
        "requires_human_review": True,
        "requires_explicit_confirmation_before_any_action": True,
        "executable": False,
        "dispatch_authority": "none",
        "world_state_mutated": False,
        "claim_scope": (
            "The proposal encodes only the listed candidate comparisons over "
            "caller-supplied finite domains. It does not establish that the "
            "candidate semantics or trusted domains match the real world."
        ),
    }
