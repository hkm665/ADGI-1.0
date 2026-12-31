"""Unified, auditable workflow runtime for bounded ADGI capabilities.

The runtime orchestrates existing task engines; it does not claim that their
bounded algorithms constitute general intelligence. Inputs are declarative
JSON only. No user Python, eval, or dynamic imports are executed.
"""
from __future__ import annotations

import argparse
import json
import hashlib
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from .adaptive_representation import (
    discover_adaptive_representation, discover_adaptive_with_sealed_protocol,
)
from .autonomous_discovery import run_discovery_mission
from .cognition import CognitiveStateStore
from .context_transfer import assess_context_transfer
from .discovery import discover as discover_exact_law, discover_with_sealed_protocol
from .dsl import compile_spec
from .executor import execute_plan
from .model_diagnostics import analyze_competitors
from .problem_engine import solve_problem
from .text_formulation import formulate_from_text
from .synthesis import generate_candidates_report
from .verifier import verify_plan
from .capability_registry import handlers as _registered_handlers


class RuntimeErrorADGI(ValueError):
    pass


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _json_copy(value: Any) -> Any:
    return json.loads(json.dumps(value, ensure_ascii=False))


def _json_digest(value: Any) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _run_planning(payload: dict[str, Any]) -> dict[str, Any]:
    spec = payload.get("problem")
    if not isinstance(spec, dict):
        raise RuntimeErrorADGI("finite_state_planning requires an inline problem object")
    limit = payload.get("candidate_limit", 3)
    if type(limit) is not int or not 1 <= limit <= 100:
        raise RuntimeErrorADGI("candidate_limit must be an integer in 1..100")
    problem = compile_spec(_json_copy(spec))
    search_report = generate_candidates_report(problem, limit=limit)
    plans = list(search_report.candidates)
    if not plans:
        return {
            "status": "no_candidate_within_bounds" if search_report.search_complete else "search_incomplete_no_candidate",
            "problem_id": problem.problem_id, "candidate_count": 0, "verified_count": 0,
            "candidates": [], "search_report": search_report.to_dict(),
            "search_complete": search_report.search_complete,
            "candidate_validity": "NOT_APPLICABLE",
            "claim_scope": "No candidate was returned within the declared search bounds. This is not a proof of global impossibility when the search was bounded or resource-limited."
        }
    results = []
    for plan in plans:
        verification = verify_plan(problem, plan)
        final_state = execute_plan(problem, plan) if verification.valid else None
        results.append({
            "operators": list(plan.operator_names),
            "steps": plan.steps,
            "total_cost": plan.total_cost,
            "expanded_nodes": plan.expanded_nodes,
            "verification": {"valid": verification.valid, "status": verification.status,
                           "reason": verification.reason, "checks": verification.checks},
            "final_state": dict(zip(problem.metadata["state_variables"], final_state.values)) if final_state else None,
        })
    valid = [item for item in results if item["verification"]["valid"]]
    return {"status": (
                "no_verified_candidate" if not valid
                else "verified_candidates_found" if search_report.search_complete
                else "verified_candidates_found_incomplete_search"
            ),
            "problem_id": problem.problem_id, "candidate_count": len(results),
            "verified_count": len(valid), "candidates": results,
            "search_report": search_report.to_dict(),
            "search_complete": search_report.search_complete,
            "candidate_validity": ("INDEPENDENTLY_VERIFIED" if len(valid) == len(results) else "MIXED" if valid else "ALL_REJECTED_BY_VERIFIER"),
            "claim_scope": "Returned plans were independently replay-verified against the declared DSL semantics. Search completeness and objective-specific optimality are reported separately; this does not authenticate whether the DSL models a real-world process."}


def _run_representation(payload: dict[str, Any]) -> dict[str, Any]:
    dataset = payload.get("dataset")
    if not isinstance(dataset, dict):
        raise RuntimeErrorADGI("adaptive_representation requires dataset object")
    split_ids = (dataset.get("train_ids"), dataset.get("validation_ids"), dataset.get("sealed_test_ids"))
    if any(value is not None for value in split_ids):
        if any(value is None for value in split_ids):
            raise RuntimeErrorADGI("three-way adaptive representation requires train_ids, validation_ids, and sealed_test_ids")
        for required in ("freeze_path", "unseal_path", "code_commit"):
            if not isinstance(payload.get(required), str) or not payload[required].strip():
                raise RuntimeErrorADGI(f"three-way adaptive representation requires {required}")
        return discover_adaptive_with_sealed_protocol(
            dataset, split_ids[0], split_ids[1], split_ids[2],
            payload["freeze_path"], payload["unseal_path"], payload["code_commit"],
            max_features=payload.get("max_features", 2),
            max_candidates=payload.get("max_candidates", 300),
            allow_ratio=payload.get("allow_ratio", True),
        )
    result = discover_adaptive_representation(
        dataset,
        max_features=payload.get("max_features", 2),
        max_candidates=payload.get("max_candidates", 300),
        allow_ratio=payload.get("allow_ratio", True),
    )
    return {
        **result,
        "validation_role": "VALIDATION_ONLY_NOT_SEALED_TEST",
        "sealed_test_evaluation": {
            "status": "NOT_CONFIGURED_LEGACY_TWO_WAY_SPLIT",
            "role": "VALIDATION_ONLY",
            "used_for_candidate_generation": False,
            "used_for_candidate_selection": True,
        },
    }


def _run_competition(payload: dict[str, Any]) -> dict[str, Any]:
    return analyze_competitors(payload.get("candidates"), payload.get("probe_states", []))


def _run_transfer(payload: dict[str, Any]) -> dict[str, Any]:
    data = payload.get("data")
    if not isinstance(data, dict):
        raise RuntimeErrorADGI("context_transfer requires data object")
    return assess_context_transfer(data)


def _run_text_problem(payload: dict[str, Any]) -> dict[str, Any]:
    """Formulate a bounded problem from explicit mathematical text, then solve it."""
    formulated = formulate_from_text(payload)
    result = solve_problem(formulated)
    result["formulation"] = formulated.get("formulation")
    result["normalized_problem"] = {k: formulated[k] for k in ("problem_id", "variables", "constraints")}
    return result


def _run_exact_symbolic_discovery(payload: dict[str, Any]) -> dict[str, Any]:
    """Discover a bounded exact law, replay it on training data, then test holdout.

    The discovery module owns candidate generation and its independent replay /
    holdout checks. The runtime records the result as conditional evidence.
    """
    dataset = payload.get("dataset")
    if not isinstance(dataset, dict):
        raise RuntimeErrorADGI("exact_symbolic_discovery requires dataset object")
    split_ids = (dataset.get("train_ids"), dataset.get("validation_ids"), dataset.get("sealed_test_ids"))
    if any(value is not None for value in split_ids):
        if any(value is None for value in split_ids):
            raise RuntimeErrorADGI("three-way discovery requires train_ids, validation_ids, and sealed_test_ids")
        for required in ("freeze_path", "unseal_path", "code_commit"):
            if not isinstance(payload.get(required), str) or not payload[required].strip():
                raise RuntimeErrorADGI(f"three-way discovery requires {required}")
        return discover_with_sealed_protocol(
            dataset, split_ids[0], split_ids[1], split_ids[2],
            payload["freeze_path"], payload["unseal_path"], payload["code_commit"],
            max_features=payload.get("max_features", 3),
            max_candidates=payload.get("max_candidates", 3000),
            max_depth=payload.get("max_depth", 2),
        )
    holdout_ids = dataset.get("holdout_ids")
    if not isinstance(holdout_ids, list) or not holdout_ids:
        raise RuntimeErrorADGI("exact_symbolic_discovery requires a non-empty predeclared holdout_ids list")
    result = discover_exact_law(
        dataset,
        max_features=payload.get("max_features", 3),
        max_candidates=payload.get("max_candidates", 3000),
        max_depth=payload.get("max_depth", 2),
    )
    candidates = result.get("results", [])
    holdout_checks = [
        {"features": item.get("features"), "holdout": item.get("holdout", []),
         "holdout_pass": item.get("holdout_pass", False)}
        for item in candidates
    ]
    return {
        **result,
        "pipeline": [
            {"stage": "problem_and_data_validation", "status": "passed",
             "training_ids": result.get("provenance", {}).get("training_ids", []),
             "holdout_ids": result.get("provenance", {}).get("holdout_ids", [])},
            {"stage": "candidate_generation_and_exact_fit", "status": "completed",
             "candidate_count": result.get("candidate_count", 0)},
            {"stage": "independent_training_replay",
             "status": "passed" if candidates else "no_candidate_to_replay",
             "note": "only candidates that replay exactly on all training observations are retained"},
            {"stage": "untouched_holdout_evaluation",
             "status": "passed" if any(x.get("holdout_pass") for x in candidates) else "no_candidate_passed",
             "candidate_checks": holdout_checks},
        ],
        "validation_role": "VALIDATION_ONLY_NOT_SEALED_TEST",
        "claim_scope": "A bounded exact symbolic candidate fits the declared training observations and, when reported as a survivor, passes the supplied finite validation set. This does not establish a universal law, causal relation, or real-world data authenticity.",
    }


def _run_discovery_mission(payload: dict[str, Any]) -> dict[str, Any]:
    mission = payload.get("mission")
    if not isinstance(mission, dict):
        raise RuntimeErrorADGI("autonomous_discovery_mission requires a mission object")
    state_path = payload.get("state_path", "artifacts/runtime_mission_cognition.json")
    if not isinstance(state_path, str) or not state_path.strip():
        raise RuntimeErrorADGI("autonomous_discovery_mission state_path must be a non-empty string")
    return run_discovery_mission(mission, state_path=state_path)


_HANDLERS: dict[str, Callable[[dict[str, Any]], dict[str, Any]]] = {
    "finite_state_planning": _run_planning,
    "adaptive_representation": _run_representation,
    "model_competition": _run_competition,
    "context_transfer": _run_transfer,
    "autonomous_discovery_mission": _run_discovery_mission,
    "exact_symbolic_discovery": _run_exact_symbolic_discovery,
    "finite_domain_reasoning": lambda payload: solve_problem(payload.get("problem", {})),
    "text_problem_formulation": _run_text_problem,
    **_registered_handlers(),
}


def _validate_workflow(workflow: dict[str, Any]) -> list[dict[str, Any]]:
    if not isinstance(workflow, dict) or workflow.get("schema_version") != 1:
        raise RuntimeErrorADGI("workflow must be an object with schema_version=1")
    tasks = workflow.get("tasks")
    if not isinstance(tasks, list) or not tasks:
        raise RuntimeErrorADGI("workflow.tasks must be a non-empty list")
    seen: set[str] = set()
    for index, task in enumerate(tasks):
        if not isinstance(task, dict):
            raise RuntimeErrorADGI(f"tasks[{index}] must be an object")
        task_id, task_type = task.get("id"), task.get("type")
        if not isinstance(task_id, str) or not task_id.strip() or task_id in seen:
            raise RuntimeErrorADGI(f"tasks[{index}].id must be unique non-empty string")
        if task_type not in _HANDLERS:
            raise RuntimeErrorADGI(f"tasks[{index}].type is unsupported: {task_type!r}")
        dependencies = task.get("depends_on", [])
        if not isinstance(dependencies, list) or any(not isinstance(x, str) for x in dependencies):
            raise RuntimeErrorADGI(f"tasks[{index}].depends_on must be a list of task IDs")
        if len(set(dependencies)) != len(dependencies) or any(dep not in seen for dep in dependencies):
            raise RuntimeErrorADGI(f"tasks[{index}] dependencies must reference unique earlier tasks")
        if not isinstance(task.get("input", {}), dict):
            raise RuntimeErrorADGI(f"tasks[{index}].input must be an object")
        if "dependency_results" in task.get("input", {}):
            raise RuntimeErrorADGI(
                f"tasks[{index}].input.dependency_results is runtime-reserved; use depends_on"
            )
        if type(task.get("accept_partial_dependencies", False)) is not bool:
            raise RuntimeErrorADGI(f"tasks[{index}].accept_partial_dependencies must be boolean")
        if type(task.get("accept_incomplete_search", False)) is not bool:
            raise RuntimeErrorADGI(f"tasks[{index}].accept_incomplete_search must be boolean")
        if task.get("accept_incomplete_search", False) and task_type != "finite_state_planning":
            raise RuntimeErrorADGI("accept_incomplete_search is only valid for finite_state_planning tasks")
        incomplete_scope = task.get("incomplete_search_acceptance_scope")
        if task.get("accept_incomplete_search", False):
            if incomplete_scope != "VERIFIED_PLAN_EXISTS":
                raise RuntimeErrorADGI(
                    "accept_incomplete_search requires incomplete_search_acceptance_scope='VERIFIED_PLAN_EXISTS'"
                )
        elif incomplete_scope is not None:
            raise RuntimeErrorADGI(
                "incomplete_search_acceptance_scope requires accept_incomplete_search=true"
            )
        seen.add(task_id)
    return tasks


def run_workflow(workflow: dict[str, Any], *, state_path: str | Path,
                 run_id: str | None = None) -> dict[str, Any]:
    """Run ordered declarative tasks with dependency failure isolation.

    Successful task outputs are registered as *conditional* claims backed by
    runtime-generated evidence. They are never automatically marked validated.
    """
    tasks = _validate_workflow(workflow)
    run_id = run_id or "run-" + uuid.uuid4().hex
    if not isinstance(run_id, str) or not run_id.strip():
        raise RuntimeErrorADGI("run_id must be a non-empty string")
    store = CognitiveStateStore(state_path)
    results: dict[str, dict[str, Any]] = {}
    records: list[dict[str, Any]] = []

    for task in tasks:
        task_id = task["id"]
        accepted_partial_dependencies = []
        blocked = []
        dependency_results = {}
        for dep in task.get("depends_on", []):
            dependency = results.get(dep, {})
            dependency_status = dependency.get("status")
            dependency_output = dependency.get("output", {})
            if dependency_status == "succeeded":
                dependency_results[dep] = {
                    "task_status": dependency_status,
                    "accepted_as_partial": False,
                    "output": _json_copy(dependency_output),
                    "output_sha256": _json_digest(dependency_output),
                }
                continue
            safely_usable_partial = (
                task.get("accept_partial_dependencies", False)
                and dependency_status == "completed_with_negative_result"
                and dependency_output.get("candidate_validity") == "INDEPENDENTLY_VERIFIED"
                and dependency_output.get("verified_count", 0) > 0
            )
            if safely_usable_partial:
                accepted_partial_dependencies.append(dep)
                dependency_results[dep] = {
                    "task_status": dependency_status,
                    "accepted_as_partial": True,
                    "output": _json_copy(dependency_output),
                    "output_sha256": _json_digest(dependency_output),
                }
            else:
                blocked.append(dep)
        started = _now()
        if blocked:
            record = {"task_id": task_id, "type": task["type"], "status": "skipped",
                      "reason": "dependency_failed_or_skipped", "blocked_by": blocked,
                      "accepted_partial_dependencies": accepted_partial_dependencies,
                      "started_at": started, "finished_at": _now()}
            results[task_id] = record
            records.append(record)
            continue
        try:
            handler_input = _json_copy(task.get("input", {}))
            dependency_results_sha256 = _json_digest(dependency_results)
            if dependency_results:
                handler_input["dependency_results"] = dependency_results
            output = _HANDLERS[task["type"]](handler_input)
            if dependency_results and _json_digest(handler_input["dependency_results"]) != dependency_results_sha256:
                raise RuntimeErrorADGI("task handler mutated dependency_results; dependency inputs are read-only")
            task_success = output.get("status") not in {
                "no_adaptive_representation_survives", "rejected", "insufficient_evidence",
                "no_plan_found", "failed", "unsatisfiable", "unknown_resource_limit", "verification_failed",
                "no_verified_candidate", "verified_candidates_found_incomplete_search",
                "no_candidate_within_bounds", "search_incomplete_no_candidate",
                "no_candidate_to_evaluate", "sealed_test_blocked_incomplete_candidate_manifest", "sealed_test_failed",
                "discovery_found_in_incomplete_search", "discovery_found_with_truncated_candidate_manifest",
                "incomplete_search_no_reliable_candidate",
                "sealed_test_no_pass_incomplete_candidate_manifest",
                "sealed_test_passed_incomplete_candidate_manifest",
                "no_consistent_candidate", "only_degenerate_or_underdetermined_fits", "no_surviving_hypothesis"
            }
            # An explicitly incomplete search cannot be a complete task success.
            # Only the finite-state planner's claim-scoped existence opt-in below
            # may accept a verified witness while retaining the incomplete report.
            if output.get("search_complete") is False:
                task_success = False
            # Candidate enumeration can be incomplete while an existential
            # claim ("at least one verified plan exists") is already established.
            # This opt-in never certifies enumeration completeness or optimality.
            accepted_incomplete_search = (
                task["type"] == "finite_state_planning"
                and task.get("accept_incomplete_search", False) is True
                and task.get("incomplete_search_acceptance_scope") == "VERIFIED_PLAN_EXISTS"
                and output.get("status") == "verified_candidates_found_incomplete_search"
                and output.get("verified_count", 0) > 0
            )
            if accepted_incomplete_search:
                task_success = True
            status = "succeeded" if task_success else "completed_with_negative_result"
            evidence_id = f"{run_id}:{task_id}:output"
            claim_id = f"{run_id}:{task_id}:claim"
            store.add_evidence(evidence_id, json.dumps(output, ensure_ascii=False, sort_keys=True),
                               source=f"ADGI runtime {run_id}/{task_id}",
                               independence_group=f"runtime:{run_id}")
            store.add_claim(claim_id, task.get("claim", f"Task {task_id} produced the recorded computational result."),
                            evidence_ids=[evidence_id])
            store.set_claim_status(claim_id, "conditional" if task_success else "unknown",
                                   "bounded computational result recorded; external truth and source authenticity are not established")
            record = {"task_id": task_id, "type": task["type"], "status": status,
                      "started_at": started, "finished_at": _now(), "output": output,
                      "accepted_partial_dependencies": accepted_partial_dependencies,
                      "accepted_incomplete_search": accepted_incomplete_search,
                      "incomplete_search_acceptance_scope": (
                          task.get("incomplete_search_acceptance_scope") if accepted_incomplete_search else None
                      ),
                      "dependency_task_ids": list(dependency_results),
                      "dependency_results_sha256": dependency_results_sha256,
                      "dependency_output_sha256": {
                          dep: item["output_sha256"] for dep, item in dependency_results.items()
                      },
                      "evidence_id": evidence_id, "claim_id": claim_id}
        except Exception as exc:
            record = {"task_id": task_id, "type": task["type"], "status": "failed",
                      "started_at": started, "finished_at": _now(),
                      "error": {"type": type(exc).__name__, "message": str(exc)}}
        results[task_id] = record
        records.append(record)

    succeeded = sum(r["status"] == "succeeded" for r in records)
    failed = sum(r["status"] == "failed" for r in records)
    skipped = sum(r["status"] == "skipped" for r in records)
    negative = sum(r["status"] == "completed_with_negative_result" for r in records)
    overall = "succeeded" if failed == 0 and skipped == 0 and negative == 0 else (
        "partial" if succeeded else "failed")
    return {
        "schema_version": 1, "run_id": run_id, "created_at": _now(),
        "workflow_name": workflow.get("name", "unnamed_workflow"),
        "status": overall,
        "summary": {"task_count": len(records), "succeeded": succeeded,
                    "completed_with_negative_result": negative, "failed": failed, "skipped": skipped},
        "tasks": records,
        "cognitive_state": store.summary(),
        "assurance": {
            "claim_status_policy": "runtime outputs are conditional/unknown, never automatically validated",
            "evidence_independence": "all evidence generated within this run shares one independence group; no independent corroboration is claimed",
            "execution_model": "sequential declarative task dispatch with explicit dependencies and per-task failure isolation",
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="ADGI unified declarative workflow runtime")
    parser.add_argument("workflow", help="workflow JSON file")
    parser.add_argument("--state", default="artifacts/cognitive_state.json", help="persistent cognitive state file")
    parser.add_argument("--output", default="artifacts/runtime_report.json", help="workflow report JSON")
    args = parser.parse_args()
    workflow = json.loads(Path(args.workflow).read_text(encoding="utf-8"))
    result = run_workflow(workflow, state_path=args.state)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"run_id": result["run_id"], "status": result["status"],
                      "summary": result["summary"], "output": str(output)}, ensure_ascii=False, indent=2))
    if result["status"] != "succeeded":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
