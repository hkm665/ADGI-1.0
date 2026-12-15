"""Bounded vertical bridge from NLP context to verified planning and episodic records.

The caller supplies an explicit declarative Problem DSL. Model-produced semantic
frames are provenance only and never become executable operators or goals.
"""
from __future__ import annotations

import hashlib
import json
import threading
from pathlib import Path
from typing import Any, Mapping

from .dsl import compile_spec
from .experience import ExperienceMemory, reconstruct_candidate
from .executor import execute_plan
from .memory import JsonlMemory
from .models import Plan, RunRecord
from .nlp_memory_bridge import retrieve_nlp_memory_candidates_from_path
from .synthesis import generate_candidates_report
from .verifier import verify_plan


_PIPELINE_LOCK = threading.RLock()


class NLPTaskPipelineError(ValueError):
    """Invalid or unsafe request to the bounded NLP-to-planning pipeline."""


def _digest(value: Any) -> str:
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True,
                         separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _required_text(payload: Mapping[str, Any], key: str) -> str:
    value = payload.get(key)
    if not isinstance(value, str) or not value.strip():
        raise NLPTaskPipelineError(f"{key} must be a non-empty string")
    return value.strip()


def _find_existing_run(path: Path, run_id: str) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise NLPTaskPipelineError(f"cannot inspect run history: {exc}") from exc
    for line in reversed(lines):
        try:
            item = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(item, dict):
            continue
        source = item.get("source_spec") or {}
        if isinstance(source, dict) and source.get("pipeline_run_id") == run_id:
            return item
    return None


def run_nlp_task_pipeline(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Recall, reconstruct, plan, independently verify, simulate, and record.

    This is not a general natural-language-to-action executor: problem is an
    explicit declarative DSL supplied by the caller. The NLP semantic candidate
    is retained as provenance and cannot alter the DSL. execute_plan performs
    deterministic state-model simulation only, not external capability dispatch.
    """
    if not isinstance(payload, Mapping):
        raise NLPTaskPipelineError("payload must be an object")
    conversation_id = _required_text(payload, "conversation_id")
    task_id = _required_text(payload, "task_id")
    run_id = _required_text(payload, "run_id")
    user_text = _required_text(payload, "user_text")
    problem_spec = payload.get("problem")
    if not isinstance(problem_spec, dict):
        raise NLPTaskPipelineError("problem must be an explicit declarative DSL object")
    candidate_limit = payload.get("candidate_limit", 5)
    experience_limit = payload.get("experience_limit", 10)
    if type(candidate_limit) is not int or not 1 <= candidate_limit <= 100:
        raise NLPTaskPipelineError("candidate_limit must be an integer in 1..100")
    if type(experience_limit) is not int or not 0 <= experience_limit <= 50:
        raise NLPTaskPipelineError("experience_limit must be an integer in 0..50")
    memory_limit = payload.get("memory_limit", 10)
    if type(memory_limit) is not int or not 1 <= memory_limit <= 100:
        raise NLPTaskPipelineError("memory_limit must be an integer in 1..100")
    run_history_value = payload.get("run_history_path") or "artifacts/runs.jsonl"
    if not isinstance(run_history_value, str) or not run_history_value.strip():
        raise NLPTaskPipelineError("run_history_path must be a non-empty path string")
    cognitive_path = payload.get("cognitive_state_path")
    if cognitive_path is not None and (not isinstance(cognitive_path, str) or not cognitive_path.strip()):
        raise NLPTaskPipelineError("cognitive_state_path must be a non-empty path string")
    scope = payload.get("scope")
    if scope is not None and (not isinstance(scope, dict) or
            any(not isinstance(k, str) or not k.strip() or
                not isinstance(v, str) or not v.strip() for k, v in scope.items())):
        raise NLPTaskPipelineError("scope must map non-empty string dimensions to values")
    semantic_candidate = payload.get("semantic_candidate")
    if semantic_candidate is not None and not isinstance(semantic_candidate, dict):
        raise NLPTaskPipelineError("semantic_candidate must be an object when supplied")

    request_fingerprint = _digest({
        "conversation_id": conversation_id, "task_id": task_id,
        "user_text": user_text, "problem": problem_spec,
        "semantic_candidate": semantic_candidate, "scope": scope,
        "candidate_limit": candidate_limit, "experience_limit": experience_limit,
        "cognitive_state_path": payload.get("cognitive_state_path"),
        "memory_limit": memory_limit,
    })
    history_path = Path(run_history_value)
    with _PIPELINE_LOCK:
        existing = _find_existing_run(history_path, run_id)
        if existing is not None:
            source = existing.get("source_spec") or {}
            if source.get("pipeline_request_digest") != request_fingerprint:
                raise NLPTaskPipelineError("run_id was reused with a different pipeline request")
            return {
                "status": "already_recorded",
                "conversation_id": conversation_id, "task_id": task_id, "run_id": run_id,
                "recorded_plan": existing.get("plan", []),
                "verification": existing.get("verification"),
                "run_history": str(history_path),
                "experience_record_status": "already_recorded",
                "external_capability_dispatch": False,
                "execution_mode": "deterministic_problem_simulation_only",
            }

        memory_retrieval: dict[str, Any] = {
            "status": "not_configured", "returned_count": 0,
            "retrieval_method": "not_run",
        }
        if cognitive_path:
            memory_retrieval = retrieve_nlp_memory_candidates_from_path(
                cognitive_path, query=user_text, target_scope=scope,
                limit=memory_limit)
        elif payload.get("memory_required") is True:
            raise NLPTaskPipelineError("memory_required=true but cognitive_state_path is missing")

        problem = compile_spec(json.loads(json.dumps(problem_spec, ensure_ascii=False)))
        candidates: list[tuple[str, Plan]] = []
        seen: set[tuple[str, ...]] = set()
        # RunRecord JSONL is the single source for both audit history and
        # ExperienceMemory; do not create a parallel episodic database.
        recalled_sequences = ExperienceMemory(history_path).sequences(
            problem, limit=experience_limit)
        experience_checks: list[dict[str, Any]] = []
        for sequence in recalled_sequences:
            reconstructed = reconstruct_candidate(problem, sequence)
            if reconstructed is None:
                experience_checks.append({
                    "sequence": list(sequence), "status": "reconstruction_rejected"})
                continue
            verification = verify_plan(problem, reconstructed)
            experience_checks.append({
                "sequence": list(sequence), "status": verification.status,
                "valid": verification.valid, "reason": verification.reason})
            if verification.valid and sequence not in seen:
                candidates.append(("verified_experience_reconstructed", reconstructed))
                seen.add(sequence)

        search_report = generate_candidates_report(problem, limit=candidate_limit)
        for plan in search_report.candidates:
            if plan.operator_names in seen:
                continue
            candidates.append(("fresh_planner_candidate", plan))
            seen.add(plan.operator_names)

        verified: list[dict[str, Any]] = []
        rejected: list[dict[str, Any]] = []
        for source, plan in candidates:
            result = verify_plan(problem, plan)
            item = {
                "source": source, "operators": list(plan.operator_names),
                "steps": plan.steps, "total_cost": plan.total_cost,
                "verification": {
                    "valid": result.valid, "status": result.status,
                    "reason": result.reason, "checks": result.checks,
                },
            }
            (verified if result.valid else rejected).append(item)

        selected = min(verified, key=lambda x: (x["total_cost"], x["steps"])) if verified else None
        final_state = None
        verification_record = {
            "valid": False, "status": "no_verified_plan",
            "reason": "No candidate passed the independent verifier.", "checks": [],
        }
        selected_plan: list[str] = []
        selected_source = None
        if selected is not None:
            selected_plan = selected["operators"]
            selected_source = selected["source"]
            selected_plan_obj = next(
                plan for source, plan in candidates
                if source == selected_source and list(plan.operator_names) == selected_plan)
            verification_record = selected["verification"]
            simulated_final = execute_plan(problem, selected_plan_obj)
            final_state = dict(zip(problem.metadata["state_variables"], simulated_final.values))

        run_record = RunRecord(
            problem_id=problem.problem_id, title=problem.title,
            initial_state=problem.initial.to_dict(), plan=selected_plan,
            final_state=final_state, verification=verification_record,
            metrics={
                "conversation_id": conversation_id, "task_id": task_id,
                "run_id": run_id, "candidate_count": len(candidates),
                "verified_candidate_count": len(verified),
                "rejected_candidate_count": len(rejected),
                "recalled_experience_count": len(recalled_sequences),
                "search_complete": bool(search_report.search_complete),
                "memory_retrieval_method": memory_retrieval.get("retrieval_method"),
                "execution_mode": "deterministic_problem_simulation_only",
            },
            capability_status="candidate",
            source_spec={
                "pipeline_schema": "adgi-nlp-task-pipeline-v1",
                "pipeline_run_id": run_id,
                "pipeline_request_digest": request_fingerprint,
                "conversation_id": conversation_id, "task_id": task_id,
                "semantic_candidate_digest": _digest(semantic_candidate) if semantic_candidate is not None else None,
                "semantic_candidate_is_authoritative": False,
                "scope": scope, "selected_plan_source": selected_source,
                "experience_revalidation": experience_checks,
                "rejected_candidates": rejected,
                "search_report": search_report.to_dict(),
                "memory_retrieval": memory_retrieval,
            },
        )
        JsonlMemory(history_path).append(run_record)

    return {
        "status": "verified_plan_recorded" if selected else "no_verified_plan_recorded",
        "conversation_id": conversation_id, "task_id": task_id, "run_id": run_id,
        "problem_id": problem.problem_id, "memory_retrieval": memory_retrieval,
        "experience_revalidation": experience_checks,
        "candidate_count": len(candidates), "verified_candidate_count": len(verified),
        "rejected_candidates": rejected, "selected_plan": selected,
        "search_complete": bool(search_report.search_complete),
        "search_report": search_report.to_dict(), "run_history": str(history_path),
        "experience_record_status": (
            "appended_verified_run_available_for_future_reconstruction"
            if selected else "appended_unverified_run_not_reusable"),
        "claim_scope": (
            "The plan was independently verified against the caller-supplied DSL and "
            "simulated in the declared finite-state model. This does not establish "
            "that the DSL matches the real world and does not execute external tools."),
        "external_capability_dispatch": False,
        "execution_mode": "deterministic_problem_simulation_only",
    }
