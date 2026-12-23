"""Bounded, proposal-only orchestration for ADGI system-level experts.

This module plans expert work as a validated DAG and reconciles returned
candidate claims. It does not invoke experts, execute capabilities, or mutate
external state.
"""
from __future__ import annotations

import hashlib
import json
from typing import Any, Mapping

from .expert_routing import EXPERT_REGISTRY, ExpertRoutingError, propose_expert_routes


ORCHESTRATOR_VERSION = "adgi-expert-orchestrator-v1"
MAX_WORK_ITEMS = 12
MAX_CLAIMS_PER_RESULT = 64
MAX_EVIDENCE_REFS_PER_CLAIM = 32
MAX_CLAIM_ID_LENGTH = 128
MAX_EVIDENCE_REF_LENGTH = 512
MAX_CLAIM_VALUE_BYTES = 16_384
MAX_RESULT_BATCH_BYTES = 1_000_000
MAX_PLAN_BYTES = 256_000


class ExpertOrchestrationError(ValueError):
    """Raised when an expert workflow or its result evidence is invalid."""


def _canonical_digest(value: Mapping[str, Any]) -> str:
    try:
        raw = json.dumps(value, ensure_ascii=False, sort_keys=True,
                         separators=(",", ":"), allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ExpertOrchestrationError("orchestration data must contain finite JSON values") from exc
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _is_sha256_digest(value: Any) -> bool:
    return (isinstance(value, str) and len(value) == 64
            and all(char in "0123456789abcdef" for char in value))


def _nonempty(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ExpertOrchestrationError(f"{field} must be a non-empty string")
    return value.strip()


def _string_list(value: Any, field: str) -> list[str]:
    if not isinstance(value, list) or any(not isinstance(item, str) or not item.strip()
                                          for item in value):
        raise ExpertOrchestrationError(f"{field} must be a list of non-empty strings")
    if len(value) != len(set(value)):
        raise ExpertOrchestrationError(f"{field} must not contain duplicates")
    return list(value)


def _topological_waves(items: list[dict[str, Any]]) -> list[list[str]]:
    remaining = {item["work_item_id"]: set(item["depends_on"]) for item in items}
    waves: list[list[str]] = []
    completed: set[str] = set()
    while remaining:
        ready = sorted(key for key, dependencies in remaining.items()
                       if dependencies <= completed)
        if not ready:
            raise ExpertOrchestrationError("work-item dependency graph contains a cycle")
        waves.append(ready)
        completed.update(ready)
        for key in ready:
            del remaining[key]
    return waves


def prepare_expert_orchestration(
    task_candidate: Mapping[str, Any],
    routing_proposal: Mapping[str, Any],
    work_items: list[Mapping[str, Any]],
) -> dict[str, Any]:
    """Validate a bounded expert DAG against a provenance-bound route proposal.

    Work-item decomposition is explicit input, not silently fabricated by this
    deterministic scheduler. The output is a reviewable schedule only.
    """
    try:
        verified_route = propose_expert_routes(task_candidate)
    except ExpertRoutingError as exc:
        raise ExpertOrchestrationError(f"task candidate is not valid: {exc}") from exc
    if not isinstance(routing_proposal, Mapping):
        raise ExpertOrchestrationError("routing_proposal must be an object")
    if routing_proposal.get("schema") != "adgi-expert-routing-proposal-v1":
        raise ExpertOrchestrationError("unsupported routing proposal schema")
    if routing_proposal.get("task_candidate_digest") != task_candidate.get("candidate_digest"):
        raise ExpertOrchestrationError("routing proposal does not belong to this task candidate")
    if routing_proposal.get("router_version") != verified_route.get("router_version"):
        raise ExpertOrchestrationError("routing proposal router version is stale or unknown")
    if _canonical_digest(routing_proposal) != _canonical_digest(verified_route):
        raise ExpertOrchestrationError("routing proposal does not match the recomputed route")
    if (task_candidate.get("review_status") != "awaiting_user_confirmation"
            or task_candidate.get("unresolved_slots") != []):
        raise ExpertOrchestrationError("task candidate is unresolved and cannot be orchestrated")
    if routing_proposal.get("routing_status") != "proposal_ready":
        raise ExpertOrchestrationError("expert routing must have a unique proposal-ready leader")
    if routing_proposal.get("selected_expert_id") != verified_route.get("selected_expert_id"):
        raise ExpertOrchestrationError("routing proposal selection does not match verified route")
    allowed = {item["expert_id"]: item["expert_version"]
               for item in routing_proposal.get("proposals", [])
               if isinstance(item, Mapping)}
    if not allowed:
        raise ExpertOrchestrationError("routing proposal contains no expert descriptors")
    if not isinstance(work_items, list) or not 1 <= len(work_items) <= MAX_WORK_ITEMS:
        raise ExpertOrchestrationError(f"work_items must contain 1..{MAX_WORK_ITEMS} entries")

    normalized: list[dict[str, Any]] = []
    seen: set[str] = set()
    for index, raw in enumerate(work_items):
        if not isinstance(raw, Mapping):
            raise ExpertOrchestrationError(f"work_items[{index}] must be an object")
        item_id = _nonempty(raw.get("work_item_id"), f"work_items[{index}].work_item_id")
        if item_id in seen:
            raise ExpertOrchestrationError(f"duplicate work_item_id: {item_id}")
        seen.add(item_id)
        expert_id = _nonempty(raw.get("expert_id"), f"work_items[{index}].expert_id")
        if expert_id not in allowed or expert_id not in EXPERT_REGISTRY:
            raise ExpertOrchestrationError(f"expert {expert_id!r} is not present in the routing proposal")
        expert_version = _nonempty(raw.get("expert_version"), f"work_items[{index}].expert_version")
        if expert_version != allowed[expert_id] or expert_version != EXPERT_REGISTRY[expert_id]["version"]:
            raise ExpertOrchestrationError(f"expert version mismatch for {expert_id}")
        dependencies = _string_list(raw.get("depends_on", []),
                                    f"work_items[{index}].depends_on")
        if item_id in dependencies:
            raise ExpertOrchestrationError(f"work item {item_id} cannot depend on itself")
        normalized.append({
            "work_item_id": item_id,
            "expert_id": expert_id,
            "expert_version": expert_version,
            "objective": _nonempty(raw.get("objective"), f"work_items[{index}].objective"),
            "depends_on": dependencies,
            "required_evidence": _string_list(
                raw.get("required_evidence", []),
                f"work_items[{index}].required_evidence"),
            "expected_outputs": _string_list(
                raw.get("expected_outputs", []),
                f"work_items[{index}].expected_outputs"),
        })
    for item in normalized:
        unknown = set(item["depends_on"]) - seen
        if unknown:
            raise ExpertOrchestrationError(
                f"work item {item['work_item_id']} references unknown dependencies: {', '.join(sorted(unknown))}"
            )
    waves = _topological_waves(normalized)
    body = {
        "schema": "adgi-expert-orchestration-plan-v1",
        "orchestrator_version": ORCHESTRATOR_VERSION,
        "task_candidate_digest": task_candidate["candidate_digest"],
        "routing_proposal_digest": _canonical_digest(routing_proposal),
        "work_items": normalized,
        "execution_waves": waves,
        "max_parallel_items": max((len(wave) for wave in waves), default=0),
        "human_review_required": True,
        "execution_mode": "proposal_only_no_expert_invocation",
        "executable": False,
        "dispatch_authority": "none",
        "world_state_mutated": False,
    }
    body["plan_digest"] = _canonical_digest(body)
    return body


def reconcile_expert_results(
    orchestration_plan: Mapping[str, Any],
    results: list[Mapping[str, Any]],
) -> dict[str, Any]:
    """Validate result provenance, preserve disagreement, and reject unsupported claims."""
    if not isinstance(orchestration_plan, Mapping):
        raise ExpertOrchestrationError("orchestration_plan must be an object")
    if orchestration_plan.get("schema") != "adgi-expert-orchestration-plan-v1":
        raise ExpertOrchestrationError("unsupported orchestration plan schema")
    supplied_digest = orchestration_plan.get("plan_digest")
    unsigned_plan = {key: value for key, value in orchestration_plan.items()
                     if key != "plan_digest"}
    if not isinstance(supplied_digest, str) or _canonical_digest(unsigned_plan) != supplied_digest:
        raise ExpertOrchestrationError("orchestration plan digest mismatch")
    try:
        plan_size = len(json.dumps(orchestration_plan, ensure_ascii=False,
                                   separators=(",", ":"), allow_nan=False).encode("utf-8"))
    except (TypeError, ValueError) as exc:
        raise ExpertOrchestrationError("orchestration plan must contain finite JSON values") from exc
    if plan_size > MAX_PLAN_BYTES:
        raise ExpertOrchestrationError("orchestration plan exceeds the bounded size limit")
    if orchestration_plan.get("orchestrator_version") != ORCHESTRATOR_VERSION:
        raise ExpertOrchestrationError("unsupported orchestrator version")
    if (not _is_sha256_digest(orchestration_plan.get("task_candidate_digest"))
            or not _is_sha256_digest(orchestration_plan.get("routing_proposal_digest"))):
        raise ExpertOrchestrationError("orchestration plan provenance digests must be SHA-256 hex strings")
    plan_items = orchestration_plan.get("work_items")
    if not isinstance(plan_items, list) or not 1 <= len(plan_items) <= MAX_WORK_ITEMS:
        raise ExpertOrchestrationError("orchestration plan has an invalid work-item count")
    normalized_plan_items: list[dict[str, Any]] = []
    plan_ids: set[str] = set()
    for index, item in enumerate(plan_items):
        if not isinstance(item, Mapping):
            raise ExpertOrchestrationError(f"orchestration plan work_items[{index}] must be an object")
        item_id = item.get("work_item_id")
        expert_id = item.get("expert_id")
        expert_version = item.get("expert_version")
        if (not isinstance(item_id, str) or not item_id.strip()
                or item_id in plan_ids):
            raise ExpertOrchestrationError("orchestration plan has missing or duplicate work-item IDs")
        if (not isinstance(expert_id, str) or expert_id not in EXPERT_REGISTRY
                or not isinstance(expert_version, str)
                or expert_version != EXPERT_REGISTRY[expert_id]["version"]):
            raise ExpertOrchestrationError("orchestration plan contains an unknown expert or stale version")
        dependencies = item.get("depends_on")
        if (not isinstance(dependencies, list)
                or any(not isinstance(dep, str) or not dep.strip() for dep in dependencies)
                or len(dependencies) != len(set(dependencies))):
            raise ExpertOrchestrationError("orchestration plan contains invalid dependencies")
        plan_ids.add(item_id)
        normalized_plan_items.append({"work_item_id": item_id, "depends_on": dependencies})
    for item in normalized_plan_items:
        if set(item["depends_on"]) - plan_ids:
            raise ExpertOrchestrationError("orchestration plan contains unknown dependencies")
    expected_waves = _topological_waves(normalized_plan_items)
    if orchestration_plan.get("execution_waves") != expected_waves:
        raise ExpertOrchestrationError("orchestration plan execution waves do not match its dependency graph")
    if orchestration_plan.get("max_parallel_items") != max(map(len, expected_waves)):
        raise ExpertOrchestrationError("orchestration plan max_parallel_items is inconsistent")
    if (orchestration_plan.get("execution_mode") != "proposal_only_no_expert_invocation"
            or orchestration_plan.get("executable") is not False
            or orchestration_plan.get("dispatch_authority") != "none"
            or orchestration_plan.get("world_state_mutated") is not False):
        raise ExpertOrchestrationError("orchestration plan carries an invalid execution state")
    if not isinstance(results, list):
        raise ExpertOrchestrationError("results must be a list")
    try:
        result_size = len(json.dumps(results, ensure_ascii=False, separators=(",", ":"),
                                     allow_nan=False).encode("utf-8"))
    except (TypeError, ValueError) as exc:
        raise ExpertOrchestrationError("results must contain finite JSON values") from exc
    if result_size > MAX_RESULT_BATCH_BYTES:
        raise ExpertOrchestrationError("result batch exceeds the bounded size limit")
    expected = {item["work_item_id"]: item for item in plan_items}
    if len(results) > len(expected):
        raise ExpertOrchestrationError("results exceed the bounded work-item count")
    seen: set[str] = set()
    valid_results: list[str] = []
    invalid_results: list[dict[str, str]] = []
    claims: dict[str, list[dict[str, Any]]] = {}
    for index, result in enumerate(results):
        if not isinstance(result, Mapping):
            invalid_results.append({"index": str(index), "reason": "result must be an object"})
            continue
        item_id = result.get("work_item_id")
        if not isinstance(item_id, str) or item_id not in expected:
            invalid_results.append({"index": str(index), "reason": "unknown work_item_id"})
            continue
        if item_id in seen:
            invalid_results.append({"index": str(index), "reason": "duplicate result for work_item_id"})
            continue
        seen.add(item_id)
        item = expected[item_id]
        if (result.get("task_candidate_digest") != orchestration_plan["task_candidate_digest"]
                or result.get("expert_id") != item["expert_id"]
                or result.get("expert_version") != item["expert_version"]):
            invalid_results.append({"index": str(index), "reason": "result provenance does not match plan"})
            continue
        raw_claims = result.get("claims", [])
        if not isinstance(raw_claims, list):
            invalid_results.append({"index": str(index), "reason": "claims must be a list"})
            continue
        if len(raw_claims) > MAX_CLAIMS_PER_RESULT:
            invalid_results.append({"index": str(index), "reason": "claims exceed per-result limit"})
            continue
        result_claim_ids: set[str] = set()
        duplicate_claim_id: str | None = None
        for claim in raw_claims:
            claim_id = claim.get("claim_id") if isinstance(claim, Mapping) else None
            if isinstance(claim_id, str):
                if claim_id in result_claim_ids:
                    duplicate_claim_id = claim_id
                    break
                result_claim_ids.add(claim_id)
        if duplicate_claim_id is not None:
            invalid_results.append({
                "index": str(index),
                "reason": f"duplicate claim_id {duplicate_claim_id} in one result",
            })
            continue
        valid_results.append(item_id)
        for claim_index, claim in enumerate(raw_claims):
            if not isinstance(claim, Mapping):
                invalid_results.append({"index": str(index), "reason": f"claim {claim_index} must be an object"})
                continue
            claim_id = claim.get("claim_id")
            if (not isinstance(claim_id, str) or not claim_id.strip()
                    or len(claim_id) > MAX_CLAIM_ID_LENGTH):
                invalid_results.append({"index": str(index), "reason": f"claim {claim_index} has an invalid claim_id"})
                continue
            evidence = claim.get("evidence_refs", [])
            if (not isinstance(evidence, list)
                    or len(evidence) > MAX_EVIDENCE_REFS_PER_CLAIM
                    or any(not isinstance(ref, str) or not ref.strip()
                           or len(ref) > MAX_EVIDENCE_REF_LENGTH for ref in evidence)):
                invalid_results.append({"index": str(index), "reason": f"claim {claim_id} has invalid or excessive evidence_refs"})
                continue
            try:
                value_size = len(json.dumps(claim.get("value"), ensure_ascii=False,
                                            separators=(",", ":"), allow_nan=False).encode("utf-8"))
            except (TypeError, ValueError):
                invalid_results.append({"index": str(index), "reason": f"claim {claim_id} has a non-JSON value"})
                continue
            if value_size > MAX_CLAIM_VALUE_BYTES:
                invalid_results.append({"index": str(index), "reason": f"claim {claim_id} value exceeds size limit"})
                continue
            claims.setdefault(claim_id, []).append({
                "value": claim.get("value"),
                "evidence_refs": sorted(set(evidence)),
                "work_item_id": item_id,
                "expert_id": item["expert_id"],
            })

    conflicts: list[dict[str, Any]] = []
    accepted: list[dict[str, Any]] = []
    unsupported: list[dict[str, Any]] = []
    for claim_id, entries in sorted(claims.items()):
        values = {_canonical_digest({"value": entry["value"]}) for entry in entries}
        if len(values) > 1:
            conflicts.append({"claim_id": claim_id, "candidates": entries,
                              "resolution": "unresolved_human_or_independent_review_required"})
        elif any(entry["evidence_refs"] for entry in entries):
            accepted.append({"claim_id": claim_id, "value": entries[0]["value"],
                             "evidence_refs": sorted({ref for entry in entries
                                                      for ref in entry["evidence_refs"]}),
                             "contributing_work_items": sorted({entry["work_item_id"]
                                                                for entry in entries})})
        else:
            unsupported.append({"claim_id": claim_id, "reason": "no evidence references supplied"})
    missing = sorted(set(expected) - set(valid_results))
    status = ("conflicts_detected" if conflicts else
              "incomplete" if missing or invalid_results else
              "complete_with_unsupported_claims" if unsupported else "complete")
    return {
        "schema": "adgi-expert-result-reconciliation-v1",
        "plan_digest": supplied_digest,
        "status": status,
        "valid_work_items": sorted(valid_results),
        "missing_work_items": missing,
        "invalid_results": invalid_results,
        "accepted_claims": accepted,
        "unsupported_claims": unsupported,
        "conflicts": conflicts,
        "human_review_required": True,
        "automatic_conflict_resolution": False,
        "executable": False,
        "dispatch_authority": "none",
        "world_state_mutated": False,
    }
