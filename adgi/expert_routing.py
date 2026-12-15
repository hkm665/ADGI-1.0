"""Transparent, proposal-only routing to ADGI system-level domain experts.

This router is intentionally lexical and deterministic. It does not claim to
be a learned neural MoE router, does not use model operation hints, and never
grants capability or execution authority.
"""
from __future__ import annotations

import hashlib
import json
from typing import Any, Mapping


ROUTER_VERSION = "adgi-system-expert-router-v1"


# Stable descriptors are system workflows, not neural subnetworks.
# Terms are deliberately conservative and reviewable; routing is a proposal.
EXPERT_REGISTRY: dict[str, dict[str, Any]] = {
    "hr_policy_expert": {
        "version": "1.0.0",
        "domain": "hr_policy",
        "task_families": ["policy_interpretation", "hr_process", "workforce_management"],
        "keywords": (
            "人力资源", "人事", "劳动合同", "薪酬", "工资", "考勤", "绩效",
            "社保", "招聘", "员工政策", "hr", "payroll", "attendance",
            "performance", "labor contract",
        ),
        "evidence_requirements": ["applicable_policy_source", "employee_scope", "effective_time"],
        "execution_class": "advisory",
    },
    "software_engineering_expert": {
        "version": "1.0.0",
        "domain": "software_engineering",
        "task_families": ["code_analysis", "debugging", "testing", "repository_work"],
        "keywords": (
            "代码", "编程", "仓库", "bug", "测试", "pr", "python", "github",
            "api", "函数", "接口", "部署", "commit", "pull request",
        ),
        "evidence_requirements": ["repository_revision", "reproduction_or_test_evidence"],
        "execution_class": "advisory",
    },
    "data_analysis_expert": {
        "version": "1.0.0",
        "domain": "data_analysis",
        "task_families": ["data_quality", "statistics", "metrics", "forecasting"],
        "keywords": (
            "数据分析", "数据集", "报表", "统计", "指标", "csv", "sql",
            "趋势", "预测", "数据质量", "data analysis", "dataset", "statistics",
        ),
        "evidence_requirements": ["data_source", "field_definitions", "analysis_method"],
        "execution_class": "advisory",
    },
    "planning_optimization_expert": {
        "version": "1.0.0",
        "domain": "planning_optimization",
        "task_families": ["task_decomposition", "scheduling", "resource_optimization"],
        "keywords": (
            "任务拆解", "排班", "排程", "优化", "资源分配", "规划", "计划",
            "schedule", "optimize", "optimization", "planning",
        ),
        "evidence_requirements": ["goal", "constraints", "resource_and_time_bounds"],
        "execution_class": "simulation_only",
    },
    "research_expert": {
        "version": "1.0.0",
        "domain": "research",
        "task_families": ["research", "comparison", "source_review"],
        "keywords": (
            "研究", "调研", "比较", "查找", "资料", "最新", "来源", "文献",
            "research", "compare", "sources", "latest",
        ),
        "evidence_requirements": ["source_provenance", "publication_time", "claim_support"],
        "execution_class": "advisory",
    },
}


class ExpertRoutingError(ValueError):
    """Raised when a task candidate cannot be safely evaluated for routing."""


def _digest(value: Mapping[str, Any]) -> str:
    try:
        encoded = json.dumps(value, ensure_ascii=False, sort_keys=True,
                             separators=(",", ":"), allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ExpertRoutingError("task candidate must contain finite JSON values") from exc
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def propose_expert_routes(task_candidate: Mapping[str, Any]) -> dict[str, Any]:
    """Return a provenance-bound routing proposal; never dispatch or authorize."""
    if not isinstance(task_candidate, Mapping):
        raise ExpertRoutingError("task_candidate must be an object")
    if task_candidate.get("schema") != "adgi-task-model-candidate-v1":
        raise ExpertRoutingError("unsupported task candidate schema")
    supplied_digest = task_candidate.get("candidate_digest")
    unsigned = {key: value for key, value in task_candidate.items()
                if key != "candidate_digest"}
    if not isinstance(supplied_digest, str) or _digest(unsigned) != supplied_digest:
        raise ExpertRoutingError("task candidate digest mismatch")
    source_text = task_candidate.get("source_text")
    if not isinstance(source_text, str) or not source_text.strip():
        raise ExpertRoutingError("task candidate source_text is required")
    provenance = task_candidate.get("provenance")
    if not isinstance(provenance, Mapping) or not isinstance(
            provenance.get("source_text_digest"), str):
        raise ExpertRoutingError("task candidate source provenance is incomplete")
    actual_source_digest = hashlib.sha256(source_text.encode("utf-8")).hexdigest()
    if actual_source_digest != provenance["source_text_digest"]:
        raise ExpertRoutingError("source text does not match task candidate provenance")

    normalized = source_text.casefold()
    ranked: list[dict[str, Any]] = []
    for expert_id, descriptor in EXPERT_REGISTRY.items():
        matched = sorted({term for term in descriptor["keywords"]
                          if term.casefold() in normalized})
        if not matched:
            continue
        ranked.append({
            "expert_id": expert_id,
            "expert_version": descriptor["version"],
            "domain": descriptor["domain"],
            "task_families": list(descriptor["task_families"]),
            "matched_terms": matched,
            "lexical_score": len(matched),
            "evidence_requirements": list(descriptor["evidence_requirements"]),
            "execution_class": descriptor["execution_class"],
        })
    ranked.sort(key=lambda item: (-item["lexical_score"], item["expert_id"]))
    top_score = ranked[0]["lexical_score"] if ranked else 0
    tied = len(ranked) > 1 and ranked[1]["lexical_score"] == top_score
    if not ranked:
        status = "no_supported_expert"
        selected = None
        reason = "No registered expert matched the user-authored source text."
    elif tied:
        status = "needs_clarification"
        selected = None
        reason = "Top expert proposals have equal lexical scores; do not silently select one."
    else:
        status = "proposal_ready"
        selected = ranked[0]["expert_id"]
        reason = "A unique lexical leader exists; this is a reviewable proposal, not authorization."

    return {
        "schema": "adgi-expert-routing-proposal-v1",
        "router_version": ROUTER_VERSION,
        "task_candidate_digest": supplied_digest,
        "routing_status": status,
        "selected_expert_id": selected,
        "proposals": ranked[:3],
        "decision_reason": reason,
        "scoring_method": "transparent_unique_keyword_match_count_not_probability",
        "human_review_required": True,
        "capability_id": None,
        "executable": False,
        "user_confirmed": False,
        "dispatch_authority": "none",
        "world_state_mutated": False,
    }
