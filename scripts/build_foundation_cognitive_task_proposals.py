"""Draft cognitive-task variants without changing or approving authored scenarios.

All outputs are proposals for expert review. Heuristics identify useful transformation
directions from existing case evidence; they do not assign a validated difficulty.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


def _text(value: Any) -> str:
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, list):
        return "；".join(x.strip() for x in value if isinstance(x, str) and x.strip())
    return ""


def _has_alternatives(solution: str) -> bool:
    lowered = solution.lower()
    return any(word in solution for word in ("或", "否则", "优先", "若", "如果", "同时", "但")) or any(
        marker in lowered for marker in (" or ", " otherwise ", " if ", " whereas ", " but ", " versus ", " vs ")
    )


def _proposals(row: dict[str, Any]) -> list[dict[str, Any]]:
    task = row.get("task") if isinstance(row.get("task"), dict) else {}
    verification = row.get("verification") if isinstance(row.get("verification"), dict) else {}
    prompt = _text(task.get("prompt"))
    context = _text(row.get("context"))
    solution = _text(row.get("expected_solution"))
    failures = _text(row.get("failure_modes", row.get("pitfalls", row.get("pitfall"))))
    method = _text(verification.get("method"))
    proposals = []
    if context and failures:
        proposals.append({
            "mode": "causal_trace_and_failure_prediction",
            "draft_prompt": f"基于场景「{_text(row.get('scenario'))}」，逐步说明以下失效如何从给定条件产生，并指出最早可观测的异常信号：{failures}",
            "evidence_basis": ["context", "failure_modes"],
            "review_needed": "专家确认因果链是否完整、异常信号是否可观测。",
        })
    if context and solution:
        proposals.append({
            "mode": "counterfactual_condition_change",
            "draft_prompt": f"保持场景其他条件不变，只改变一个关键条件：请专家指定改变项后，推演原方案「{solution}」在哪些条件下仍成立、在哪些条件下失效。",
            "evidence_basis": ["context", "expected_solution"],
            "review_needed": "必须由专家补充唯一明确的条件变化；当前草案不自行假设新事实。",
        })
    if solution and _has_alternatives(solution):
        proposals.append({
            "mode": "tradeoff_and_boundary_comparison",
            "draft_prompt": f"比较该方案中已有的不同处理路径：「{solution}」。说明各路径的适用前提、代价与失效边界。",
            "evidence_basis": ["expected_solution"],
            "review_needed": "专家补全可比较的约束、成本指标和边界条件。",
        })
    if method:
        proposals.append({
            "mode": "independent_verification_design",
            "draft_prompt": f"把已有验证方法「{method}」转化为独立可执行的测试：列出输入/夹具、步骤、可观察输出、通过阈值及反例。",
            "evidence_basis": ["verification.method"],
            "review_needed": "专家确认测试可执行、结果可判定且不依赖模型自评。",
        })
    if not proposals:
        proposals.append({
            "mode": "expert_completion_required",
            "draft_prompt": "现有记录缺少足够的场景证据，不能安全生成认知任务变体；请领域专家补齐场景、预期解法和验证方法。",
            "evidence_basis": [],
            "review_needed": "补齐证据前不得进入训练或能力评估。",
        })
    return proposals


def _difficulty_evidence(row: dict[str, Any]) -> dict[str, Any]:
    task = row.get("task") if isinstance(row.get("task"), dict) else {}
    solution = _text(row.get("expected_solution"))
    failures = row.get("failure_modes", row.get("pitfalls", row.get("pitfall")))
    failure_count = len(failures) if isinstance(failures, list) else int(bool(_text(failures)))
    # These are transparent workload signals, not a difficulty score.
    signals = {
        "has_multiple_failure_modes": failure_count > 1,
        "solution_mentions_conditional_or_alternative_paths": _has_alternatives(solution),
        "verification_method_present": bool(_text((row.get("verification") or {}).get("method")))
        if isinstance(row.get("verification"), dict) else False,
        "context_present": bool(_text(row.get("context"))),
        "task_prompt_present": bool(_text(task.get("prompt"))),
    }
    return {
        "status": "heuristic_signals_only_pending_expert_review",
        "signals": signals,
        "proposed_level": None,
        "reason": "No difficulty level is inferred. Experts must judge prerequisite knowledge, reasoning depth, ambiguity, transfer distance, and execution burden.",
    }


def build_cognitive_task_proposals(dataset: dict[str, Any]) -> dict[str, Any]:
    records = dataset.get("records") if isinstance(dataset, dict) else None
    if not isinstance(records, list):
        raise ValueError("dataset must contain a records array")
    seen: set[str] = set()
    output = []
    for row in records:
        if not isinstance(row, dict):
            raise ValueError("every record must be an object")
        rid = row.get("id")
        if not isinstance(rid, str) or not rid.strip() or rid in seen:
            raise ValueError("every record must have a unique non-empty id")
        seen.add(rid)
        output.append({
            "id": rid,
            "source_domain": row.get("domain"),
            "source_scenario": row.get("scenario"),
            "source_task_type": (row.get("task") or {}).get("type") if isinstance(row.get("task"), dict) else None,
            "task_variants": _proposals(row),
            "difficulty_review": _difficulty_evidence(row),
            "review": {"status": "pending", "reviewer": None, "approved_variants": [], "rejected_variants": []},
            "training_eligibility": "not_approved",
        })
    return {
        "schema_version": "adgi.foundation.cognitive_task_proposals.v1",
        "source_dataset": dataset.get("dataset"),
        "source_version": dataset.get("version"),
        "source_record_count": len(records),
        "proposal_record_count": len(output),
        "records": output,
        "policy": {
            "source_records_modified": False,
            "task_variants_are_expert_approved": False,
            "difficulty_is_inferred": False,
            "review_decisions_inferred": False,
            "training_eligibility_granted": False,
            "purpose": "Identify candidate cognitive task transformations and difficulty-review signals without fabricating source facts.",
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Draft expert-reviewable cognitive task variants")
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source = args.dataset.read_bytes()
    result = build_cognitive_task_proposals(json.loads(source))
    result["source_sha256"] = hashlib.sha256(source).hexdigest()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "proposal_record_count": result["proposal_record_count"],
        "source_sha256": result["source_sha256"],
        "all_reviews_pending": all(x["review"]["status"] == "pending" for x in result["records"]),
        "all_training_ineligible": all(x["training_eligibility"] == "not_approved" for x in result["records"]),
        "difficulty_levels_inferred": sum(x["difficulty_review"]["proposed_level"] is not None for x in result["records"]),
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
