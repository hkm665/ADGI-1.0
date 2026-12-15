"""Answer-level evidence-use evaluation with sealed claim labels.

The harness supplies only the question and evidence snippets to the answerer.
Gold claim IDs and expected abstention/conflict labels remain evaluator-side.
This measures structured evidence-use behavior, not general language quality.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Any, Mapping, Sequence


def _validate_cases(cases: Sequence[Mapping[str, Any]]) -> list[dict]:
    if not isinstance(cases, (list, tuple)) or not cases:
        raise ValueError("cases must be a non-empty list or tuple")
    normalized = []
    seen = set()
    for i, case in enumerate(cases):
        if not isinstance(case, Mapping):
            raise TypeError(f"case {i} must be a mapping")
        case_id = case.get("case_id")
        question = case.get("question")
        if not isinstance(case_id, str) or not case_id.strip() or case_id in seen:
            raise ValueError(f"case {i} case_id must be unique and non-empty")
        seen.add(case_id)
        if not isinstance(question, str) or not question.strip():
            raise ValueError(f"case {case_id} question must be non-empty")
        arms = case.get("arms")
        if not isinstance(arms, Mapping) or not arms:
            raise ValueError(f"case {case_id} needs evidence arms")
        clean_arms = {}
        for arm_name, arm in arms.items():
            if not isinstance(arm_name, str) or not arm_name.strip() or not isinstance(arm, Mapping):
                raise ValueError(f"case {case_id} has invalid arm")
            evidence = arm.get("evidence")
            if not isinstance(evidence, (list, tuple)) or any(not isinstance(x, str) or not x.strip() for x in evidence):
                raise ValueError(f"arm {arm_name} evidence must be a list of non-empty strings")
            gold = arm.get("supported_claim_ids")
            if not isinstance(gold, (list, tuple)) or any(not isinstance(x, str) or not x.strip() for x in gold):
                raise ValueError(f"arm {arm_name} supported_claim_ids must be a list of strings")
            if len(set(gold)) != len(gold):
                raise ValueError(f"arm {arm_name} has duplicate gold claim IDs")
            for flag in ("expect_abstain", "expect_conflict"):
                if not isinstance(arm.get(flag), bool):
                    raise ValueError(f"arm {arm_name} requires boolean {flag}")
            clean_arms[arm_name] = {
                "evidence": list(evidence),
                "gold": set(gold),
                "expect_abstain": arm["expect_abstain"],
                "expect_conflict": arm["expect_conflict"],
            }
        normalized.append({"case_id": case_id, "question": question, "arms": clean_arms})
    return normalized


def _ratio(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator else 0.0


def evaluate_evidence_use(
    cases: Sequence[Mapping[str, Any]],
    answerer: Any,
) -> dict:
    """Run no-evidence/verified/conflicting evidence arms through one answerer.

    answerer(question=..., evidence=[...]) returns:
      {"claim_ids": [str, ...], "abstained": bool, "conflict_detected": bool}
    The answerer never receives gold labels.
    """
    normalized = _validate_cases(cases)
    if not callable(answerer):
        raise TypeError("answerer must be callable")
    totals = defaultdict(lambda: {
        "claim_tp": 0, "claim_fp": 0, "claim_fn": 0,
        "abstain_tp": 0, "abstain_fp": 0, "abstain_fn": 0,
        "conflict_tp": 0, "conflict_fp": 0, "conflict_fn": 0,
        "cases": 0,
    })
    results = []
    for case in normalized:
        for arm_name, arm in case["arms"].items():
            response = answerer(question=case["question"], evidence=list(arm["evidence"]))
            if not isinstance(response, Mapping):
                raise TypeError("answerer must return a mapping")
            claims = response.get("claim_ids")
            abstained = response.get("abstained")
            conflict = response.get("conflict_detected")
            if (not isinstance(claims, (list, tuple))
                    or any(not isinstance(x, str) or not x.strip() for x in claims)
                    or len(set(claims)) != len(claims)):
                raise ValueError("answerer claim_ids must be unique non-empty strings")
            if not isinstance(abstained, bool) or not isinstance(conflict, bool):
                raise ValueError("answerer must return boolean abstained and conflict_detected")
            predicted = set(claims)
            gold = arm["gold"]
            metric = totals[arm_name]
            metric["claim_tp"] += len(predicted & gold)
            metric["claim_fp"] += len(predicted - gold)
            metric["claim_fn"] += len(gold - predicted)
            metric["abstain_tp"] += int(abstained and arm["expect_abstain"])
            metric["abstain_fp"] += int(abstained and not arm["expect_abstain"])
            metric["abstain_fn"] += int((not abstained) and arm["expect_abstain"])
            metric["conflict_tp"] += int(conflict and arm["expect_conflict"])
            metric["conflict_fp"] += int(conflict and not arm["expect_conflict"])
            metric["conflict_fn"] += int((not conflict) and arm["expect_conflict"])
            metric["cases"] += 1
            results.append({
                "case_id": case["case_id"],
                "arm": arm_name,
                "predicted_claim_ids": list(claims),
                "abstained": abstained,
                "conflict_detected": conflict,
            })
    summaries = {}
    for arm, m in totals.items():
        precision = _ratio(m["claim_tp"], m["claim_tp"] + m["claim_fp"])
        recall = _ratio(m["claim_tp"], m["claim_tp"] + m["claim_fn"])
        summaries[arm] = {
            "case_count": m["cases"],
            "claim_precision": precision,
            "claim_recall": recall,
            "unsupported_claim_rate": _ratio(m["claim_fp"], m["claim_tp"] + m["claim_fp"]),
            "abstention_precision": _ratio(m["abstain_tp"], m["abstain_tp"] + m["abstain_fp"]),
            "abstention_recall": _ratio(m["abstain_tp"], m["abstain_tp"] + m["abstain_fn"]),
            "conflict_detection_precision": _ratio(m["conflict_tp"], m["conflict_tp"] + m["conflict_fp"]),
            "conflict_detection_recall": _ratio(m["conflict_tp"], m["conflict_tp"] + m["conflict_fn"]),
        }
    return {
        "schema": "adgi-evidence-use-evaluation-v1",
        "metrics_scope": "structured_claim_support_abstention_conflict",
        "arm_summaries": summaries,
        "cases": results,
    }
