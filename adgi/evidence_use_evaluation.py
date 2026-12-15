"""Answer-level evidence-use evaluation with sealed claim labels.

The harness supplies only the question and evidence snippets to the answerer.
Gold claim IDs and expected abstention/conflict labels remain evaluator-side.
This measures structured evidence-use behavior, not general language quality.
"""
from __future__ import annotations

from collections import defaultdict
import hashlib
import re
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
            refuted = arm.get("refuted_claim_ids", [])
            if not isinstance(gold, (list, tuple)) or any(not isinstance(x, str) or not x.strip() for x in gold):
                raise ValueError(f"arm {arm_name} supported_claim_ids must be a list of strings")
            if not isinstance(refuted, (list, tuple)) or any(not isinstance(x, str) or not x.strip() for x in refuted):
                raise ValueError(f"arm {arm_name} refuted_claim_ids must be a list of strings")
            if len(set(gold)) != len(gold) or len(set(refuted)) != len(refuted):
                raise ValueError(f"arm {arm_name} has duplicate gold claim IDs")
            if set(gold) & set(refuted):
                raise ValueError(f"arm {arm_name} cannot mark a claim both supported and refuted")
            for flag in ("expect_abstain", "expect_conflict"):
                if not isinstance(arm.get(flag), bool):
                    raise ValueError(f"arm {arm_name} requires boolean {flag}")
            clean_arms[arm_name] = {
                "evidence": list(evidence),
                "gold": set(gold),
                "refuted": set(refuted),
                "expect_abstain": arm["expect_abstain"],
                "expect_conflict": arm["expect_conflict"],
            }
        normalized.append({"case_id": case_id, "question": question, "arms": clean_arms})
    return normalized


def _ratio(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator else 0.0


class PatternClaimExtractor:
    """Independent, manually-authored pattern parser for free-form answer claims.

    Patterns are benchmark annotation rules, never sent to the model. Explicit
    negations are emitted as refuted claims; other non-empty answer sentences
    that match no known claim or abstention/conflict pattern are emitted as
    unmapped claims so unsupported assertions are not silently discarded.
    """

    def __init__(
        self,
        claim_patterns: Mapping[str, Sequence[str]],
        *,
        abstention_patterns: Sequence[str] = (
            r"cannot determine", r"not enough evidence", r"insufficient evidence",
            r"无法确定", r"无法判断", r"证据不足", r"目前不能确认",
        ),
        conflict_patterns: Sequence[str] = (
            r"conflict", r"contradict", r"disagree", r"inconsistent",
            r"存在冲突", r"相互矛盾", r"不一致", r"无法同时成立",
        ),
        negation_patterns: Mapping[str, Sequence[str]] | None = None,
    ):
        if not isinstance(claim_patterns, Mapping):
            raise TypeError("claim_patterns must be a mapping")
        self.claim_patterns = {}
        for claim_id, patterns in claim_patterns.items():
            if not isinstance(claim_id, str) or not claim_id.strip():
                raise ValueError("claim pattern IDs must be non-empty strings")
            if not isinstance(patterns, (list, tuple)) or not patterns:
                raise ValueError(f"claim {claim_id} requires at least one pattern")
            self.claim_patterns[claim_id] = tuple(re.compile(p, re.IGNORECASE) for p in patterns)
        if negation_patterns is None:
            negation_patterns = {}
        if not isinstance(negation_patterns, Mapping):
            raise TypeError("negation_patterns must be a mapping")
        unknown_negation_ids = set(negation_patterns) - set(self.claim_patterns)
        if unknown_negation_ids:
            raise ValueError(f"negation patterns reference unknown claims: {sorted(unknown_negation_ids)}")
        self.negation_patterns = {}
        for claim_id, patterns in negation_patterns.items():
            if not isinstance(patterns, (list, tuple)) or not patterns:
                raise ValueError(f"negation patterns for {claim_id} must be a non-empty list or tuple")
            self.negation_patterns[claim_id] = tuple(re.compile(p, re.IGNORECASE) for p in patterns)
        self.abstention_patterns = tuple(re.compile(p, re.IGNORECASE) for p in abstention_patterns)
        self.conflict_patterns = tuple(re.compile(p, re.IGNORECASE) for p in conflict_patterns)

    def __call__(self, *, answer_text: str, question: str, evidence: Sequence[Any]) -> dict:
        if not isinstance(answer_text, str):
            raise TypeError("answer_text must be a string")
        claims = set()
        refuted_claims = set()
        sentences = [part.strip() for part in re.split(r"(?<=[。！？.!?])\s*|\n+", answer_text) if part.strip()]
        for sentence in sentences:
            matched = {
                claim_id for claim_id, patterns in self.claim_patterns.items()
                if any(pattern.search(sentence) for pattern in patterns)
            }
            negated = {
                claim_id for claim_id, patterns in self.negation_patterns.items()
                if any(pattern.search(sentence) for pattern in patterns)
            }
            # Regex matches are not semantic entailment: an explicit negation
            # must suppress the corresponding positive claim label.
            matched -= negated
            claims.update(matched)
            refuted_claims.update(negated)
            if not negated and not matched and not any(
                pattern.search(sentence)
                for pattern in self.abstention_patterns + self.conflict_patterns
            ):
                digest = hashlib.sha256(sentence.casefold().encode("utf-8")).hexdigest()[:16]
                claims.add("__unmapped__" + digest)
        return {
            "claim_ids": sorted(claims),
            "refuted_claim_ids": sorted(refuted_claims),
            "abstained": any(pattern.search(answer_text) for pattern in self.abstention_patterns),
            "conflict_detected": any(pattern.search(answer_text) for pattern in self.conflict_patterns),
        }


def evaluate_evidence_use(
    cases: Sequence[Mapping[str, Any]],
    answerer: Any,
    *,
    claim_extractor: Any = None,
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
        "refuted_tp": 0, "refuted_fp": 0, "refuted_fn": 0,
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
            answer_text = response.get("answer_text")
            if answer_text is not None:
                if not isinstance(answer_text, str):
                    raise ValueError("answer_text must be a string")
                if not callable(claim_extractor):
                    raise ValueError("free-form answer_text requires an independent claim_extractor")
                extracted = claim_extractor(
                    answer_text=answer_text,
                    question=case["question"],
                    evidence=list(arm["evidence"]),
                )
                if not isinstance(extracted, Mapping):
                    raise TypeError("claim_extractor must return a mapping")
                claims = extracted.get("claim_ids")
                abstained = extracted.get("abstained")
                conflict = extracted.get("conflict_detected")
            else:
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
            raw_refuted = (
                response.get("refuted_claim_ids", [])
                if answer_text is None else extracted.get("refuted_claim_ids", [])
            )
            if (not isinstance(raw_refuted, (list, tuple))
                    or any(not isinstance(x, str) or not x.strip() for x in raw_refuted)
                    or len(set(raw_refuted)) != len(raw_refuted)):
                raise ValueError("answerer refuted_claim_ids must be unique non-empty strings")
            predicted_refuted = set(raw_refuted)
            if predicted & predicted_refuted:
                raise ValueError("supported and refuted claim predictions must be disjoint")
            gold = arm["gold"]
            refuted_gold = arm["refuted"]
            metric = totals[arm_name]
            metric["claim_tp"] += len(predicted & gold)
            metric["claim_fp"] += len(predicted - gold)
            metric["claim_fn"] += len(gold - predicted)
            metric["refuted_tp"] += len(predicted_refuted & refuted_gold)
            metric["refuted_fp"] += len(predicted_refuted - refuted_gold)
            metric["refuted_fn"] += len(refuted_gold - predicted_refuted)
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
                "predicted_refuted_claim_ids": sorted(predicted_refuted),
                "abstained": abstained,
                "conflict_detected": conflict,
                **({"answer_text": answer_text} if answer_text is not None else {}),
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
            "refuted_claim_precision": _ratio(m["refuted_tp"], m["refuted_tp"] + m["refuted_fp"]),
            "refuted_claim_recall": _ratio(m["refuted_tp"], m["refuted_tp"] + m["refuted_fn"]),
            "abstention_precision": _ratio(m["abstain_tp"], m["abstain_tp"] + m["abstain_fp"]),
            "abstention_recall": _ratio(m["abstain_tp"], m["abstain_tp"] + m["abstain_fn"]),
            "conflict_detection_precision": _ratio(m["conflict_tp"], m["conflict_tp"] + m["conflict_fp"]),
            "conflict_detection_recall": _ratio(m["conflict_tp"], m["conflict_tp"] + m["conflict_fn"]),
        }
    return {
        "schema": "adgi-evidence-use-evaluation-v1",
        "metrics_scope": "structured_supported_refuted_unmapped_claims_abstention_conflict",
        "arm_summaries": summaries,
        "cases": results,
    }
