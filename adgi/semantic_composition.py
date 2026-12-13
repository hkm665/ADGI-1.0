"""Induce a bounded binary truth-functional connective from contrastive data.

The learner discovers an opaque token joining two already grounded event clauses
and infers its Boolean truth table. This is a controlled compositional-semantics
experiment, not open-domain syntax or natural-language understanding.
"""
from __future__ import annotations

from typing import Any
from .relational_semantics import induce_relational_grammar, interpret_event


class SemanticCompositionError(ValueError):
    pass


def _clause(tokens: list[str], grammar: dict[str, Any], where: str) -> dict[str, Any]:
    if len(tokens) != 3:
        raise SemanticCompositionError(f"{where}: each clause must contain exactly three tokens")
    result = interpret_event(tokens, grammar)
    if result.get("status") != "interpreted":
        raise SemanticCompositionError(f"{where}: clause contains unknown tokens")
    return result["event"]


def _parse(row: dict[str, Any], grammar: dict[str, Any], where: str):
    utterance = row.get("utterance")
    tokens = utterance.split() if isinstance(utterance, str) else utterance
    if not isinstance(tokens, list) or len(tokens) != 7 or not all(isinstance(t, str) and t for t in tokens):
        raise SemanticCompositionError(f"{where}: expected clause + connective + clause (7 tokens)")
    left = _clause(tokens[:3], grammar, where + ".left")
    right = _clause(tokens[4:], grammar, where + ".right")
    return tokens[3], left, right


def induce_binary_connective(dataset: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(dataset, dict) or not isinstance(dataset.get("training"), list):
        raise SemanticCompositionError("training must be a list")
    base = dataset.get("base_grammar")
    if not isinstance(base, dict):
        raise SemanticCompositionError("base_grammar is required")
    induced = induce_relational_grammar(base)
    if induced.get("status") != "grammar_induced":
        return {"status": "base_grammar_ambiguous", "connective": None}
    grammar = {"status": "grammar_induced", "grammar": induced["grammar"], "lexicon": induced["lexicon"]}
    observations: dict[str, dict[tuple[bool, bool], set[bool]]] = {}
    for i, row in enumerate(dataset["training"]):
        if not isinstance(row, dict) or not all(isinstance(row.get(k), bool) for k in ("left_truth", "right_truth", "result_truth")):
            raise SemanticCompositionError(f"training[{i}] requires boolean left_truth, right_truth, result_truth")
        marker, left, right = _parse(row, grammar, f"training[{i}]")
        if row.get("left_event") != left or row.get("right_event") != right:
            raise SemanticCompositionError(f"training[{i}] event annotations conflict with base grammar")
        key = (row["left_truth"], row["right_truth"])
        observations.setdefault(marker, {}).setdefault(key, set()).add(row["result_truth"])
    candidates = []
    for marker, table in observations.items():
        if len(table) == 4 and all(len(v) == 1 for v in table.values()):
            candidates.append({"marker": marker, "truth_table": [
                {"left": a, "right": b, "result": next(iter(table[(a, b)]))}
                for a, b in ((False, False), (False, True), (True, False), (True, True))
            ]})
    if len(candidates) == 1:
        status, connective = "connective_induced", candidates[0]
    else:
        status, connective = ("ambiguous_connective" if candidates else "connective_unidentified"), None
    return {"status": status, "connective": connective,
            "base_grammar": induced["grammar"], "base_lexicon": induced["lexicon"],
            "candidate_count": len(candidates), "training_example_count": sum(len(v) for v in observations.values()),
            "assurance": "bounded binary truth-functional connective induction; no general clause syntax, quantification, modality, or world-level truth verification"}


def interpret_composition(utterance: Any, model: dict[str, Any], left_truth: Any, right_truth: Any) -> dict[str, Any]:
    if model.get("status") != "connective_induced" or not model.get("connective"):
        return {"status": "unknown", "reason": "connective_not_uniquely_induced", "result_truth": None}
    if not isinstance(left_truth, bool) or not isinstance(right_truth, bool):
        return {"status": "unknown", "reason": "component_truth_unknown", "result_truth": None}
    tokens = utterance.split() if isinstance(utterance, str) else utterance
    if not isinstance(tokens, list) or len(tokens) != 7 or tokens[3] != model["connective"]["marker"]:
        return {"status": "unknown", "reason": "unrecognized_composition", "result_truth": None}
    grammar = {"status": "grammar_induced", "grammar": model["base_grammar"], "lexicon": model["base_lexicon"]}
    try:
        left = _clause(tokens[:3], grammar, "left")
        right = _clause(tokens[4:], grammar, "right")
    except SemanticCompositionError:
        return {"status": "unknown", "reason": "unknown_clause_token", "result_truth": None}
    for item in model["connective"]["truth_table"]:
        if item["left"] == left_truth and item["right"] == right_truth:
            return {"status": "interpreted", "composition": {"left_event": left, "right_event": right,
                    "connective": tokens[3]}, "result_truth": item["result"]}
    return {"status": "unknown", "reason": "truth_table_incomplete", "result_truth": None}


def evaluate_binary_connective(dataset: dict[str, Any]) -> dict[str, Any]:
    model = induce_binary_connective(dataset)
    holdout = dataset.get("holdout")
    if not isinstance(holdout, list) or not holdout:
        raise SemanticCompositionError("holdout must be a non-empty list")
    cases, passed = [], 0
    for i, row in enumerate(holdout):
        actual = interpret_composition(row.get("utterance"), model, row.get("left_truth"), row.get("right_truth"))
        expected = row.get("expected_status", "interpreted")
        ok = (actual["status"] == "unknown") if expected == "unknown" else (
            actual["status"] == "interpreted" and actual["result_truth"] is row.get("expected_result_truth"))
        passed += int(ok)
        cases.append({"utterance": row.get("utterance"), "actual": actual,
                      "expected_status": expected, "expected_result_truth": row.get("expected_result_truth"), "passed": ok})
    return {"status": "passed" if model["status"] == "connective_induced" and passed == len(cases) else "failed",
            "model": model, "holdout": {"case_count": len(cases), "passed_count": passed,
            "accuracy": passed / len(cases), "cases": cases}, "assurance": model.get("assurance")}


def main() -> None:
    import argparse, json
    from pathlib import Path
    parser = argparse.ArgumentParser(description="Run bounded binary connective induction")
    parser.add_argument("dataset")
    parser.add_argument("--output", default="artifacts/semantic_composition_report.json")
    args = parser.parse_args()
    report = evaluate_binary_connective(json.loads(Path(args.dataset).read_text(encoding="utf-8")))
    out = Path(args.output); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": report["status"], "holdout": report["holdout"], "output": str(out)}, ensure_ascii=False, indent=2))
    if report["status"] != "passed": raise SystemExit(1)


if __name__ == "__main__": main()
