"""Induce a bounded compositional negation marker from contrastive observations.

This experiment learns an opaque prefix/suffix token that reverses proposition
polarity. It relies on the already induced three-token event grammar and is not
an open-domain syntax or natural-language system.
"""
from __future__ import annotations

from typing import Any
from .relational_semantics import (
    RelationalSemanticError, induce_relational_grammar, interpret_event,
)


class SemanticOperatorError(ValueError):
    pass


def _tokens(value: Any, where: str) -> list[str]:
    if isinstance(value, str):
        result = value.split()
    elif isinstance(value, list) and all(isinstance(x, str) and x for x in value):
        result = list(value)
    else:
        raise SemanticOperatorError(f"{where}: utterance must be text or token list")
    if len(result) not in (3, 4) or any(not x for x in result):
        raise SemanticOperatorError(f"{where}: expected a three-token clause with at most one operator")
    return result


def induce_negation_operator(dataset: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(dataset, dict) or not isinstance(dataset.get("training"), list):
        raise SemanticOperatorError("training must be a list")
    base_data = dataset.get("base_grammar")
    if not isinstance(base_data, dict):
        raise SemanticOperatorError("base_grammar must contain relational role-induction training")
    grammar = induce_relational_grammar(base_data)
    if grammar["status"] != "grammar_induced":
        return {"status": "base_grammar_ambiguous", "grammar": grammar,
                "operator": None, "assurance": "bounded negation-marker induction"}

    evidence: dict[tuple[str, str], set[bool]] = {}
    marker_polarities: dict[tuple[str, str], set[bool]] = {}
    valid_rows = []
    for i, row in enumerate(dataset["training"]):
        if not isinstance(row, dict) or not isinstance(row.get("polarity"), bool):
            raise SemanticOperatorError(f"training[{i}] requires boolean polarity")
        toks = _tokens(row.get("utterance"), f"training[{i}].utterance")
        if len(toks) == 3:
            clause = toks
            marker = None
            position = "none"
        else:
            # The known three-token lexical clause must remain contiguous.
            if toks[1:] and all(t in grammar["lexicon"] for t in toks[1:]):
                marker, clause, position = toks[0], toks[1:], "prefix"
            elif all(t in grammar["lexicon"] for t in toks[:3]):
                clause, marker, position = toks[:3], toks[3], "suffix"
            else:
                raise SemanticOperatorError(f"training[{i}] has unknown or misplaced clause tokens")
        interpreted = interpret_event(clause, grammar)
        if interpreted["status"] != "interpreted":
            raise SemanticOperatorError(f"training[{i}] clause cannot be interpreted")
        event = row.get("event")
        if event != interpreted["event"]:
            raise SemanticOperatorError(f"training[{i}] event annotation conflicts with base grammar")
        key = (position, marker or "")
        marker_polarities.setdefault(key, set()).add(row["polarity"])
        valid_rows.append((tuple(clause), row["polarity"], marker, position))

    # A marker is supported only when the same base clause is observed both
    # affirmed and negated, and the marker consistently identifies false.
    candidates = []
    for (position, marker), polarities in marker_polarities.items():
        if position == "none":
            continue
        marked = [r for r in valid_rows if r[2] == marker and r[3] == position]
        if marked and polarities == {False}:
            marked_clauses = {r[0] for r in marked}
            contrast_count = sum(
                1 for clause, polarity, m, pos in valid_rows
                if clause in marked_clauses and polarity is True and m is None
            )
            if contrast_count:
                candidates.append({"marker": marker, "position": position,
                                   "polarity": False, "contrast_count": contrast_count})
    # Ensure no marked form is annotated true and no competing marker is equally plausible.
    if len(candidates) == 1:
        status, operator = "operator_induced", candidates[0]
    else:
        status, operator = ("ambiguous_operator" if candidates else "operator_unidentified"), None
    return {"status": status, "base_grammar": grammar["grammar"],
            "base_lexicon": grammar["lexicon"], "operator": operator,
            "candidate_count": len(candidates), "training_example_count": len(valid_rows),
            "assurance": "controlled single-marker negation induction; no general scope, syntax, tense, or modality"}


def interpret_with_operator(utterance: Any, model: dict[str, Any]) -> dict[str, Any]:
    if model.get("status") != "operator_induced" or not model.get("operator"):
        return {"status": "unknown", "reason": "operator_not_uniquely_induced", "proposition": None}
    toks = _tokens(utterance, "utterance")
    op = model["operator"]
    marker = op["marker"]
    if len(toks) == 3:
        clause, polarity = toks, True
    elif op["position"] == "prefix" and toks[0] == marker:
        clause, polarity = toks[1:], False
    elif op["position"] == "suffix" and toks[-1] == marker:
        clause, polarity = toks[:3], False
    else:
        return {"status": "unknown", "reason": "unrecognized_operator_form", "proposition": None}
    event = interpret_event(clause, {"status": "grammar_induced", "grammar": model["base_grammar"],
                                     "lexicon": model["base_lexicon"]})
    if event["status"] != "interpreted":
        return {"status": "unknown", "reason": "unknown_clause_token", "details": event,
                "proposition": None}
    return {"status": "interpreted", "proposition": {"event": event["event"],
            "polarity": polarity, "truth_condition": "event_holds" if polarity else "event_does_not_hold"}}


def evaluate_semantic_operators(dataset: dict[str, Any]) -> dict[str, Any]:
    model = induce_negation_operator(dataset)
    holdout = dataset.get("holdout")
    if not isinstance(holdout, list) or not holdout:
        raise SemanticOperatorError("holdout must be a non-empty list")
    cases, passed = [], 0
    for i, row in enumerate(holdout):
        actual = interpret_with_operator(row.get("utterance"), model)
        expected = row.get("expected")
        expected_status = row.get("expected_status", "interpreted")
        if expected_status == "unknown":
            ok = actual["status"] == "unknown"
        elif expected_status == "interpreted":
            ok = actual["status"] == "interpreted" and actual["proposition"] == expected
        else:
            raise SemanticOperatorError(f"holdout[{i}].expected_status must be interpreted or unknown")
        passed += int(ok)
        cases.append({"utterance": row.get("utterance"), "actual": actual,
                      "expected_status": expected_status, "expected": expected, "passed": ok})
    success = model["status"] == "operator_induced" and passed == len(cases)
    return {"status": "passed" if success else "failed", "model": model,
            "holdout": {"case_count": len(cases), "passed_count": passed,
                        "accuracy": passed / len(cases), "cases": cases},
            "assurance": "bounded contrastive negation experiment; not general natural-language understanding"}


def main() -> None:
    import argparse
    import json
    from pathlib import Path
    parser = argparse.ArgumentParser(description="Run controlled semantic-operator induction")
    parser.add_argument("dataset")
    parser.add_argument("--output", default="artifacts/semantic_operator_report.json")
    args = parser.parse_args()
    report = evaluate_semantic_operators(json.loads(Path(args.dataset).read_text(encoding="utf-8")))
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": report["status"], "holdout": report["holdout"],
                      "output": str(output)}, ensure_ascii=False, indent=2))
    if report["status"] != "passed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
