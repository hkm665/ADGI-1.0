"""Induce a tiny compositional grammar from paired utterance/event observations.

This controlled experiment infers a positional role order and opaque token
meanings jointly. It is not a general natural-language parser.
"""
from __future__ import annotations

from collections import defaultdict
from itertools import permutations
from typing import Any


ROLES = ("agent", "action", "patient")


class RelationalSemanticError(ValueError):
    pass


def _row_tokens(value: Any, where: str) -> list[str]:
    if isinstance(value, str):
        tokens = value.split()
    elif isinstance(value, list) and all(isinstance(x, str) for x in value):
        tokens = list(value)
    else:
        raise RelationalSemanticError(f"{where}: utterance must be text or token list")
    if len(tokens) != 3 or any(not t for t in tokens):
        raise RelationalSemanticError(f"{where}: exactly three non-empty tokens are required")
    return tokens


def _event(value: Any, where: str) -> dict[str, str]:
    if not isinstance(value, dict) or set(value) != set(ROLES):
        raise RelationalSemanticError(f"{where}: event must contain exactly {ROLES}")
    if not all(isinstance(value[k], str) and value[k] for k in ROLES):
        raise RelationalSemanticError(f"{where}: event role values must be non-empty strings")
    return {k: value[k] for k in ROLES}


def induce_relational_grammar(dataset: dict[str, Any]) -> dict[str, Any]:
    """Find the positional-role permutation with greatest token/value consistency.

    For each candidate permutation, every opaque token must map consistently
    to one grounded value, regardless of whether it appears as agent or patient.
    Ties are retained as ambiguous rather than silently resolved.
    """
    training = dataset.get("training") if isinstance(dataset, dict) else None
    if not isinstance(training, list) or len(training) < 3:
        raise RelationalSemanticError("training must contain at least three paired examples")
    rows = []
    for i, row in enumerate(training):
        if not isinstance(row, dict):
            raise RelationalSemanticError(f"training[{i}] must be an object")
        rows.append((_row_tokens(row.get("utterance"), f"training[{i}].utterance"),
                     _event(row.get("event"), f"training[{i}].event")))

    candidates = []
    for order in permutations(ROLES):
        token_values: dict[str, set[str]] = defaultdict(set)
        occurrences: dict[str, int] = defaultdict(int)
        for tokens, event in rows:
            for pos, token in enumerate(tokens):
                token_values[token].add(event[order[pos]])
                occurrences[token] += 1
        conflicts = sum(max(0, len(values) - 1) for values in token_values.values())
        consistency = sum(1 for values in token_values.values() if len(values) == 1)
        coverage = len(token_values)
        candidates.append({
            "position_roles": list(order), "conflict_count": conflicts,
            "consistent_token_count": consistency, "token_count": coverage,
            "token_values": {t: sorted(v) for t, v in sorted(token_values.items())},
            "occurrences": dict(sorted(occurrences.items())),
        })
    min_conflicts = min(c["conflict_count"] for c in candidates)
    best = [c for c in candidates if c["conflict_count"] == min_conflicts]
    # Require the best grammar to be uniquely determined and every token stable.
    stable = [c for c in best if all(len(v) == 1 for v in c["token_values"].values())]
    if len(stable) == 1:
        chosen = stable[0]
        status = "grammar_induced"
        lexicon = {t: next(iter(v)) for t, v in chosen["token_values"].items()}
    else:
        chosen = None
        status = "ambiguous_grammar" if stable or len(best) > 1 else "inconsistent_training"
        lexicon = {}
    return {
        "status": status,
        "role_order_candidates": [c["position_roles"] for c in best],
        "best_conflict_count": min_conflicts,
        "grammar": chosen["position_roles"] if chosen else None,
        "lexicon": lexicon,
        "candidate_count": len(candidates),
        "training_example_count": len(rows),
        "assurance": "controlled three-token transitive-event induction; no open-domain syntax or morphology",
    }


def interpret_event(utterance: str | list[str], model: dict[str, Any]) -> dict[str, Any]:
    tokens = _row_tokens(utterance, "utterance")
    if model.get("status") != "grammar_induced" or not model.get("grammar"):
        return {"status": "unknown", "reason": "grammar_not_uniquely_induced", "event": None}
    unknown = [t for t in tokens if t not in model["lexicon"]]
    if unknown:
        return {"status": "unknown", "unknown_tokens": unknown, "event": None}
    event = {role: model["lexicon"][token]
             for token, role in zip(tokens, model["grammar"])}
    return {"status": "interpreted", "unknown_tokens": [], "event": event}


def evaluate_relational_semantics(dataset: dict[str, Any]) -> dict[str, Any]:
    model = induce_relational_grammar(dataset)
    tests = dataset.get("holdout", [])
    if not isinstance(tests, list) or not tests:
        raise RelationalSemanticError("holdout must be a non-empty list")
    cases = []
    passed = 0
    for i, row in enumerate(tests):
        if not isinstance(row, dict):
            raise RelationalSemanticError(f"holdout[{i}] must be an object")
        actual = interpret_event(row.get("utterance"), model)
        expected_status = row.get("expected_status", "interpreted")
        expected = row.get("expected_event")
        if expected_status == "interpreted":
            expected = _event(expected, f"holdout[{i}].expected_event")
            ok = actual["status"] == "interpreted" and actual["event"] == expected
        elif expected_status == "unknown":
            ok = actual["status"] == "unknown"
        else:
            raise RelationalSemanticError(f"holdout[{i}].expected_status must be interpreted or unknown")
        passed += int(ok)
        cases.append({"utterance": row.get("utterance"), "actual": actual,
                      "expected_status": expected_status, "expected_event": expected, "passed": ok})
    return {"status": "passed" if passed == len(cases) and model["status"] == "grammar_induced" else "failed",
            "model": model, "holdout": {"case_count": len(cases), "passed_count": passed,
            "accuracy": passed / len(cases), "cases": cases},
            "assurance": "bounded grammar-induction experiment; not general natural-language understanding"}


def main() -> None:
    import argparse
    import json
    from pathlib import Path
    parser = argparse.ArgumentParser(description="Run controlled relational semantic induction")
    parser.add_argument("dataset")
    parser.add_argument("--output", default="artifacts/relational_semantics_report.json")
    args = parser.parse_args()
    report = evaluate_relational_semantics(json.loads(Path(args.dataset).read_text(encoding="utf-8")))
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": report["status"], "holdout": report["holdout"], "output": str(output)}, ensure_ascii=False, indent=2))
    if report["status"] != "passed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
