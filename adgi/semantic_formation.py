"""Controlled lexical grounding and compositional semantic formation experiment.

This is a research prototype, not an open-domain natural-language parser. It
learns opaque-token -> grounded-fact candidates from paired utterance/world
observations, preserves ambiguity, and composes independently grounded facts.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Any, Iterable


class SemanticFormationError(ValueError):
    """Raised when a semantic-formation dataset is malformed."""


def _tokens(value: Any, where: str) -> list[str]:
    if isinstance(value, str):
        parts = value.split()
    elif isinstance(value, list) and all(isinstance(x, str) for x in value):
        parts = value[:]
    else:
        raise SemanticFormationError(f"{where}: utterance must be a string or list of tokens")
    if not parts or any(not p.strip() for p in parts):
        raise SemanticFormationError(f"{where}: utterance must contain non-empty tokens")
    if len(parts) != len(set(parts)):
        raise SemanticFormationError(f"{where}: duplicate tokens are not supported in this experiment")
    return parts


def _facts(value: Any, where: str) -> set[str]:
    if not isinstance(value, list) or not value or not all(isinstance(x, str) and x for x in value):
        raise SemanticFormationError(f"{where}: world_facts must be a non-empty list of strings")
    if len(value) != len(set(value)):
        raise SemanticFormationError(f"{where}: duplicate world facts are not supported")
    return set(value)


def learn_lexical_grounding(dataset: dict[str, Any]) -> dict[str, Any]:
    """Infer each token's candidate meaning as the intersection of its contexts.

    The intersection method is intentionally transparent and bounded. A token
    is grounded only when the intersection contains exactly one fact. Zero
    candidates means insufficiently stable evidence; multiple candidates mean
    unresolved ambiguity. It does not infer syntax or word order.
    """
    if not isinstance(dataset, dict) or not isinstance(dataset.get("training"), list):
        raise SemanticFormationError("dataset.training must be a list")
    contexts: dict[str, list[set[str]]] = defaultdict(list)
    for i, row in enumerate(dataset["training"]):
        if not isinstance(row, dict):
            raise SemanticFormationError(f"training[{i}] must be an object")
        ts = _tokens(row.get("utterance"), f"training[{i}].utterance")
        fs = _facts(row.get("world_facts"), f"training[{i}].world_facts")
        for token in ts:
            contexts[token].append(fs)
    if not contexts:
        raise SemanticFormationError("training data contains no tokens")

    lexicon: dict[str, dict[str, Any]] = {}
    for token, examples in sorted(contexts.items()):
        candidates = set.intersection(*examples)
        lexicon[token] = {
            "status": "grounded" if len(candidates) == 1 else ("ambiguous" if candidates else "insufficient_evidence"),
            "candidate_meanings": sorted(candidates),
            "support_count": len(examples),
            "context_count": len(examples),
        }
    return {
        "status": "learned_with_uncertainty",
        "method": "cross_context_fact_intersection",
        "lexicon": lexicon,
        "training_example_count": len(dataset["training"]),
        "token_count": len(lexicon),
        "limitations": [
            "controlled token-to-fact grounding only; no open-domain syntax or morphology",
            "requires paired utterance and world observations",
            "intersection is a simple baseline and can underfit polysemy or correlated facts",
            "does not establish real-world truth beyond supplied observations",
        ],
    }


def interpret_composition(utterance: str | list[str], lexicon_result: dict[str, Any]) -> dict[str, Any]:
    ts = _tokens(utterance, "utterance")
    lexicon = lexicon_result.get("lexicon", {})
    unknown = [t for t in ts if t not in lexicon]
    ambiguous = {t: lexicon[t]["candidate_meanings"] for t in ts
                 if t in lexicon and lexicon[t]["status"] != "grounded"}
    if unknown or ambiguous:
        return {"status": "unknown", "unknown_tokens": unknown,
                "ambiguous_tokens": ambiguous, "predicted_facts": []}
    predicted = sorted({lexicon[t]["candidate_meanings"][0] for t in ts})
    return {"status": "interpreted", "unknown_tokens": [],
            "ambiguous_tokens": {}, "predicted_facts": predicted}


def evaluate_semantic_formation(dataset: dict[str, Any]) -> dict[str, Any]:
    """Learn on training contexts and evaluate compositional held-out cases."""
    learned = learn_lexical_grounding(dataset)
    tests = dataset.get("compositional_holdout", [])
    if not isinstance(tests, list):
        raise SemanticFormationError("compositional_holdout must be a list")
    rows = []
    exact = 0
    unknown_correct = 0
    for i, row in enumerate(tests):
        if not isinstance(row, dict):
            raise SemanticFormationError(f"compositional_holdout[{i}] must be an object")
        expected = _facts(row.get("expected_facts"), f"compositional_holdout[{i}].expected_facts")
        interpreted = interpret_composition(row.get("utterance"), learned)
        if interpreted["status"] == "interpreted":
            passed = set(interpreted["predicted_facts"]) == expected
            exact += int(passed)
        else:
            passed = row.get("expected_status") == "unknown"
            unknown_correct += int(passed)
        rows.append({"utterance": row["utterance"], "status": interpreted["status"],
                     "predicted_facts": interpreted["predicted_facts"],
                     "expected_facts": sorted(expected), "passed": passed})
    total = len(rows)
    return {
        "status": "passed" if total and all(r["passed"] for r in rows) else "failed",
        "learning": learned,
        "composition": {"case_count": total, "exact_match_count": exact,
                        "correct_unknown_count": unknown_correct,
                        "accuracy": (exact + unknown_correct) / total if total else None,
                        "cases": rows},
        "assurance": "bounded controlled experiment; not evidence of general natural-language understanding",
    }


def propose_discriminating_probe(lexicon_result: dict[str, Any], token: str) -> dict[str, Any]:
    """Suggest a contrastive observation when a token has multiple candidates."""
    item = lexicon_result.get("lexicon", {}).get(token)
    if item is None:
        return {"status": "unknown_token", "token": token}
    candidates = item.get("candidate_meanings", [])
    if len(candidates) < 2:
        return {"status": "no_discrimination_needed", "token": token,
                "candidate_meanings": candidates}
    return {
        "status": "probe_proposed", "token": token,
        "candidate_meanings": candidates,
        "probe_requirement": "obtain a new paired example where candidate facts differ in truth value",
        "design": {"include_one_candidate": candidates[0], "exclude_one_candidate": candidates[1]},
        "warning": "This specifies a discriminating observation; it does not fabricate the observation or decide the meaning.",
    }


def main() -> None:
    import argparse
    import json
    from pathlib import Path

    parser = argparse.ArgumentParser(description="Run the bounded ADGI semantic-formation experiment")
    parser.add_argument("dataset", help="JSON dataset with training and compositional_holdout")
    parser.add_argument("--output", default="artifacts/semantic_formation_report.json")
    args = parser.parse_args()
    data = json.loads(Path(args.dataset).read_text(encoding="utf-8"))
    report = evaluate_semantic_formation(data)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": report["status"], "composition": report["composition"],
                      "output": str(output)}, ensure_ascii=False, indent=2))
    if report["status"] != "passed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
