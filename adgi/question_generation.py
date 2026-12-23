"""Generate proof-seeking questions from an explicit affine relation set.

This is bounded question generation over linear forms, not open-domain curiosity
or arbitrary theorem discovery. Every positive answer carries a derivation.
"""
from __future__ import annotations
import argparse
import json
from fractions import Fraction
from pathlib import Path
from typing import Any
from .relation_reasoning import _frac, _solve, RelationReasoningError


def generate_relation_questions(data: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(data, dict):
        raise RelationReasoningError("input must be an object")
    variables = data.get("variables")
    relations = data.get("relations")
    if not isinstance(variables, list) or not variables or len(set(variables)) != len(variables) or not all(isinstance(v, str) and v for v in variables):
        raise RelationReasoningError("variables must be a non-empty list of unique names")
    if not isinstance(relations, list) or not relations:
        raise RelationReasoningError("relations must be a non-empty list")
    n = len(variables)
    rows: list[list[Fraction]] = []
    ids: list[str] = []
    for i, item in enumerate(relations):
        if not isinstance(item, dict) or not isinstance(item.get("coefficients"), dict):
            raise RelationReasoningError(f"relations[{i}] malformed")
        if set(item["coefficients"]) - set(variables):
            raise RelationReasoningError(f"relations[{i}] contains unknown variables")
        coeffs = [_frac(item["coefficients"].get(v, 0)) for v in variables]
        if not any(coeffs):
            raise RelationReasoningError(f"relations[{i}] has all-zero coefficients")
        rows.append(coeffs + [_frac(item.get("constant"))])
        ids.append(str(item.get("id", f"r{i+1}")))

    # Check inconsistency before generating any questions.
    matrix = [[rows[k][col] for k in range(len(rows))] for col in range(n)]
    rhs = [row[n] for row in rows]
    # A zero coefficient target with nonzero RHS is inconsistent in the row space.
    consistency_matrix = [[rows[k][col] for k in range(len(rows))] for col in range(n)]
    # Solve A^T lambda = 0; a nonzero lambda with lambda*b != 0 is a contradiction.
    zero = [Fraction(0)] * n
    # Rank-based consistency via exact row reduction on augmented equations.
    from .relation_reasoning import _rref
    reduced, _ = _rref(rows, n)
    if any(all(v == 0 for v in row[:n]) and row[n] != 0 for row in reduced):
        return {"status": "inconsistent_relation_set", "questions": [], "redundancy": [],
                "conflict": "input equations imply 0 = nonzero", "input_relation_ids": ids}

    forms: list[tuple[str, list[Fraction]]] = []
    for i, name in enumerate(variables):
        c = [Fraction(0)] * n; c[i] = Fraction(1)
        forms.append((f"determine_{name}", c))
    for i in range(n):
        for j in range(i + 1, n):
            for sign in (1, -1):
                c = [Fraction(0)] * n; c[i] = Fraction(1); c[j] = Fraction(sign)
                op = "+" if sign == 1 else "-"
                forms.append((f"determine_{variables[i]}_{'sum' if sign == 1 else 'difference'}_{variables[j]}", c))

    questions = []
    for qid, coeff in forms:
        lam = _solve(matrix, coeff, len(rows))
        if lam is None:
            questions.append({"id": qid, "question": f"Can the given relations determine {qid.removeprefix('determine_')} uniquely?",
                              "answer_status": "not_determined_by_current_relations", "answer": None,
                              "reason": "target_linear_form_not_in_row_span"})
            continue
        value = sum(lam[k] * rhs[k] for k in range(len(rows)))
        source_ids = [ids[k] for k, v in enumerate(lam) if v]
        questions.append({"id": qid, "question": f"What value is forced for {qid.removeprefix('determine_')}?",
                          "answer_status": "entailed", "answer": str(value),
                          "proof": {ids[k]: str(v) for k, v in enumerate(lam) if v},
                          "source_relation_ids": source_ids})

    redundancy = []
    for idx, row in enumerate(rows):
        others = [r for j, r in enumerate(rows) if j != idx]
        if not others:
            implied = False; proof = None
        else:
            other_matrix = [[others[k][col] for k in range(len(others))] for col in range(n)]
            lam = _solve(other_matrix, row[:n], len(others))
            implied = lam is not None and sum(lam[k] * others[k][n] for k in range(len(others))) == row[n]
            proof = ({ids[j]: str(lam[k]) for k, j in enumerate([j for j in range(len(rows)) if j != idx]) if lam[k]} if implied else None)
        redundancy.append({"relation_id": ids[idx], "redundant_given_others": implied, "proof": proof})

    return {"status": "consistent_relation_set", "variables": variables,
            "generated_question_count": len(questions), "questions": questions,
            "redundancy_analysis": redundancy,
            "provenance": {"method": "bounded_linear_form_question_generation", "source": data.get("source", "unspecified"),
                           "proof_basis": "exact_fraction_linear_combination"},
            "limitations": ["Questions are generated only for each variable and pairwise sum/difference.",
                            "No open-ended goals or causal questions are generated.",
                            "An entailed answer is only as sound as its supplied premises."]}


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate proof-seeking questions from affine relations")
    parser.add_argument("dataset")
    parser.add_argument("--output", default="artifacts/generated_questions.json")
    args = parser.parse_args()
    data = json.loads(Path(args.dataset).read_text(encoding="utf-8"))
    result = generate_relation_questions(data)
    output = Path(args.output); output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"status": result["status"], "questions": result.get("generated_question_count", 0),
                      "entailed": sum(q["answer_status"] == "entailed" for q in result.get("questions", [])),
                      "output": str(output)}, ensure_ascii=False, indent=2))
    if result["status"] != "consistent_relation_set":
        raise SystemExit(2)

if __name__ == "__main__":
    main()
