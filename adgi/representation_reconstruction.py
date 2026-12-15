"""Bounded representation-space expansion using exact rational arithmetic.

The module tests a declared grammar of feature transformations (squares and
pairwise products). It does not invent arbitrary semantics or establish that
an expanded representation is universally true.
"""
from __future__ import annotations
import argparse
import itertools
import json
from fractions import Fraction
from pathlib import Path
from typing import Any

from .relation_reasoning import RelationReasoningError, _frac


def _rref(matrix: list[list[Fraction]], nvars: int) -> tuple[list[list[Fraction]], list[int]]:
    a = [row[:] for row in matrix]
    pivots: list[int] = []
    r = 0
    for c in range(nvars):
        pivot = next((i for i in range(r, len(a)) if a[i][c] != 0), None)
        if pivot is None:
            continue
        a[r], a[pivot] = a[pivot], a[r]
        scale = a[r][c]
        a[r] = [v / scale for v in a[r]]
        for i in range(len(a)):
            if i != r and a[i][c] != 0:
                factor = a[i][c]
                a[i] = [x - factor * y for x, y in zip(a[i], a[r])]
        pivots.append(c)
        r += 1
        if r == len(a):
            break
    return a, pivots


def _feature_value(feature: tuple[str, ...], state: dict[str, Fraction]) -> Fraction:
    if feature[0] == "var":
        return state[feature[1]]
    if feature[0] == "square":
        return state[feature[1]] ** 2
    if feature[0] == "product":
        return state[feature[1]] * state[feature[2]]
    raise RelationReasoningError("unsupported feature transformation")


def _feature_name(feature: tuple[str, ...]) -> str:
    if feature[0] == "var": return feature[1]
    if feature[0] == "square": return f"{feature[1]}^2"
    return f"{feature[1]}*{feature[2]}"


def _validate(data: dict[str, Any]):
    if not isinstance(data, dict):
        raise RelationReasoningError("input must be an object")
    variables = data.get("variables")
    observations = data.get("observations")
    if (not isinstance(variables, list) or not variables or
        any(not isinstance(v, str) or not v.strip() for v in variables) or
        len(set(variables)) != len(variables)):
        raise RelationReasoningError("variables must be unique non-empty strings")
    if not isinstance(observations, list) or len(observations) < 2:
        raise RelationReasoningError("at least two observations are required")
    parsed = []
    ids = set()
    for i, obs in enumerate(observations):
        if not isinstance(obs, dict):
            raise RelationReasoningError(f"observations[{i}] must be an object")
        oid = obs.get("id", f"obs_{i+1}")
        state = obs.get("state")
        source = obs.get("source")
        if not isinstance(oid, str) or not oid.strip() or oid in ids:
            raise RelationReasoningError("observation ids must be unique non-empty strings")
        if not isinstance(state, dict) or set(state) != set(variables):
            raise RelationReasoningError(f"observation {oid} state must contain exactly declared variables")
        if not isinstance(source, str) or not source.strip():
            raise RelationReasoningError(f"observation {oid} requires a source")
        parsed.append({"id": oid, "state": {v: _frac(state[v]) for v in variables},
                       "value": _frac(obs.get("value")), "source": source})
        ids.add(oid)
    return variables, parsed


def reconstruct_representation(data: dict[str, Any], max_added_features: int = 2,
                                max_candidates: int = 500) -> dict[str, Any]:
    variables, observations = _validate(data)
    if type(max_added_features) is not int or not 0 <= max_added_features <= 3:
        raise RelationReasoningError("max_added_features must be an integer from 0 to 3")
    if type(max_candidates) is not int or not 1 <= max_candidates <= 5000:
        raise RelationReasoningError("max_candidates must be an integer from 1 to 5000")

    base = [("var", v) for v in variables]
    expansions = [("square", v) for v in variables]
    expansions += [("product", a, b) for a, b in itertools.combinations(variables, 2)]
    # The grammar is intentionally finite and visible to the caller.
    candidates = []
    for count in range(0, min(max_added_features, len(expansions)) + 1):
        for extra in itertools.combinations(expansions, count):
            candidates.append(base + list(extra) + [("constant",)])
            if len(candidates) >= max_candidates:
                break
        if len(candidates) >= max_candidates:
            break

    ranked = []
    rejected = []
    for features in candidates:
        names = [_feature_name(f) for f in features if f[0] != "constant"] + ["1"]
        matrix = []
        rhs = []
        for obs in observations:
            row = [_feature_value(f, obs["state"]) if f[0] != "constant" else Fraction(1)
                   for f in features]
            matrix.append(row)
            rhs.append(obs["value"])
        augmented = [row + [b] for row, b in zip(matrix, rhs)]
        rr, pivots = _rref(augmented, len(features))
        inconsistent = any(all(x == 0 for x in row[:len(features)]) and row[len(features)] != 0 for row in rr)
        if inconsistent:
            rejected.append({"features": names, "reason": "observations_inconsistent_with_representation"})
            continue
        coeffs = [Fraction(0)] * len(features)
        for ri, pivot in enumerate(pivots):
            if pivot < len(features):
                coeffs[pivot] = rr[ri][len(features)]
        # Recheck each observation directly, independently of the elimination output.
        mismatches = []
        for obs in observations:
            pred = sum(c * (_feature_value(f, obs["state"]) if f[0] != "constant" else 1)
                       for c, f in zip(coeffs, features))
            if pred != obs["value"]:
                mismatches.append(obs["id"])
        if mismatches:
            rejected.append({"features": names, "reason": "independent_recheck_failed", "observation_ids": mismatches})
            continue
        free_count = len(features) - len([p for p in pivots if p < len(features)])
        added = sum(f[0] != "var" and f[0] != "constant" for f in features)
        ranked.append({"feature_coefficients": {name: str(c) for name, c in zip(names, coeffs)},
                       "feature_count": len(features), "added_transform_count": added,
                       "complexity_score": len(features) + 2 * added,
                       "identifiability": "unique" if free_count == 0 else "underdetermined",
                       "free_parameter_count": free_count,
                       "observation_count": len(observations)})
    ranked.sort(key=lambda x: (x["complexity_score"], x["free_parameter_count"],
                               tuple(x["feature_coefficients"].keys())))
    baseline = next((x for x in ranked if x["added_transform_count"] == 0), None)
    expanded = [x for x in ranked if x["added_transform_count"] > 0]
    return {
        "status": "representation_expansion_found" if expanded else ("baseline_representation_sufficient" if baseline else "no_candidate_representation"),
        "baseline_consistent": baseline is not None,
        "candidate_count": len(candidates),
        "consistent_candidate_count": len(ranked),
        "rejected_candidate_count": len(rejected),
        "ranked_representations": ranked,
        "rejected_representations": rejected,
        "representation_grammar": {"base": [v for v in variables],
            "allowed_transformations": ["square(variable)", "product(pair_of_variables)"],
            "max_added_features": max_added_features},
        "provenance": {"method": "bounded_feature_grammar_exact_rational_elimination",
            "observation_ids": [o["id"] for o in observations],
            "observation_sources": sorted({o["source"] for o in observations})},
        "assumptions": ["The target is deterministic over the supplied state variables.",
            "The candidate representation is a linear combination of the declared basis features."],
        "limitations": ["The transformation grammar is finite and may omit the suitable representation.",
            "An underdetermined fit is one representative solution, not a unique law.",
            "Finite observational fit does not prove causality, global truth, or extrapolation validity.",
            "Source labels are caller-supplied and are not authenticated."]
    }


def main():
    parser = argparse.ArgumentParser(description="Bounded autonomous representation-space expansion")
    parser.add_argument("dataset")
    parser.add_argument("--max-added-features", type=int, default=2)
    parser.add_argument("--max-candidates", type=int, default=500)
    parser.add_argument("--output", default="artifacts/alpha20_representation.json")
    args = parser.parse_args()
    data = json.loads(Path(args.dataset).read_text(encoding="utf-8"))
    result = reconstruct_representation(data, args.max_added_features, args.max_candidates)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("status", "candidate_count", "consistent_candidate_count", "baseline_consistent")}, indent=2))

if __name__ == "__main__":
    main()
