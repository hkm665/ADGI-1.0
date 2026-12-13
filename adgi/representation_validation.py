"""Train/holdout evaluation for bounded representation candidates.

This module separates candidate fitting from prediction assessment. It uses an
explicit caller-supplied holdout set, exact rational arithmetic, and a finite
feature grammar; it does not claim global validity or causal discovery.
"""
from __future__ import annotations
import argparse
import itertools
import json
from fractions import Fraction
from pathlib import Path
from typing import Any

from .relation_reasoning import RelationReasoningError, _frac
from .representation_reconstruction import _feature_value, _feature_name, _rref


def _parse(data: dict[str, Any]):
    if not isinstance(data, dict):
        raise RelationReasoningError("input must be an object")
    variables, observations = data.get("variables"), data.get("observations")
    holdout_ids = data.get("holdout_ids")
    if not isinstance(variables, list) or not variables or any(not isinstance(v, str) or not v.strip() for v in variables) or len(set(variables)) != len(variables):
        raise RelationReasoningError("variables must be unique non-empty strings")
    if not isinstance(observations, list) or len(observations) < 3:
        raise RelationReasoningError("at least three observations are required")
    if not isinstance(holdout_ids, list) or not holdout_ids or any(not isinstance(x, str) or not x.strip() for x in holdout_ids) or len(set(holdout_ids)) != len(holdout_ids):
        raise RelationReasoningError("holdout_ids must be a non-empty list of unique observation ids")
    parsed, seen = [], set()
    for i, obs in enumerate(observations):
        if not isinstance(obs, dict): raise RelationReasoningError(f"observations[{i}] must be an object")
        oid, state, source = obs.get("id", f"obs_{i+1}"), obs.get("state"), obs.get("source")
        if not isinstance(oid, str) or not oid.strip() or oid in seen: raise RelationReasoningError("observation ids must be unique non-empty strings")
        if not isinstance(state, dict) or set(state) != set(variables): raise RelationReasoningError(f"observation {oid} state must contain exactly declared variables")
        if not isinstance(source, str) or not source.strip(): raise RelationReasoningError(f"observation {oid} requires a source")
        parsed.append({"id": oid, "state": {v: _frac(state[v]) for v in variables}, "value": _frac(obs.get("value")), "source": source})
        seen.add(oid)
    if not set(holdout_ids) <= seen: raise RelationReasoningError("holdout_ids contain unknown observations")
    train = [o for o in parsed if o["id"] not in set(holdout_ids)]
    holdout = [o for o in parsed if o["id"] in set(holdout_ids)]
    if len(train) < 2: raise RelationReasoningError("at least two training observations are required")
    return variables, train, holdout


def evaluate_representations(data: dict[str, Any], max_added_features: int = 2, max_candidates: int = 500) -> dict[str, Any]:
    variables, train, holdout = _parse(data)
    if type(max_added_features) is not int or not 0 <= max_added_features <= 3: raise RelationReasoningError("max_added_features must be an integer from 0 to 3")
    if type(max_candidates) is not int or not 1 <= max_candidates <= 5000: raise RelationReasoningError("max_candidates must be an integer from 1 to 5000")
    base = [("var", v) for v in variables]
    extra = [("square", v) for v in variables] + [("product", a, b) for a, b in itertools.combinations(variables, 2)]
    feature_sets = []
    for n in range(min(max_added_features, len(extra)) + 1):
        for chosen in itertools.combinations(extra, n):
            feature_sets.append(base + list(chosen) + [("constant",)])
            if len(feature_sets) >= max_candidates: break
        if len(feature_sets) >= max_candidates: break
    evaluated, skipped = [], []
    for features in feature_sets:
        names = [_feature_name(f) for f in features if f[0] != "constant"] + ["1"]
        matrix = [[_feature_value(f, o["state"]) if f[0] != "constant" else Fraction(1) for f in features] for o in train]
        rhs = [o["value"] for o in train]
        rr, pivots = _rref([row + [b] for row, b in zip(matrix, rhs)], len(features))
        inconsistent = any(all(x == 0 for x in row[:len(features)]) and row[len(features)] != 0 for row in rr)
        if inconsistent:
            skipped.append({"features": names, "reason": "training_inconsistent"}); continue
        if len([p for p in pivots if p < len(features)]) < len(features):
            skipped.append({"features": names, "reason": "training_fit_underdetermined"}); continue
        coeffs = [Fraction(0)] * len(features)
        for ri, pivot in enumerate(pivots):
            if pivot < len(features): coeffs[pivot] = rr[ri][len(features)]
        checks = []
        for obs in holdout:
            pred = sum(c * (_feature_value(f, obs["state"]) if f[0] != "constant" else 1) for c, f in zip(coeffs, features))
            checks.append({"observation_id": obs["id"], "predicted": str(pred), "observed": str(obs["value"]), "match": pred == obs["value"]})
        added = sum(f[0] not in ("var", "constant") for f in features)
        matches = sum(x["match"] for x in checks)
        evaluated.append({"features": names, "coefficients": {n: str(c) for n, c in zip(names, coeffs)},
            "complexity": len(features) + 2 * added, "added_transform_count": added,
            "holdout_match_count": matches, "holdout_count": len(holdout),
            "holdout_accuracy": str(Fraction(matches, len(holdout))), "holdout_checks": checks,
            "generalization_status": "passed_holdout" if matches == len(holdout) else "failed_holdout"})
    evaluated.sort(key=lambda x: (-x["holdout_match_count"], x["complexity"], x["features"]))
    passed = [x for x in evaluated if x["generalization_status"] == "passed_holdout"]
    baseline_passed = any(x["added_transform_count"] == 0 for x in passed)
    expanded_passed = any(x["added_transform_count"] > 0 for x in passed)
    return {"status": "expanded_representation_generalizes" if expanded_passed and not baseline_passed else "baseline_generalizes" if baseline_passed else "no_candidate_generalizes",
        "candidate_count": len(feature_sets), "evaluated_count": len(evaluated), "skipped_count": len(skipped),
        "training_observation_ids": [o["id"] for o in train], "holdout_observation_ids": [o["id"] for o in holdout],
        "ranked_candidates": evaluated, "skipped_candidates": skipped,
        "selection_rule": "maximize exact holdout matches, then minimize declared feature complexity; ties remain visible",
        "provenance": {"training_sources": sorted({o["source"] for o in train}), "holdout_sources": sorted({o["source"] for o in holdout}), "method": "finite_feature_grammar_exact_rational_train_holdout"},
        "assumptions": ["Target is deterministic over supplied variables.", "Candidate is a linear combination of base, square, and pairwise-product features.", "Holdout observations were designated by the caller before evaluation."],
        "limitations": ["A finite holdout set does not prove global validity or causality.", "Source labels are caller-supplied and unauthenticated.", "Candidates underdetermined on training data are skipped rather than assigned arbitrary coefficients.", "No statistical confidence interval is inferred from this small deterministic sample."]}


def main():
    p = argparse.ArgumentParser(description="Train/holdout evaluation of bounded ADGI representations")
    p.add_argument("dataset"); p.add_argument("--max-added-features", type=int, default=2); p.add_argument("--max-candidates", type=int, default=500)
    p.add_argument("--output", default="artifacts/alpha21_representation_validation.json"); a = p.parse_args()
    data = json.loads(Path(a.dataset).read_text(encoding="utf-8"))
    result = evaluate_representations(data, a.max_added_features, a.max_candidates)
    out = Path(a.output); out.parent.mkdir(parents=True, exist_ok=True); out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("status", "candidate_count", "evaluated_count", "skipped_count")}, indent=2))

if __name__ == "__main__": main()
