"""Bounded discriminating-observation design for competing transfer hypotheses.

This module proposes inputs where supplied candidate equations disagree most.
It does not execute experiments, observe the world, or infer causality.
"""
from __future__ import annotations
import argparse
import itertools
import json
from fractions import Fraction
from pathlib import Path
from typing import Any

from .relation_reasoning import RelationReasoningError, _frac
from .transfer_diagnosis import diagnose_transfer


def _predict(coefficients: dict[str, Any], state: dict[str, Fraction]) -> Fraction:
    total = Fraction(0)
    for feature, raw in coefficients.items():
        c = _frac(raw)
        if feature == "1":
            total += c
        elif "*" in feature:
            a, b = feature.split("*", 1)
            if a not in state or b not in state:
                raise RelationReasoningError(f"unknown feature variable: {feature}")
            total += c * state[a] * state[b]
        elif "^2" in feature:
            v = feature[:-2]
            if v not in state:
                raise RelationReasoningError(f"unknown feature variable: {feature}")
            total += c * state[v] ** 2
        else:
            if feature not in state:
                raise RelationReasoningError(f"unknown feature variable: {feature}")
            total += c * state[feature]
    return total


def _candidate_models(diagnosis: dict[str, Any]) -> list[dict[str, Any]]:
    models = []
    for explanation in diagnosis.get("candidate_explanations", []):
        kind = explanation.get("type")
        if kind in ("affine_parameter_shift_candidate", "same_affine_parameters"):
            params = explanation.get("target_sample_fit", {})
            coeff = dict(params.get("coefficients", {})); coeff["1"] = params.get("intercept", "0")
            models.append({"id": "affine_target_fit", "type": kind, "coefficients": coeff})
        elif kind == "expanded_structure_candidate":
            for i, representation in enumerate(explanation.get("representations", []), 1):
                models.append({"id": f"expanded_{i}", "type": kind,
                               "coefficients": representation.get("feature_coefficients", {})})
    # Deduplicate exact equations; retain one descriptive identity.
    unique = {}
    for model in models:
        signature = tuple(sorted((k, str(_frac(v))) for k, v in model["coefficients"].items()))
        unique.setdefault(signature, model)
    return list(unique.values())


def design_discriminating_observations(data: dict[str, Any], *, points_per_variable: int = 5,
                                       extrapolation: Fraction = Fraction(0),
                                       max_candidates: int = 1000, top_k: int = 10,
                                       max_added_features: int = 2) -> dict[str, Any]:
    if type(points_per_variable) is not int or not 2 <= points_per_variable <= 9:
        raise RelationReasoningError("points_per_variable must be an integer from 2 to 9")
    if type(max_candidates) is not int or not 1 <= max_candidates <= 10000:
        raise RelationReasoningError("max_candidates must be an integer from 1 to 10000")
    if type(top_k) is not int or not 1 <= top_k <= 100:
        raise RelationReasoningError("top_k must be an integer from 1 to 100")
    if extrapolation < 0 or extrapolation > 2:
        raise RelationReasoningError("extrapolation must be between 0 and 2")

    diagnosis = diagnose_transfer(data, max_added_features=max_added_features)
    models = _candidate_models(diagnosis)
    if len(models) < 2:
        return {"status": "no_competing_models", "diagnosis": diagnosis.get("diagnosis"),
                "candidate_models": models, "proposed_observations": [],
                "limitations": ["At least two distinct fitted candidate equations are required.",
                                "No experiment was executed or observation collected."]}

    target = data.get("target_context", {})
    variables = list(target.get("variables", {}))
    observations = data.get("target_observations", [])
    ranges = {}
    for variable in variables:
        values = [_frac(o["state"][variable]) for o in observations]
        lo, hi = min(values), max(values)
        width = hi - lo
        if width == 0:
            width = max(abs(lo), Fraction(1))
        ranges[variable] = (lo - extrapolation * width, hi + extrapolation * width)
    axes = {}
    for variable, (lo, hi) in ranges.items():
        axes[variable] = [lo + (hi - lo) * i / (points_per_variable - 1)
                          for i in range(points_per_variable)]
    grid = itertools.product(*(axes[v] for v in variables))
    observed_states = {tuple(_frac(o["state"][v]) for v in variables) for o in observations}
    scored = []
    for index, values in enumerate(grid):
        if index >= max_candidates:
            break
        state = dict(zip(variables, values))
        key = tuple(values)
        if key in observed_states:
            continue
        predictions = [{"model_id": m["id"], "prediction": str(_predict(m["coefficients"], state))}
                       for m in models]
        numeric = [_frac(p["prediction"]) for p in predictions]
        spread = max(numeric) - min(numeric)
        if spread == 0:
            continue
        outside = any(state[v] < min(_frac(o["state"][v]) for o in observations) or
                      state[v] > max(_frac(o["state"][v]) for o in observations) for v in variables)
        scored.append({"state": {k: str(v) for k, v in state.items()},
                       "predictions": predictions, "disagreement": str(spread),
                       "design_scope": "extrapolation" if outside else "within_observed_variable_ranges",
                       "requires_external_measurement": True})
    scored.sort(key=lambda x: (-_frac(x["disagreement"]), tuple(x["state"].items())))
    return {"status": "designs_generated" if scored else "no_discriminating_design_found",
            "diagnosis": diagnosis.get("diagnosis"),
            "candidate_models": models,
            "design_method": "bounded_grid_maximum_prediction_disagreement",
            "search_space": {"variables": variables,
                "ranges": {k: [str(v[0]), str(v[1])] for k, v in ranges.items()},
                "points_per_variable": points_per_variable,
                "extrapolation_factor": str(extrapolation),
                "candidate_limit": max_candidates},
            "proposed_observations": scored[:top_k],
            "execution_protocol": ["Select a proposed state that is feasible and safe in the real domain.",
                "Obtain a new measurement using an independently documented method.",
                "Record the actual state, measured value, unit, time and provenance.",
                "Append the new observation and rerun transfer diagnosis; do not treat the proposal as evidence."],
            "limitations": ["Grid search is finite and only covers the declared ranges and equations.",
                "Prediction disagreement is a design heuristic, not expected information gain.",
                "Candidate equations inherit all assumptions and errors of the supplied observations.",
                "Extrapolation proposals may be unsafe, infeasible or physically meaningless.",
                "This module does not execute experiments, authenticate measurements or establish causality."]}


def main():
    p = argparse.ArgumentParser(description="Propose observations that discriminate transfer hypotheses")
    p.add_argument("dataset")
    p.add_argument("--points-per-variable", type=int, default=5)
    p.add_argument("--extrapolation", default="0")
    p.add_argument("--top-k", type=int, default=10)
    p.add_argument("--output", default="artifacts/alpha24_experiment_design.json")
    args = p.parse_args()
    data = json.loads(Path(args.dataset).read_text(encoding="utf-8"))
    result = design_discriminating_observations(data, points_per_variable=args.points_per_variable,
        extrapolation=_frac(args.extrapolation), top_k=args.top_k)
    out = Path(args.output); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"status": result["status"], "candidate_model_count": len(result["candidate_models"]),
                      "proposed_observation_count": len(result["proposed_observations"])}, ensure_ascii=False, indent=2))

if __name__ == "__main__": main()
