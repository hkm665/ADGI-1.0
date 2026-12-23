"""Ingest externally collected observations and reassess candidate models.

This module never executes a proposed experiment and never authenticates a source.
It accepts only records explicitly declared as actual measurements, preserves
provenance metadata, compares candidates, and keeps all resulting claims provisional.
"""
from __future__ import annotations
import argparse
import json
from datetime import datetime
from fractions import Fraction
from pathlib import Path
from typing import Any

from .cognition import CognitiveStateStore
from .relation_reasoning import RelationReasoningError, _frac


class ObservationUpdateError(ValueError):
    pass


def _predict(coefficients: dict[str, Any], state: dict[str, Fraction]) -> Fraction:
    total = Fraction(0)
    for feature, raw in coefficients.items():
        coefficient = _frac(raw)
        if feature == "1":
            total += coefficient
        elif "*" in feature:
            left, right = feature.split("*", 1)
            if left not in state or right not in state:
                raise ObservationUpdateError(f"unknown feature variable: {feature}")
            total += coefficient * state[left] * state[right]
        elif "^2" in feature:
            variable = feature[:-2]
            if variable not in state:
                raise ObservationUpdateError(f"unknown feature variable: {feature}")
            total += coefficient * state[variable] ** 2
        else:
            if feature not in state:
                raise ObservationUpdateError(f"unknown feature variable: {feature}")
            total += coefficient * state[feature]
    return total


def _validate_observation(item: dict[str, Any], required_variables: list[str]) -> dict[str, Any]:
    if not isinstance(item, dict):
        raise ObservationUpdateError("observation must be an object")
    required = ("id", "state", "value", "unit", "observed_at", "source", "method", "independence_group", "record_ref")
    missing = [key for key in required if key not in item or item[key] is None or item[key] == ""]
    if missing:
        raise ObservationUpdateError("missing required observation fields: " + ", ".join(missing))
    if not all(isinstance(item[k], str) and item[k].strip() for k in ("id", "unit", "observed_at", "source", "method", "independence_group", "record_ref")):
        raise ObservationUpdateError("id, unit, time, source, method, independence_group and record_ref must be non-empty strings")
    try:
        datetime.fromisoformat(item["observed_at"].replace("Z", "+00:00"))
    except ValueError as exc:
        raise ObservationUpdateError("observed_at must be an ISO-8601 timestamp") from exc
    if item.get("record_status") != "actual_measured":
        raise ObservationUpdateError("only record_status='actual_measured' can enter the evidence update")
    state = item["state"]
    if not isinstance(state, dict) or set(state) != set(required_variables):
        raise ObservationUpdateError("observation state variables must exactly match the target context")
    try:
        normalized_state = {key: _frac(state[key]) for key in required_variables}
        value = _frac(item["value"])
    except (ValueError, TypeError, ZeroDivisionError) as exc:
        raise ObservationUpdateError(f"state and value must be finite rational numbers: {exc}") from exc
    return {**item, "state": {k: str(v) for k, v in normalized_state.items()}, "value": str(value)}


def ingest_and_reassess(design: dict[str, Any], observations: list[dict[str, Any]], *,
                        tolerance: Fraction = Fraction(0), output_unit: str | None = None,
                        ledger_path: str | Path | None = None) -> dict[str, Any]:
    if tolerance < 0:
        raise ObservationUpdateError("tolerance cannot be negative")
    if design.get("status") != "designs_generated":
        raise ObservationUpdateError("design must contain generated candidate models")
    models = design.get("candidate_models", [])
    if len(models) < 2:
        raise ObservationUpdateError("at least two competing candidate models are required")
    proposed = design.get("proposed_observations", [])
    if not proposed:
        raise ObservationUpdateError("design contains no proposed observations")
    variables = list(proposed[0].get("state", {}).keys())
    if not variables:
        raise ObservationUpdateError("proposed observation has no state variables")
    if not isinstance(observations, list) or not observations:
        raise ObservationUpdateError("at least one actual observation is required")
    normalized = [_validate_observation(o, variables) for o in observations]
    ids = [o["id"] for o in normalized]
    if len(ids) != len(set(ids)):
        raise ObservationUpdateError("observation ids must be unique within this batch")
    expected_unit = output_unit or normalized[0]["unit"]
    if any(o["unit"] != expected_unit for o in normalized):
        raise ObservationUpdateError("all observations must use the declared output unit; convert explicitly before ingestion")

    assessments = []
    model_totals = {m["id"]: {"within_tolerance": 0, "outside_tolerance": 0, "absolute_error_sum": Fraction(0)} for m in models}
    for obs in normalized:
        state = {k: _frac(v) for k, v in obs["state"].items()}
        actual = _frac(obs["value"])
        per_model = []
        for model in models:
            predicted = _predict(model.get("coefficients", {}), state)
            error = abs(actual - predicted)
            matched = error <= tolerance
            tally = model_totals[model["id"]]
            tally["within_tolerance" if matched else "outside_tolerance"] += 1
            tally["absolute_error_sum"] += error
            per_model.append({"model_id": model["id"], "prediction": str(predicted),
                              "absolute_error": str(error), "within_tolerance": matched})
        assessments.append({"observation_id": obs["id"], "actual_value": obs["value"],
                            "unit": obs["unit"], "model_assessments": per_model})

    ranked = []
    for model_id, stats in model_totals.items():
        count = len(normalized)
        status = ("supported_on_observed_batch" if stats["outside_tolerance"] == 0
                  else "challenged_by_observed_batch" if stats["within_tolerance"] == 0
                  else "mixed_evidence")
        ranked.append({"model_id": model_id, "assessment": status,
                       "within_tolerance_count": stats["within_tolerance"],
                       "outside_tolerance_count": stats["outside_tolerance"],
                       "mean_absolute_error": str(stats["absolute_error_sum"] / count),
                       "claim_status": "candidate"})
    ranked.sort(key=lambda x: (_frac(x["mean_absolute_error"]), x["model_id"]))

    ledger_result = None
    if ledger_path is not None:
        store = CognitiveStateStore(ledger_path)
        for obs in normalized:
            content = json.dumps({k: obs[k] for k in ("id", "state", "value", "unit", "observed_at", "source", "method", "record_ref", "record_status")}, ensure_ascii=False, sort_keys=True)
            store.add_evidence(obs["id"], content, obs["source"], obs["independence_group"])
        for model in models:
            claim_id = f"model:{model['id']}"
            if claim_id not in store.data["claims"]:
                store.add_claim(claim_id, f"Candidate model {model['id']} remains an explanatory candidate.",
                                [o["id"] for o in normalized])
        ledger_result = store.summary()

    return {"status": "observations_ingested", "observation_count": len(normalized),
            "observations": normalized, "assessments": assessments,
            "candidate_model_updates": ranked,
            "update_policy": ["New measurements update candidate assessments, not truth status.",
                              "A model matching this batch is not globally validated.",
                              "A challenged model is not automatically rejected; measurement error, omitted variables and model misspecification remain possible."],
            "ledger": ledger_result,
            "limitations": ["Source and record references are caller-supplied and not authenticated.",
                            "Tolerance is an explicit measurement/model-error allowance, not learned automatically.",
                            "No causal inference or global model proof is performed."]}


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest external measurements and reassess competing models")
    parser.add_argument("design", help="alpha.24 experiment-design JSON")
    parser.add_argument("observations", help="JSON file containing an observations array")
    parser.add_argument("--tolerance", default="0")
    parser.add_argument("--output-unit", default=None)
    parser.add_argument("--ledger", default=None)
    parser.add_argument("--output", default="artifacts/alpha25_observation_update.json")
    args = parser.parse_args()
    design = json.loads(Path(args.design).read_text(encoding="utf-8"))
    payload = json.loads(Path(args.observations).read_text(encoding="utf-8"))
    result = ingest_and_reassess(design, payload.get("observations"), tolerance=_frac(args.tolerance),
                                 output_unit=args.output_unit, ledger_path=args.ledger)
    path = Path(args.output); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"status": result["status"], "observation_count": result["observation_count"],
                      "candidate_model_updates": result["candidate_model_updates"]}, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
