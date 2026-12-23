"""A bounded, auditable propose-observe-reassess exploration loop.

The system proposes inputs but never fabricates observations. A supplied
observation can refute a deterministic affine hypothesis at that point; a
single match only leaves it conditional, never universally validated.
"""
from __future__ import annotations
import argparse, json, re
from fractions import Fraction
from pathlib import Path
from typing import Any
from .active_exploration import find_discriminator
from .cognition import CognitiveStateStore
from .relation_reasoning import _frac, RelationReasoningError


def _validate_dataset(data: dict[str, Any]) -> tuple[list[str], list[dict[str, Any]], dict[str, Any]]:
    if not isinstance(data, dict):
        raise RelationReasoningError("dataset must be an object")
    variables, models, domains = data.get("variables"), data.get("models"), data.get("domains")
    if not isinstance(variables, list) or not variables or len(set(variables)) != len(variables) or not all(isinstance(v, str) and v for v in variables):
        raise RelationReasoningError("variables must be unique non-empty names")
    if not isinstance(models, list) or len(models) < 2:
        raise RelationReasoningError("at least two competing models are required")
    parsed = []
    ids = set()
    for i, model in enumerate(models):
        if not isinstance(model, dict) or not isinstance(model.get("coefficients"), dict):
            raise RelationReasoningError(f"models[{i}] malformed")
        if set(model["coefficients"]) - set(variables):
            raise RelationReasoningError(f"models[{i}] contains unknown variables")
        mid = model.get("id", f"model_{i+1}")
        if not isinstance(mid, str) or not mid or mid in ids:
            raise RelationReasoningError("model ids must be unique non-empty strings")
        ids.add(mid)
        parsed.append({"id": mid, "coefficients": {v: _frac(model["coefficients"].get(v, 0)) for v in variables},
                       "constant": _frac(model.get("constant", 0))})
    # Delegate strict bounded-domain validation to the discriminator.
    find_discriminator({"variables": variables, "models": models, "domains": domains})
    return variables, parsed, domains


def design_experiment(data: dict[str, Any], experiment_id: str) -> dict[str, Any]:
    if not isinstance(experiment_id, str) or not experiment_id.strip():
        raise RelationReasoningError("experiment_id must be a non-empty string")
    variables, models, domains = _validate_dataset(data)
    witness = find_discriminator({"variables": variables, "models": data["models"], "domains": domains})
    if witness["status"] != "discriminator_found":
        return {"status": "no_bounded_experiment", "experiment_id": experiment_id,
                "reason": witness["status"], "search": witness,
                "limitations": ["No discriminating input was found in the supplied finite domain.",
                                "This does not establish global equivalence of the hypotheses."]}
    return {"status": "proposed", "experiment_id": experiment_id,
            "question": "At the proposed input state, what value is actually observed?",
            "proposed_state": witness["witness_state"], "predictions": witness["predictions"],
            "candidate_model_ids": [m["id"] for m in models],
            "model_snapshot": [{"id": m["id"], "coefficients": {k: str(v) for k, v in m["coefficients"].items()},
                                "constant": str(m["constant"])} for m in models],
            "domains": domains,
            "provenance": {"method": "bounded_exhaustive_discriminator_design", "states_tested": witness["states_tested"]},
            "evidence_status": "proposal_only_no_observation_yet",
            "limitations": ["The proposed state is a design suggestion, not a real observation.",
                            "A match at one input does not validate a model globally."]}


def submit_observation(plan: dict[str, Any], observed_value: Any, source: str,
                       ledger_path: str | Path, observation_id: str | None = None) -> dict[str, Any]:
    if not isinstance(plan, dict) or plan.get("status") != "proposed":
        raise RelationReasoningError("only a proposed experiment plan can accept an observation")
    if not isinstance(source, str) or not source.strip():
        raise RelationReasoningError("observation source must be a non-empty string")
    value = _frac(observed_value)
    exp_id = plan.get("experiment_id")
    obs_id = observation_id or f"observation_{exp_id}"
    if not isinstance(obs_id, str) or not obs_id.strip():
        raise RelationReasoningError("observation_id must be a non-empty string")
    predictions = {k: _frac(v) for k, v in plan["predictions"].items()}
    matched = sorted(mid for mid, prediction in predictions.items() if prediction == value)
    rejected = sorted(mid for mid, prediction in predictions.items() if prediction != value)
    store = CognitiveStateStore(ledger_path)
    evidence_content = json.dumps({"experiment_id": exp_id, "state": plan["proposed_state"],
                                   "observed_value": str(value), "source": source,
                                   "prediction_snapshot": plan["predictions"]}, ensure_ascii=False, sort_keys=True)
    store.add_evidence(obs_id, evidence_content, source, f"experiment:{exp_id}")
    claim_ids = {}
    for model_id in plan["candidate_model_ids"]:
        safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", model_id)
        claim_id = f"{exp_id}.{safe}"
        prediction = predictions[model_id]
        store.add_claim(claim_id, f"Hypothesis {model_id} predicts {prediction} at {plan['proposed_state']}.", [obs_id])
        if model_id in matched:
            store.set_claim_status(claim_id, "conditional", "Observed value matches this model at the tested input only; broader validity remains unestablished.")
        else:
            store.set_claim_status(claim_id, "rejected", f"Observed value {value} contradicts deterministic prediction {prediction} at the tested input.")
        claim_ids[model_id] = claim_id
    return {"status": "observation_assessed", "experiment_id": exp_id, "observation_id": obs_id,
            "observed_state": plan["proposed_state"], "observed_value": str(value),
            "matched_models": matched, "refuted_models_at_observed_point": rejected,
            "claim_ids": claim_ids, "ledger_summary": store.summary(),
            "evidence_status": "user_supplied_observation_recorded",
            "limitations": ["The observation is attributed to the supplied source; ADGI has not independently authenticated it.",
                            "Matching one point yields conditional support, not universal validation.",
                            "Refutation applies to the deterministic model as specified at this observed point."]}


def main():
    parser = argparse.ArgumentParser(description="ADGI propose-observe-reassess exploration loop")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("design"); p.add_argument("dataset"); p.add_argument("--experiment-id", required=True); p.add_argument("--output", default="artifacts/alpha17_plan.json")
    o = sub.add_parser("observe"); o.add_argument("plan"); o.add_argument("--value", required=True); o.add_argument("--source", required=True); o.add_argument("--ledger", default="artifacts/cognition_alpha17.json"); o.add_argument("--observation-id")
    args = parser.parse_args()
    if args.command == "design":
        data = json.loads(Path(args.dataset).read_text(encoding="utf-8")); result = design_experiment(data, args.experiment_id)
        out = Path(args.output); out.parent.mkdir(parents=True, exist_ok=True); out.write_text(json.dumps(result, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    else:
        plan = json.loads(Path(args.plan).read_text(encoding="utf-8")); result = submit_observation(plan, args.value, args.source, args.ledger, args.observation_id)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if result["status"] not in {"proposed", "observation_assessed"}: raise SystemExit(2)

if __name__ == "__main__": main()
