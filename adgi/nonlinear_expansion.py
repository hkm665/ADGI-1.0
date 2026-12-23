"""Bounded nonlinear feature expansion with train-only generation and holdout checks.

This module proposes square and pairwise-product features from already observed
variables. It is finite feature engineering, not open-ended symbolic regression.
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
from typing import Any
from .relation_reasoning import _frac, RelationReasoningError
from .structure_competition import compete_model_structures
from .model_diagnostics import analyze_competitors


def _feature_specs(variables: list[str], include_squares: bool, include_interactions: bool):
    specs = []
    if include_squares:
        specs.extend((f"sq__{v}", "square", (v,)) for v in variables)
    if include_interactions:
        for i, left in enumerate(variables):
            for right in variables[i+1:]:
                specs.append((f"mul__{left}__{right}", "product", (left, right)))
    return specs


def expand_nonlinear(dataset: dict[str, Any], training: list[dict[str, Any]],
                     holdout: list[dict[str, Any]], deltas: list[Any] | None = None,
                     max_features: int = 12, max_candidates: int = 2000,
                     include_squares: bool = True,
                     include_interactions: bool = True,
                     max_joint_edits: int = 1,
                     diagnostic_states: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    if not isinstance(dataset, dict) or not isinstance(dataset.get("variables"), list) or not dataset["variables"]:
        raise RelationReasoningError("dataset.variables must be a non-empty list")
    variables = dataset["variables"]
    if len(set(variables)) != len(variables) or any(not isinstance(v, str) or not v for v in variables):
        raise RelationReasoningError("variables must be unique non-empty strings")
    if not training or not holdout:
        raise RelationReasoningError("training and holdout observations are both required")
    all_obs = training + holdout
    ids = [o.get("id") for o in all_obs]
    if any(not isinstance(i, str) or not i for i in ids) or len(set(ids)) != len(ids):
        raise RelationReasoningError("all observations require globally unique non-empty IDs")
    for o in all_obs:
        if not isinstance(o, dict) or not isinstance(o.get("state"), dict) or set(o["state"]) != set(variables) or "value" not in o:
            raise RelationReasoningError("each observation must contain exactly the declared variables and a value")
    if not isinstance(max_features, int) or max_features < 0 or not isinstance(max_candidates, int) or max_candidates < 1:
        raise RelationReasoningError("max_features must be non-negative and max_candidates must be positive")
    if not isinstance(max_joint_edits, int) or max_joint_edits < 1:
        raise RelationReasoningError("max_joint_edits must be a positive integer")
    models = dataset.get("models")
    if not isinstance(models, list) or not models:
        raise RelationReasoningError("dataset.models must be a non-empty list")
    specs = _feature_specs(variables, include_squares, include_interactions)
    collisions = sorted({name for name, _, _ in specs} & set(variables))
    if collisions:
        raise RelationReasoningError(f"generated feature names collide with declared variables: {collisions}")
    generated = []
    for name, kind, operands in specs:
        values = []
        for obs in training:
            state = {k: _frac(v) for k, v in obs["state"].items()}
            value = state[operands[0]] ** 2 if kind == "square" else state[operands[0]] * state[operands[1]]
            values.append(value)
        if len(set(values)) > 1:
            generated.append((name, kind, operands))
    if len(generated) > max_features:
        raise RelationReasoningError(f"generated feature count {len(generated)} exceeds max_features={max_features}")
    if not generated:
        return {"status": "no_varying_nonlinear_features", "generated_features": [], "competition": None,
                "limitations": ["Only square and pairwise-product features of supplied variables are considered."]}

    expanded_vars = variables + [x[0] for x in generated]
    def enrich(obs):
        result = dict(obs)
        state = {k: _frac(v) for k, v in obs["state"].items()}
        new_state = dict(obs["state"])
        for name, kind, operands in generated:
            val = state[operands[0]] ** 2 if kind == "square" else state[operands[0]] * state[operands[1]]
            new_state[name] = str(val)
        result["state"] = new_state
        return result
    expanded_models = []
    for model in dataset.get("models", []):
        coeffs = dict(model.get("coefficients", {}))
        for name, _, _ in generated:
            coeffs[name] = "0"
        expanded_models.append({"id": model["id"], "coefficients": coeffs,
                                "constant": model.get("constant", "0")})
    expanded_dataset = {"variables": expanded_vars, "models": expanded_models}
    competition = compete_model_structures(expanded_dataset, [enrich(o) for o in training],
        [enrich(o) for o in holdout], edit_deltas=deltas or ["-3", "-2", "-1", "1", "2", "3"],
        max_joint_edits=max_joint_edits, max_candidates=max_candidates, include_piecewise=False,
        max_piecewise_candidates=0)
    survivors = [m for m in competition["surviving_candidates"]
                 if any(_frac(m.get("coefficients", {}).get(name, 0)) != 0 for name, _, _ in generated)]
    diagnostic_expanded = None
    if diagnostic_states is not None:
        diagnostic_expanded = []
        for probe in diagnostic_states:
            if not isinstance(probe, dict) or set(probe) != set(variables):
                raise RelationReasoningError("each diagnostic state must contain exactly the declared original variables")
            state = {k: _frac(v) for k, v in probe.items()}
            expanded_probe = dict(probe)
            for name, kind, operands in generated:
                value = state[operands[0]] ** 2 if kind == "square" else state[operands[0]] * state[operands[1]]
                expanded_probe[name] = str(value)
            diagnostic_expanded.append(expanded_probe)
    diagnostics = analyze_competitors(survivors, diagnostic_expanded) if survivors else None
    return {
        "status": "nonlinear_feature_candidate_survives" if survivors else competition["status"],
        "feature_generation": {"method": "bounded_square_and_pairwise_product",
            "max_joint_edits": max_joint_edits, "training_observation_ids": [o["id"] for o in training],
            "features": [{"name": n, "kind": k, "operands": list(op)} for n,k,op in generated],
            "holdout_used_for_feature_generation": False},
        "competition": competition,
        "survivors": survivors,
        "model_diagnostics": diagnostics,
        "interpretation": "A surviving engineered feature is a predictive structural candidate on these supplied observations; it does not establish causality or a universal law.",
        "limitations": ["Only supplied variables are transformed; latent variables are not discovered.",
            "Feature grammar is limited to squares and pairwise products.",
            "Joint feature edits are bounded by max_joint_edits; larger interactions may be missed.",
            "Coefficient edits are finite and bounded; a true coefficient outside the delta grid will be missed.",
            "Exact consistency is used; noisy data require a tolerance-aware evaluator.",
            "Holdout success does not prove causality, global truth, or absence of other equivalent models."]}


def main():
    p=argparse.ArgumentParser(description="Bounded nonlinear feature expansion")
    p.add_argument("dataset"); p.add_argument("training"); p.add_argument("holdout")
    p.add_argument("--output", default="artifacts/alpha35_nonlinear_expansion.json")
    p.add_argument("--deltas", nargs="*", default=["-3","-2","-1","1","2","3"])
    p.add_argument("--max-features", type=int, default=12); p.add_argument("--max-candidates", type=int, default=2000)
    p.add_argument("--max-joint-edits", type=int, default=1)
    p.add_argument("--diagnostic-domain", help="JSON file containing caller-supplied probe states")
    a=p.parse_args(); load=lambda x: json.loads(Path(x).read_text(encoding="utf-8"))
    probes = load(a.diagnostic_domain) if a.diagnostic_domain else None
    r=expand_nonlinear(load(a.dataset),load(a.training),load(a.holdout),a.deltas,a.max_features,a.max_candidates,max_joint_edits=a.max_joint_edits,diagnostic_states=probes)
    out=Path(a.output); out.parent.mkdir(parents=True,exist_ok=True); out.write_text(json.dumps(r,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"status":r["status"],"features":len(r.get("feature_generation",{}).get("features",[])),"survivors":len(r.get("survivors",[])),"output":str(out)},ensure_ascii=False,indent=2))
if __name__ == "__main__": main()
