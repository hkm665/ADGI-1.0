"""Bounded diagnostics for omitted-variable model misspecification.

This is a finite affine feature-expansion experiment. Residual association is
only a proposal signal; it is not causal evidence or proof that a feature is
missing. Candidate coefficients are searched over caller-declared deltas and
must pass a separate holdout set.
"""
from __future__ import annotations

import argparse
import json
from fractions import Fraction
from pathlib import Path
from typing import Any

from .relation_reasoning import _frac, RelationReasoningError
from .structure_competition import compete_model_structures


def _base_prediction(model: dict[str, Any], state: dict[str, Fraction]) -> Fraction:
    return _frac(model.get("constant", 0)) + sum(
        _frac(coef) * state[name] for name, coef in model.get("coefficients", {}).items()
    )


def diagnose_and_expand(dataset: dict[str, Any], training: list[dict[str, Any]],
                        holdout: list[dict[str, Any]], edit_deltas: list[Any] | None = None,
                        max_candidates: int = 1000) -> dict[str, Any]:
    if not isinstance(dataset, dict) or not isinstance(dataset.get("variables"), list):
        raise RelationReasoningError("dataset.variables must be a list")
    declared = list(dataset["variables"])
    models = dataset.get("models")
    if not isinstance(models, list) or not models:
        raise RelationReasoningError("at least one seed model is required for misspecification diagnosis")
    if not isinstance(models[0], dict) or not isinstance(models[0].get("coefficients"), dict):
        raise RelationReasoningError("the first seed model must contain a coefficients object")
    if not training or not holdout:
        raise RelationReasoningError("training and holdout observations are both required")
    all_obs = training + holdout
    if any(not isinstance(o, dict) or not isinstance(o.get("state"), dict) for o in all_obs):
        raise RelationReasoningError("every observation requires a state object")
    # Candidate feature discovery is TRAIN-only. Validation observations may
    # confirm the schema, but must never introduce a feature into the search.
    if any(not set(declared).issubset(o["state"]) for o in training):
        raise RelationReasoningError("every training observation must contain all declared variables")
    train_extra_sets = [set(o["state"]) - set(declared) for o in training]
    extras = sorted(set.union(*train_extra_sets)) if train_extra_sets else []
    if not extras:
        raise RelationReasoningError("no undeclared feature observed in training data")
    expected_keys = set(declared + extras)
    if any(set(o["state"]) != expected_keys for o in training):
        raise RelationReasoningError("training observations must expose the same declared and candidate features")
    if any(set(o["state"]) != expected_keys for o in holdout):
        raise RelationReasoningError(
            "validation observations must match the training-declared feature schema; "
            "validation-only features cannot enter candidate generation"
        )

    expanded = {"variables": declared + extras, "models": []}
    for model in dataset.get("models", []):
        coeffs = dict(model.get("coefficients", {}))
        for feature in extras:
            coeffs[feature] = "0"
        expanded["models"].append({"id": model["id"], "coefficients": coeffs,
                                   "constant": model.get("constant", "0")})

    seed = expanded["models"][0]
    residual_rows = []
    feature_signals = []
    for obs in training:
        state = {k: _frac(v) for k, v in obs["state"].items()}
        residual = _frac(obs["value"]) - _base_prediction(seed, state)
        residual_rows.append({"observation_id": obs.get("id"), "residual": str(residual)})
    for feature in extras:
        products = [
            (_frac(o["value"]) - _base_prediction(seed, {k: _frac(v) for k, v in o["state"].items()}))
            * _frac(o["state"][feature]) for o in training
        ]
        covariance_numerator = sum(products, Fraction(0))
        feature_signals.append({"feature": feature,
                                "residual_feature_product_sum": str(covariance_numerator),
                                "proposal_signal": "nonzero_residual_association" if covariance_numerator else "no_linear_association_detected"})

    competition = compete_model_structures(
        expanded, training, holdout,
        edit_deltas=["-3", "-2", "-1", "1", "2", "3"] if edit_deltas is None else edit_deltas,
        max_joint_edits=1, max_candidates=max_candidates,
        include_piecewise=False, max_piecewise_candidates=0)
    # Identify candidates that assign a nonzero coefficient to at least one
    # newly exposed feature; zero-extension baselines are not expansion wins.
    expanded_survivors = [m for m in competition["surviving_candidates"]
                          if any(_frac(m.get("coefficients", {}).get(f, 0)) != 0 for f in extras)]
    return {
        "status": "expanded_feature_candidate_survives" if expanded_survivors else competition["status"],
        "diagnostics": {
            "baseline_model_id": seed["id"],
            "training_residuals": residual_rows,
            "candidate_features": feature_signals,
            "interpretation": "Residual-feature association proposes a testable expansion; it does not establish causality or omission."
        },
        "feature_expansion": {"original_variables": declared, "added_candidate_variables": extras,
                              "candidate_feature_source": "TRAIN_ONLY",
                              "validation_used_for": "candidate_evaluation_only",
                              "expanded_survivor_count": len(expanded_survivors),
                              "expanded_survivors": expanded_survivors},
        "competition": competition,
        "limitations": [
            "Only caller-supplied observed features are considered; no latent variable is discovered.",
            "Only finite coefficient deltas around seed models are searched.",
            "Residual association can arise from confounding, measurement error, collinearity or chance.",
            "Holdout success is not global validation or causal identification.",
            "Exact consistency is used; noisy observations require a separate tolerance-aware evaluator."
        ]
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Diagnose bounded affine model misspecification")
    p.add_argument("dataset")
    p.add_argument("training")
    p.add_argument("holdout")
    p.add_argument("--output", default="artifacts/alpha34_model_misspecification.json")
    p.add_argument("--deltas", nargs="*", default=["-3", "-2", "-1", "1", "2", "3"])
    p.add_argument("--max-candidates", type=int, default=1000)
    a = p.parse_args()
    load = lambda x: json.loads(Path(x).read_text(encoding="utf-8"))
    result = diagnose_and_expand(load(a.dataset), load(a.training), load(a.holdout), a.deltas, a.max_candidates)
    out = Path(a.output); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": result["status"], "features": result["feature_expansion"]["added_candidate_variables"],
                      "expanded_survivors": result["feature_expansion"]["expanded_survivor_count"], "output": str(out)}, indent=2))


if __name__ == "__main__":
    main()
