"""Audit whether interventional language-grounding effects transport across environments.

This is a diagnostic layered over the existing factorial causal-grounding learner.
It separates (1) effect stability from (2) raw outcome-prediction transfer, because
an environment may shift its baseline while preserving causal effects.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean
from typing import Any

from adgi.causal_grounding import learn_interventional_grounding


class TransportabilityAuditError(ValueError):
    pass


def _group_by_block(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    groups: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        groups.setdefault(str(row["block"]), []).append(row)
    return groups


def _fit_block_effects(
    block_rows: list[dict[str, Any]],
    validation_rows: list[dict[str, Any]],
    protocol: str,
) -> dict[str, float]:
    result = learn_interventional_grounding({
        "assignment_protocol": protocol,
        "training": block_rows,
        "holdout": validation_rows,
        "max_interaction_order": 2,
    })
    effects = result["training"]["models"]["signal"]["effects"]
    return {item["term"]: float(item["coefficient"]) for item in effects}


def audit_transportability(
    dataset: dict[str, Any],
    effect_tolerance: float = 1e-6,
    prediction_rmse_tolerance: float = 1e-6,
) -> dict[str, Any]:
    """Measure source-block effect heterogeneity and target-block effect shift.

    Source-block coefficients are fitted independently. The pooled source model
    is evaluated on the target block without refitting. Target-block coefficients
    are calculated separately for diagnosis only and never fed back into the
    pooled prediction.
    """
    if not isinstance(dataset, dict):
        raise TransportabilityAuditError("dataset must be an object")
    if not isinstance(effect_tolerance, (int, float)) or effect_tolerance < 0:
        raise TransportabilityAuditError("effect_tolerance must be non-negative")
    if not isinstance(prediction_rmse_tolerance, (int, float)) or prediction_rmse_tolerance < 0:
        raise TransportabilityAuditError("prediction_rmse_tolerance must be non-negative")

    protocol = dataset.get("assignment_protocol")
    training = dataset.get("training")
    holdout = dataset.get("holdout")
    if dataset.get("max_interaction_order", 2) != 2:
        raise TransportabilityAuditError("this audit currently requires max_interaction_order=2")
    if not isinstance(training, list) or not isinstance(holdout, list):
        raise TransportabilityAuditError("training and holdout must be lists")
    # Let the base learner validate row schemas and randomized factorial structure first.
    pooled = learn_interventional_grounding(dataset)
    source_blocks = _group_by_block(training)
    target_blocks = _group_by_block(holdout)
    factor_tokens = sorted({token for row in training for token in str(row.get("utterance", "")).split()})
    if len(factor_tokens) != 2:
        raise TransportabilityAuditError("this audit currently supports exactly two token factors")
    if not training or not isinstance(training[0].get("before"), dict) or set(training[0]["before"]) != {"signal"}:
        raise TransportabilityAuditError("this audit currently requires one numeric outcome named 'signal'")
    if len(source_blocks) < 2:
        raise TransportabilityAuditError("at least two source environment blocks are required")
    if len(target_blocks) != 1:
        raise TransportabilityAuditError("exactly one held-out target environment block is required")
    target_name, target_rows = next(iter(target_blocks.items()))
    if target_name in source_blocks:
        raise TransportabilityAuditError("target environment block must be disjoint from source blocks")

    source_names = sorted(source_blocks)
    source_effects = {
        name: _fit_block_effects(source_blocks[name], target_rows, protocol)
        for name in source_names
    }
    target_effects = _fit_block_effects(target_rows, source_blocks[source_names[0]], protocol)

    terms = sorted(set(target_effects) - {"baseline"})
    if not terms:
        raise TransportabilityAuditError("no non-intercept causal effect terms were identified")
    source_mean = {
        term: mean(source_effects[name][term] for name in source_names)
        for term in terms
    }
    source_spread = {
        term: max(source_effects[name][term] for name in source_names)
        - min(source_effects[name][term] for name in source_names)
        for term in terms
    }
    target_shift = {
        term: target_effects[term] - source_mean[term]
        for term in terms
    }
    max_source_spread = max(source_spread.values(), default=0.0)
    max_target_shift = max((abs(v) for v in target_shift.values()), default=0.0)
    source_status = (
        "source_effects_heterogeneous"
        if max_source_spread > effect_tolerance
        else "source_effects_stable_within_tolerance"
    )
    if max_source_spread > effect_tolerance:
        effect_status = "inconclusive_due_to_source_heterogeneity"
    elif max_target_shift > effect_tolerance:
        effect_status = "target_effect_shift_detected"
    else:
        effect_status = "effects_transportable_within_tolerance"

    outcome_reports = pooled["holdout"]["outcomes"]
    outcome_rmse = {
        name: float(report["rmse"])
        for name, report in outcome_reports.items()
    }
    prediction_status = (
        "outcome_prediction_transferred"
        if all(v <= prediction_rmse_tolerance for v in outcome_rmse.values())
        else "outcome_prediction_transfer_failed"
    )
    source_baselines = [source_effects[name].get("baseline", 0.0) for name in source_names]
    target_baseline = target_effects.get("baseline", 0.0)

    return {
        "status": "transportability_audit_complete",
        "method": "independent blockwise factorial contrasts plus pooled-source held-out prediction",
        "source_environment_blocks": source_names,
        "target_environment_block": target_name,
        "effect_terms": terms,
        "source_effects_by_block": source_effects,
        "target_effects_diagnostic_only": target_effects,
        "source_mean_effects": source_mean,
        "source_effect_spread": source_spread,
        "target_effect_shift_from_source_mean": target_shift,
        "max_source_effect_spread": max_source_spread,
        "max_target_effect_shift": max_target_shift,
        "source_stability_status": source_status,
        "effect_transportability_status": effect_status,
        "source_baseline_mean": mean(source_baselines),
        "target_baseline": target_baseline,
        "baseline_shift": target_baseline - mean(source_baselines),
        "pooled_source_prediction_rmse": outcome_rmse,
        "prediction_transfer_status": prediction_status,
        "thresholds": {
            "effect_tolerance": float(effect_tolerance),
            "prediction_rmse_tolerance": float(prediction_rmse_tolerance),
        },
        "interpretation": (
            "Effect transportability and outcome-prediction transfer are distinct. "
            "A baseline shift can break raw outcome prediction while preserving "
            "non-intercept causal effects. Target-block diagnostic coefficients "
            "are reported separately and are never used to fit the pooled model."
        ),
        "causal_boundary": (
            "All estimates remain conditional on the input's declared randomized "
            "factorial protocol and the causal assumptions reported by the base learner; "
            "this audit does not independently verify randomization."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset")
    parser.add_argument("--output", default="artifacts/causal_transportability_audit.json")
    parser.add_argument("--effect-tolerance", type=float, default=1e-6)
    parser.add_argument("--prediction-rmse-tolerance", type=float, default=1e-6)
    args = parser.parse_args()
    dataset = json.loads(Path(args.dataset).read_text(encoding="utf-8"))
    report = audit_transportability(dataset, args.effect_tolerance, args.prediction_rmse_tolerance)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "effect_transportability_status": report["effect_transportability_status"],
        "prediction_transfer_status": report["prediction_transfer_status"],
        "output": str(output),
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
