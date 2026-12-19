"""Finite-sample uncertainty audit for causal effect transport across environments.

Each independent environment block contains one complete randomized 2-factor
factorial. Replication occurs across independent blocks, allowing block-level
effect estimates and Welch confidence intervals without changing the base learner.
"""
from __future__ import annotations

from math import floor, sqrt
from statistics import mean
from typing import Any

from adgi.causal_grounding import learn_interventional_grounding


class TransportabilityUncertaintyError(ValueError):
    pass


_T975 = (
    0.0, 12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306,
    2.262, 2.228, 2.201, 2.179, 2.160, 2.145, 2.131, 2.120,
    2.110, 2.101, 2.093, 2.086, 2.080, 2.074, 2.069, 2.064,
    2.060, 2.056, 2.052, 2.048, 2.045, 2.042,
)


def _t975_conservative(df: float) -> float:
    """Return a conservative two-sided 95% t critical value."""
    if df < 1:
        raise TransportabilityUncertaintyError("Welch degrees of freedom must be at least one")
    index = min(30, max(1, floor(df)))
    return _T975[index] if df <= 30 else 1.96


def _group(rows: list[dict[str, Any]], label: str) -> dict[str, list[dict[str, Any]]]:
    groups: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        groups.setdefault(str(row.get("block", "")), []).append(row)
    if "" in groups:
        raise TransportabilityUncertaintyError(f"{label} rows require non-empty block identifiers")
    return groups


def _fit_effects(
    rows: list[dict[str, Any]],
    validation_rows: list[dict[str, Any]],
    protocol: str,
) -> dict[str, float]:
    result = learn_interventional_grounding({
        "assignment_protocol": protocol,
        "training": rows,
        "holdout": validation_rows,
        "max_interaction_order": 2,
    })
    effects = result["training"]["models"]["signal"]["effects"]
    return {item["term"]: float(item["coefficient"]) for item in effects}


def _sample_variance(values: list[float]) -> float:
    if len(values) < 2:
        raise TransportabilityUncertaintyError("at least two independent blocks are required")
    center = mean(values)
    return sum((value - center) ** 2 for value in values) / (len(values) - 1)


def _welch_interval(source: list[float], target: list[float]) -> dict[str, float]:
    """95% Welch interval for target-minus-source block-level mean effects."""
    if len(source) < 3 or len(target) < 3:
        raise TransportabilityUncertaintyError("at least three independent blocks per environment are required")
    source_mean, target_mean = mean(source), mean(target)
    source_component = _sample_variance(source) / len(source)
    target_component = _sample_variance(target) / len(target)
    variance = source_component + target_component
    if variance <= 0:
        df = float(len(source) + len(target) - 2)
        standard_error = 0.0
    else:
        denominator = (
            source_component ** 2 / (len(source) - 1)
            + target_component ** 2 / (len(target) - 1)
        )
        df = variance ** 2 / denominator if denominator > 0 else float(len(source) + len(target) - 2)
        standard_error = sqrt(variance)
    critical = _t975_conservative(df)
    shift = target_mean - source_mean
    half_width = critical * standard_error
    return {
        "source_mean": source_mean,
        "target_mean": target_mean,
        "target_minus_source": shift,
        "standard_error": standard_error,
        "welch_degrees_of_freedom": df,
        "confidence_level": 0.95,
        "ci_low": shift - half_width,
        "ci_high": shift + half_width,
    }


def audit_replicated_transportability(
    dataset: dict[str, Any],
    equivalence_margin: float = 0.2,
) -> dict[str, Any]:
    """Estimate block-level effect shifts with uncertainty-aware equivalence checks.

    Source and target estimates are fitted separately for diagnosis. The pooled
    source model is independently evaluated on all target blocks without refitting.
    The target estimates are never fed back into that pooled prediction.
    """
    if not isinstance(dataset, dict):
        raise TransportabilityUncertaintyError("dataset must be an object")
    if isinstance(equivalence_margin, bool) or not isinstance(equivalence_margin, (int, float)) or equivalence_margin <= 0:
        raise TransportabilityUncertaintyError("equivalence_margin must be a positive number")
    if dataset.get("assignment_protocol") != "declared_randomized_factorial":
        raise TransportabilityUncertaintyError("declared randomized factorial protocol is required")
    if dataset.get("max_interaction_order", 2) != 2:
        raise TransportabilityUncertaintyError("this audit currently requires second-order interactions")
    training, holdout = dataset.get("training"), dataset.get("holdout")
    if not isinstance(training, list) or not isinstance(holdout, list):
        raise TransportabilityUncertaintyError("training and holdout must be lists")

    # The base learner enforces row schemas, complete factorial cells, disjoint
    # source/target block IDs, and consistency of measured outcome variables.
    pooled = learn_interventional_grounding(dataset)
    source_blocks = _group(training, "source")
    target_blocks = _group(holdout, "target")
    if len(source_blocks) < 3 or len(target_blocks) < 3:
        raise TransportabilityUncertaintyError("at least three independent source and target blocks are required")
    if len({token for row in training for token in str(row.get("utterance", "")).split()}) != 2:
        raise TransportabilityUncertaintyError("this audit currently supports exactly two token factors")
    if not training or set(training[0].get("before", {})) != {"signal"}:
        raise TransportabilityUncertaintyError("this audit currently requires one numeric outcome named 'signal'")

    source_names = sorted(source_blocks)
    target_names = sorted(target_blocks)
    validation_source = source_blocks[source_names[0]]
    source_effects = {
        name: _fit_effects(source_blocks[name], target_blocks[target_names[0]], dataset["assignment_protocol"])
        for name in source_names
    }
    target_effects = {
        name: _fit_effects(target_blocks[name], validation_source, dataset["assignment_protocol"])
        for name in target_names
    }
    terms = sorted(set(source_effects[source_names[0]]) - {"baseline"})
    if not terms:
        raise TransportabilityUncertaintyError("no non-intercept effects were identified")

    term_reports: dict[str, Any] = {}
    for term in terms:
        source_values = [source_effects[name][term] for name in source_names]
        target_values = [target_effects[name][term] for name in target_names]
        interval = _welch_interval(source_values, target_values)
        if interval["ci_low"] >= -equivalence_margin and interval["ci_high"] <= equivalence_margin:
            status = "equivalent_within_margin"
        elif interval["ci_low"] > equivalence_margin or interval["ci_high"] < -equivalence_margin:
            status = "effect_shift_detected"
        else:
            status = "inconclusive"
        term_reports[term] = {
            **interval,
            "equivalence_margin": float(equivalence_margin),
            "status": status,
            "source_block_range": max(source_values) - min(source_values),
        }

    statuses = [item["status"] for item in term_reports.values()]
    if "effect_shift_detected" in statuses:
        overall_status = "target_effect_shift_detected"
    elif all(status == "equivalent_within_margin" for status in statuses):
        overall_status = "effects_equivalent_within_margin"
    else:
        overall_status = "inconclusive"

    baseline_interval = _welch_interval(
        [source_effects[name]["baseline"] for name in source_names],
        [target_effects[name]["baseline"] for name in target_names],
    )
    prediction_rmse = {
        name: float(report["rmse"])
        for name, report in pooled["holdout"]["outcomes"].items()
    }
    return {
        "status": "replicated_transportability_uncertainty_audit_complete",
        "method": "independent factorial environment blocks with Welch block-level 95% intervals",
        "source_environment_block_count": len(source_names),
        "target_environment_block_count": len(target_names),
        "source_effects_by_block": source_effects,
        "target_effects_diagnostic_only_by_block": target_effects,
        "effect_terms": term_reports,
        "effect_transportability_status": overall_status,
        "baseline_shift_diagnostic": baseline_interval,
        "pooled_source_prediction_rmse": prediction_rmse,
        "pooled_prediction_uses_target_for_fit": False,
        "thresholds": {
            "equivalence_margin": float(equivalence_margin),
            "confidence_level": 0.95,
        },
        "statistical_assumptions": [
            "Environment blocks are independent sampling units within source and target populations.",
            "Block-level coefficient estimates are sufficiently well behaved for approximate Welch t intervals.",
            "Every block contains one complete factorial observation for each treatment combination.",
            "Randomized assignment is declared by the dataset and is not independently verified.",
            "The intervals quantify between-block uncertainty; they do not recover within-block replication variance.",
        ],
        "causal_boundary": (
            "This is a retrospective, labeled-target audit. Target block coefficients are diagnostic only; "
            "the pooled source model is evaluated on target rows without target refitting. "
            "The result is conditional on declared randomization and the base learner's causal assumptions."
        ),
    }
