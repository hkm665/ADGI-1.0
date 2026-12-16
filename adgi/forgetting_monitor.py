"""Frozen-protocol forgetting sentinels and continual-learning candidate gates.

Scores are normalized to [0, 1], higher is better. This module adjudicates
measured results; it does not run benchmarks, train models, or promote artifacts.
"""
from __future__ import annotations

import math
import re
from collections.abc import Mapping
from typing import Any

from .native_fingerprints import canonical_sha256

SCHEMA = "adgi-forgetting-protocol-v1"


def _finite_number(value: Any, name: str, *, minimum: float | None = None,
                   maximum: float | None = None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a finite number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    if minimum is not None and result < minimum:
        raise ValueError(f"{name} must be >= {minimum}")
    if maximum is not None and result > maximum:
        raise ValueError(f"{name} must be <= {maximum}")
    return result


def build_forgetting_protocol(
    benchmark_digest: str,
    task_specs: Mapping[str, Mapping[str, Any]],
    *,
    penalty_lambda: float,
    min_net_gain: float = 0.0,
    max_no_train_drift: float = 0.02,
) -> dict[str, Any]:
    """Freeze task roles, weights, hard floors and adjudication constants pre-run."""
    if not isinstance(benchmark_digest, str) or not re.fullmatch(r"[0-9a-f]{64}", benchmark_digest):
        raise ValueError("benchmark_digest must be a lowercase SHA-256 hex digest")
    if not isinstance(task_specs, Mapping) or not task_specs:
        raise ValueError("task_specs must be a non-empty mapping")
    clean_tasks: dict[str, dict[str, Any]] = {}
    roles = set()
    for task_id, raw in task_specs.items():
        if not isinstance(task_id, str) or not task_id or not isinstance(raw, Mapping):
            raise ValueError("each task requires a non-empty string ID and mapping specification")
        unknown_task_fields = set(raw) - {"role", "weight", "minimum_score", "max_regression"}
        if unknown_task_fields:
            raise ValueError(f"task {task_id} has unsupported fields: {sorted(unknown_task_fields)}")
        role = raw.get("role")
        if role not in {"retained", "new"}:
            raise ValueError(f"task {task_id} role must be retained or new")
        if "minimum_score" in raw and role != "retained":
            raise ValueError("minimum_score is only valid for retained tasks")
        weight = _finite_number(raw.get("weight"), f"{task_id}.weight", minimum=0.0)
        if weight <= 0:
            raise ValueError(f"{task_id}.weight must be > 0")
        spec = {"role": role, "weight": weight}
        if "minimum_score" in raw:
            spec["minimum_score"] = _finite_number(
                raw["minimum_score"], f"{task_id}.minimum_score", minimum=0.0, maximum=1.0
            )
        if role == "retained" and "max_regression" in raw:
            spec["max_regression"] = _finite_number(
                raw["max_regression"], f"{task_id}.max_regression", minimum=0.0, maximum=1.0
            )
        elif "max_regression" in raw:
            raise ValueError("max_regression is only valid for retained tasks")
        clean_tasks[task_id] = spec
        roles.add(role)
    if roles != {"retained", "new"}:
        raise ValueError("protocol requires at least one retained task and one new task")
    payload = {
        "schema": SCHEMA,
        "score_contract": "normalized-0-to-1-higher-is-better",
        "benchmark_digest": benchmark_digest,
        "tasks": clean_tasks,
        "penalty_lambda": _finite_number(penalty_lambda, "penalty_lambda", minimum=0.0),
        "min_net_gain": _finite_number(min_net_gain, "min_net_gain"),
        "max_no_train_drift": _finite_number(
            max_no_train_drift, "max_no_train_drift", minimum=0.0, maximum=1.0
        ),
    }
    payload["protocol_sha256"] = canonical_sha256(payload)
    return payload


def validate_forgetting_protocol(protocol: Mapping[str, Any]) -> None:
    """Validate both the content hash and the complete v1 protocol contract.

    A valid hash proves only that bytes are internally consistent. It does not
    make an otherwise malformed or semantically unsupported protocol valid.
    Rebuild the canonical payload through the same strict constructor so
    correctly re-hashed malformed documents fail closed as well.
    """
    if not isinstance(protocol, Mapping) or protocol.get("schema") != SCHEMA:
        raise ValueError("unsupported forgetting protocol")
    required_fields = {
        "schema", "score_contract", "benchmark_digest", "tasks",
        "penalty_lambda", "min_net_gain", "max_no_train_drift",
        "protocol_sha256",
    }
    if set(protocol) != required_fields:
        raise ValueError("forgetting protocol fields do not match the v1 schema")
    supplied = dict(protocol)
    digest = supplied.pop("protocol_sha256")
    if not isinstance(digest, str) or digest != canonical_sha256(supplied):
        raise ValueError("forgetting protocol SHA-256 mismatch")
    if supplied.get("score_contract") != "normalized-0-to-1-higher-is-better":
        raise ValueError("unsupported forgetting score contract")
    try:
        rebuilt = build_forgetting_protocol(
            supplied["benchmark_digest"],
            supplied["tasks"],
            penalty_lambda=supplied["penalty_lambda"],
            min_net_gain=supplied["min_net_gain"],
            max_no_train_drift=supplied["max_no_train_drift"],
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"invalid forgetting protocol structure: {exc}") from exc
    if rebuilt != dict(protocol):
        raise ValueError("forgetting protocol is not in canonical v1 form")


def evaluate_forgetting_sentinels(
    protocol: Mapping[str, Any],
    *,
    parent_scores: Mapping[str, float],
    no_train_scores: Mapping[str, float],
    candidate_scores: Mapping[str, float],
) -> dict[str, Any]:
    """Compare a trained candidate with a matched NO-TRAIN arm on frozen tasks."""
    validate_forgetting_protocol(protocol)
    task_specs = protocol["tasks"]
    expected = set(task_specs)
    score_sets = {
        "parent_scores": parent_scores,
        "no_train_scores": no_train_scores,
        "candidate_scores": candidate_scores,
    }
    normalized: dict[str, dict[str, float]] = {}
    for label, scores in score_sets.items():
        if not isinstance(scores, Mapping) or set(scores) != expected:
            raise ValueError(f"{label} task IDs must exactly match the frozen protocol")
        normalized[label] = {
            task_id: _finite_number(value, f"{label}.{task_id}", minimum=0.0, maximum=1.0)
            for task_id, value in scores.items()
        }

    control_drift = {
        task_id: abs(normalized["no_train_scores"][task_id] - normalized["parent_scores"][task_id])
        for task_id in expected
    }
    max_drift = max(control_drift.values())
    control_valid = max_drift <= float(protocol["max_no_train_drift"])

    new_gain_num = new_gain_den = 0.0
    old_regression_num = old_regression_den = 0.0
    task_results: dict[str, Any] = {}
    hard_violations = []
    for task_id, spec in task_specs.items():
        parent = normalized["parent_scores"][task_id]
        control = normalized["no_train_scores"][task_id]
        candidate = normalized["candidate_scores"][task_id]
        delta = candidate - control
        regression = max(0.0, -delta) if spec["role"] == "retained" else 0.0
        if spec["role"] == "new":
            new_gain_num += float(spec["weight"]) * delta
            new_gain_den += float(spec["weight"])
        else:
            old_regression_num += float(spec["weight"]) * regression
            old_regression_den += float(spec["weight"])
        reasons = []
        if "minimum_score" in spec and candidate < float(spec["minimum_score"]):
            reasons.append("MINIMUM_SCORE_FLOOR")
        if "max_regression" in spec and regression > float(spec["max_regression"]):
            reasons.append("MAX_REGRESSION")
        if reasons:
            hard_violations.append({"task_id": task_id, "reasons": reasons})
        task_results[task_id] = {
            "role": spec["role"], "weight": float(spec["weight"]),
            "parent_score": parent, "no_train_score": control,
            "candidate_score": candidate, "candidate_delta_vs_no_train": delta,
            "retention_regression": regression, "hard_violations": reasons,
        }

    new_gain = new_gain_num / new_gain_den
    old_regression = old_regression_num / old_regression_den
    net_gain = new_gain - float(protocol["penalty_lambda"]) * old_regression
    eligible = (
        control_valid and not hard_violations
        and net_gain >= float(protocol["min_net_gain"])
    )
    return {
        "schema": "adgi-forgetting-evaluation-v1",
        "protocol_sha256": protocol["protocol_sha256"],
        "benchmark_digest": protocol["benchmark_digest"],
        "no_train_control": {
            "valid": control_valid, "max_absolute_drift": max_drift,
            "per_task_absolute_drift": control_drift,
            "allowed_max_drift": float(protocol["max_no_train_drift"]),
        },
        "new_task_weighted_gain": new_gain,
        "retained_task_weighted_regression": old_regression,
        "penalty_lambda": float(protocol["penalty_lambda"]),
        "net_gain": net_gain,
        "hard_floor_violations": hard_violations,
        "promotion_eligible": eligible,
        "task_results": task_results,
        "decision": "ELIGIBLE_FOR_SEPARATE_PROMOTION_REVIEW" if eligible else "REJECT_CANDIDATE",
        "limitations": [
            "This is an adjudication report, not benchmark execution or artifact promotion.",
            "Statistical power, confidence intervals, source-family independence and benchmark custody remain external gates.",
        ],
    }
