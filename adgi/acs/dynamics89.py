"""Conservative transition diagnosis from frozen, verified interventional predictions.

This is a deliberately narrow benchmark baseline, not a general causal learner. It compares
three already-fitted predictors on the same held-out intervention episodes:
(1) the old mechanism, (2) the same mechanism family with updated parameters, and
(3) a competing mechanism. Invalid/unverified executions are excluded before scoring.
"""
from __future__ import annotations

import math
import random
from typing import Sequence


MECHANISM_SWITCH_SUPPORTED = "MECHANISM_SWITCH_SUPPORTED"
PARAMETER_DRIFT_SUPPORTED = "PARAMETER_DRIFT_SUPPORTED"
MECHANISM_STABLE_SUPPORTED = "MECHANISM_STABLE_SUPPORTED"
UNDERDETERMINED = "UNDERDETERMINED"
INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"


def _validate_scores(values: Sequence[float], label: str) -> None:
    if not values:
        raise ValueError(f"{label} must not be empty")
    for value in values:
        if not isinstance(value, (int, float)) or not math.isfinite(float(value)):
            raise ValueError(f"{label} must contain only finite numeric log scores")


def _paired_bootstrap_interval(
    left: Sequence[float],
    right: Sequence[float],
    *,
    rounds: int,
    seed: int,
) -> tuple[float, float, float]:
    """95% percentile interval for mean(left - right), resampling paired episodes."""
    n = len(left)
    differences = [float(a) - float(b) for a, b in zip(left, right)]
    estimate = sum(differences) / n
    rng = random.Random(seed)
    samples = []
    for _ in range(rounds):
        samples.append(sum(differences[rng.randrange(n)] for _ in range(n)) / n)
    samples.sort()
    lo = samples[int(0.025 * (rounds - 1))]
    hi = samples[int(0.975 * (rounds - 1))]
    return estimate, lo, hi


def diagnose_transition(
    old_mechanism_log_scores: Sequence[float],
    same_family_refit_log_scores: Sequence[float],
    competing_mechanism_log_scores: Sequence[float],
    execution_verified: Sequence[bool],
    *,
    min_valid_episodes: int = 30,
    margin_nats: float = 0.05,
    bootstrap_rounds: int = 2000,
    seed: int = 0,
) -> dict:
    """Classify only what paired, verified held-out interventions support.

    Higher log score is better. All three score arrays must refer to the exact same
    intervention episodes and outcomes. The boolean execution ledger is independent evidence;
    a requested intervention is not treated as applied unless its receipt verifies it.
    """
    arrays = (
        old_mechanism_log_scores,
        same_family_refit_log_scores,
        competing_mechanism_log_scores,
        execution_verified,
    )
    lengths = {len(x) for x in arrays}
    if len(lengths) != 1:
        raise ValueError("all score arrays and execution_verified must have equal length")
    if min_valid_episodes < 2 or bootstrap_rounds < 100 or margin_nats < 0:
        raise ValueError("invalid inference configuration")
    _validate_scores(old_mechanism_log_scores, "old_mechanism_log_scores")
    _validate_scores(same_family_refit_log_scores, "same_family_refit_log_scores")
    _validate_scores(competing_mechanism_log_scores, "competing_mechanism_log_scores")
    if any(type(flag) is not bool for flag in execution_verified):
        raise ValueError("execution_verified must contain booleans")

    valid = [i for i, flag in enumerate(execution_verified) if flag]
    if len(valid) < min_valid_episodes:
        return {
            "state": INSUFFICIENT_EVIDENCE,
            "valid_episode_count": len(valid),
            "excluded_unverified_count": len(execution_verified) - len(valid),
            "reason": "too_few_verified_intervention_episodes",
        }

    old = [float(old_mechanism_log_scores[i]) for i in valid]
    refit = [float(same_family_refit_log_scores[i]) for i in valid]
    switched = [float(competing_mechanism_log_scores[i]) for i in valid]

    switch_vs_refit = _paired_bootstrap_interval(
        switched, refit, rounds=bootstrap_rounds, seed=seed + 101
    )
    refit_vs_old = _paired_bootstrap_interval(
        refit, old, rounds=bootstrap_rounds, seed=seed + 211
    )

    switch_gain, switch_lo, switch_hi = switch_vs_refit
    refit_gain, refit_lo, refit_hi = refit_vs_old

    if switch_lo > margin_nats:
        state = MECHANISM_SWITCH_SUPPORTED
        reason = "competing_mechanism_beats_same_family_refit_on_verified_holdout"
    elif refit_lo > margin_nats and switch_hi < -margin_nats:
        state = PARAMETER_DRIFT_SUPPORTED
        reason = "same_mechanism_refit_improves_and_competing_mechanism_is_materially_worse"
    elif refit_hi <= margin_nats and switch_hi <= margin_nats:
        state = MECHANISM_STABLE_SUPPORTED
        reason = "neither_parameter_refit_nor_competing_mechanism_improves_materially"
    else:
        state = UNDERDETERMINED
        reason = "paired_intervention_score_intervals_do_not_separate_the_candidates"

    return {
        "state": state,
        "reason": reason,
        "valid_episode_count": len(valid),
        "excluded_unverified_count": len(execution_verified) - len(valid),
        "margin_nats": margin_nats,
        "competing_minus_refit": {
            "mean_nats": round(switch_gain, 8),
            "ci95": [round(switch_lo, 8), round(switch_hi, 8)],
        },
        "refit_minus_old": {
            "mean_nats": round(refit_gain, 8),
            "ci95": [round(refit_lo, 8), round(refit_hi, 8)],
        },
        "claim_boundary": (
            "This result compares frozen predictors on verified held-out interventions. "
            "It does not identify state-distribution or observation-map shifts, and it does "
            "not establish a mechanism switch when intervention support is non-discriminating."
        ),
    }
