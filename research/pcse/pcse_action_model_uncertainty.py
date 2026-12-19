"""Uncertainty-aware action constraints for unanchored PCSE diagnosis.

The reset constraint is probabilistic: effective intervention strength is
P(execution succeeds) * P(the independently validated dynamics model applies).
Untrusted execution or model-validity evidence disables the intervention
constraint. A common-mode sensor fault may itself be action-coupled; when its
reset probability matches the environment reset probability, the symmetry
returns. This module exposes that ambiguity rather than hiding it.
"""
from itertools import product


def _validate(observations, actions, sensor_count, hazard, noise,
              p_execution, p_dynamics_valid, p_fault_reset):
    if sensor_count < 1 or not observations or len(actions) != len(observations):
        raise ValueError("positive sensor_count and equal non-empty actions/observations required")
    if not 0 <= hazard <= 1 or not 0 <= noise <= 0.5:
        raise ValueError("hazard must be in [0,1] and noise in [0,0.5]")
    for name, value in (("p_execution", p_execution),
                        ("p_dynamics_valid", p_dynamics_valid),
                        ("p_fault_reset", p_fault_reset)):
        if not 0 <= value <= 1:
            raise ValueError(f"{name} must be in [0,1]")
    if any(len(row) != sensor_count for row in observations):
        raise ValueError("each observation row must match sensor_count")
    if any(v not in (0, 1) for row in observations for v in row):
        raise ValueError("observations must be binary")
    if any(a not in ("passive", "reset_zero") for a in actions):
        raise ValueError("actions must be passive or reset_zero")


def _advance(prior, hazard):
    return [
        prior[0] * (1.0 - hazard) + prior[1] * hazard,
        prior[1] * (1.0 - hazard) + prior[0] * hazard,
    ]


def _apply_reset(prior, probability):
    return [
        probability + (1.0 - probability) * prior[0],
        (1.0 - probability) * prior[1],
    ]


def _likelihood(observations, actions, *, sensor_count, hazard, noise,
                reset_probability, hypothesis):
    prior = [1.0, 0.0]
    for row, action in zip(observations, actions):
        prior = _advance(prior, hazard)
        if action == "reset_zero":
            prior = _apply_reset(prior, reset_probability)
        emission = []
        for hidden in (0, 1):
            likelihood = 1.0
            for value in row:
                likelihood *= (1.0 - noise) if value == hidden else noise
            emission.append(likelihood)
        prior = [prior[i] * emission[i] for i in (0, 1)]
    return sum(prior)


def compare_uncertain_action_constraints(
    observations, actions, *, sensor_count, hazard, noise,
    p_execution_success, p_dynamics_validity,
    p_common_mode_fault_reset=0.0,
    execution_evidence_trusted=True,
    dynamics_evidence_trusted=True,
):
    _validate(observations, actions, sensor_count, hazard, noise,
              p_execution_success, p_dynamics_validity,
              p_common_mode_fault_reset)
    # A model confidence score or telemetry from an untrusted source is not
    # allowed to create an intervention. Keep the action observational only.
    p_exec = p_execution_success if execution_evidence_trusted else 0.0
    p_valid = p_dynamics_validity if dynamics_evidence_trusted else 0.0
    p_environment_reset = p_exec * p_valid
    p_fault_reset = (
        p_common_mode_fault_reset
        if execution_evidence_trusted else 0.0
    )
    p_environment = _likelihood(
        observations, actions, sensor_count=sensor_count, hazard=hazard,
        noise=noise, reset_probability=p_environment_reset,
        hypothesis="environment")
    p_fault = _likelihood(
        observations, actions, sensor_count=sensor_count, hazard=hazard,
        noise=noise, reset_probability=p_fault_reset,
        hypothesis="common_mode_fault")
    gap = abs(p_environment - p_fault)
    equivalent = gap <= 1e-15
    return {
        "environment_likelihood": p_environment,
        "common_mode_fault_likelihood": p_fault,
        "absolute_likelihood_gap": gap,
        "observationally_equivalent": equivalent,
        "effective_environment_reset_probability": p_environment_reset,
        "effective_fault_reset_probability": p_fault_reset,
        "execution_evidence_trusted": bool(execution_evidence_trusted),
        "dynamics_evidence_trusted": bool(dynamics_evidence_trusted),
        "decision": "retain_ambiguous_hypotheses" if equivalent else "compare_weighted_hypotheses",
        "warning": (
            "Likelihood separation is conditional on independently calibrated "
            "execution and dynamics validity probabilities and the specified "
            "common-mode fault coupling. It is not a causal guarantee."
        ),
    }


def enumerate_binary_observations(sensor_count, steps):
    for bits in product((0, 1), repeat=sensor_count * steps):
        yield tuple(tuple(bits[t * sensor_count:(t + 1) * sensor_count])
                    for t in range(steps))
