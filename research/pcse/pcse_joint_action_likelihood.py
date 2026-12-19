"""Propagate joint action-reliability posterior uncertainty into PCSE likelihoods.

The environment-action likelihood is integrated over the Beta marginal of the
paired joint-success probability. The same unknown reliability parameter is
shared across all reset actions in a trajectory, so exact beta-binomial weight
is assigned to each latent success/failure pattern.
"""
import math
from pcse_action_model_uncertainty import _likelihood, _validate


def _beta_pattern_probability(alpha, beta, successes, failures):
    # B(alpha+s, beta+f) / B(alpha, beta), for one ordered pattern.
    log_weight = (
        math.lgamma(alpha + successes)
        + math.lgamma(beta + failures)
        - math.lgamma(alpha + beta + successes + failures)
        - math.lgamma(alpha)
        - math.lgamma(beta)
        + math.lgamma(alpha + beta)
    )
    return math.exp(log_weight)


def compare_with_joint_action_posterior(
    observations, actions, *, sensor_count, hazard, noise,
    joint_reliability_posterior,
    p_common_mode_fault_reset=0.0,
):
    """Compare world-change vs common-mode-fault hypotheses.

    joint_reliability_posterior is the output of
    JointActionReliabilityCalibrator.posterior(). If its paired evidence gate
    is closed, reset actions are treated as passive under both hypotheses.
    The common-mode fault coupling remains an explicit external assumption.
    """
    _validate(observations, actions, sensor_count, hazard, noise,
              0.0, 0.0, p_common_mode_fault_reset)
    if not isinstance(joint_reliability_posterior, dict):
        raise ValueError("joint_reliability_posterior must be a posterior mapping")

    reset_positions = [i for i, action in enumerate(actions) if action == "reset_zero"]
    eligible = bool(joint_reliability_posterior.get("decision_eligible"))
    if not eligible:
        passive = ["passive" for _ in actions]
        likelihood = _likelihood(
            observations, passive, sensor_count=sensor_count, hazard=hazard,
            noise=noise, reset_probability=0.0, hypothesis="environment")
        return {
            "decision_eligible": False,
            "action_constraint_used": False,
            "environment_posterior_predictive_likelihood": likelihood,
            "common_mode_fault_likelihood": likelihood,
            "absolute_likelihood_gap": 0.0,
            "observationally_equivalent": True,
            "posterior_predictive_action_patterns": 0,
            "decision": "retain_ambiguous_hypotheses",
            "reason": "insufficient_independently_verified_paired_evidence",
        }

    alpha = float(joint_reliability_posterior["joint_beta_alpha"])
    beta = float(joint_reliability_posterior["joint_beta_beta"])
    if alpha <= 0 or beta <= 0:
        raise ValueError("joint Beta parameters must be positive")

    # Marginalize over one shared unknown joint-reliability parameter p.
    # Enumerating 2^k patterns gives exact beta-binomial predictive weights.
    k = len(reset_positions)
    if k > 16:
        raise ValueError("at most 16 reset actions per trajectory are supported")
    weighted_likelihoods = []
    total_weight = 0.0
    for mask in range(1 << k):
        successes = mask.bit_count()
        failures = k - successes
        weight = _beta_pattern_probability(alpha, beta, successes, failures)
        realized = list(actions)
        for bit_index, action_index in enumerate(reset_positions):
            if not (mask & (1 << bit_index)):
                realized[action_index] = "passive"
        likelihood = _likelihood(
            observations, realized, sensor_count=sensor_count, hazard=hazard,
            noise=noise, reset_probability=1.0, hypothesis="environment")
        weighted_likelihoods.append((weight, likelihood))
        total_weight += weight

    if total_weight <= 0:
        raise ArithmeticError("posterior predictive pattern weights underflowed")
    expected = sum(w * value for w, value in weighted_likelihoods) / total_weight
    variance = sum(w * (value - expected)**2 for w, value in weighted_likelihoods) / total_weight

    # Alternative hypothesis assumes the stated fault/action coupling.
    fault_likelihood = _likelihood(
        observations, actions, sensor_count=sensor_count, hazard=hazard,
        noise=noise, reset_probability=p_common_mode_fault_reset,
        hypothesis="common_mode_fault")
    gap = abs(expected - fault_likelihood)
    return {
        "decision_eligible": True,
        "action_constraint_used": True,
        "joint_success_posterior_mean": alpha / (alpha + beta),
        "joint_success_beta_parameters": [alpha, beta],
        "environment_posterior_predictive_likelihood": expected,
        "environment_likelihood_parameter_variance": variance,
        "common_mode_fault_likelihood": fault_likelihood,
        "absolute_likelihood_gap": gap,
        "observationally_equivalent": gap <= 1e-15,
        "posterior_predictive_action_patterns": 1 << k,
        "posterior_predictive_weight_sum": total_weight,
        "common_mode_fault_reset_assumption": p_common_mode_fault_reset,
        "decision": "retain_ambiguous_hypotheses" if gap <= 1e-15 else "compare_weighted_hypotheses",
        "warning": (
            "Environment likelihood integrates the shared Beta posterior over "
            "all reset outcomes. The common-mode fault coupling is still an "
            "explicit assumption, not learned by this adapter."
        ),
    }
