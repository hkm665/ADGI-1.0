"""Synthetic test of joint reliability uncertainty propagation into PCSE likelihoods."""
import json
from pcse_joint_action_reliability import JointActionReliabilityCalibrator
from pcse_joint_action_likelihood import compare_with_joint_action_posterior
from pcse_action_model_uncertainty import _likelihood


def make_posterior(success_pairs=90, failure_pairs=10, min_pairs=20):
    model = JointActionReliabilityCalibrator(
        trusted_execution_sources={"actuator_audit"},
        trusted_dynamics_sources={"dynamics_lab"}, min_pairs=min_pairs)
    idx = 0
    for _ in range(success_pairs):
        model.add_pair(
            pair_id=f"good-{idx}", event_time=idx,
            execution_success=1, dynamics_valid=1,
            execution_source="actuator_audit", dynamics_source="dynamics_lab",
            execution_evidence_domain="actuator_store",
            dynamics_evidence_domain="dynamics_lab_store",
            diagnosed_execution_failure_domain="plant_controller",
            diagnosed_dynamics_failure_domain="physics_model",
            execution_independently_verified=True,
            dynamics_independently_verified=True, partition="calibration",
            regime_id="default", leakage_group="train")
        idx += 1
    for _ in range(failure_pairs):
        model.add_pair(
            pair_id=f"bad-{idx}", event_time=idx,
            execution_success=0, dynamics_valid=0,
            execution_source="actuator_audit", dynamics_source="dynamics_lab",
            execution_evidence_domain="actuator_store",
            dynamics_evidence_domain="dynamics_lab_store",
            diagnosed_execution_failure_domain="plant_controller",
            diagnosed_dynamics_failure_domain="physics_model",
            execution_independently_verified=True,
            dynamics_independently_verified=True, partition="calibration",
            regime_id="default", leakage_group="train")
        idx += 1
    return model.posterior()


def main():
    posterior = make_posterior()
    observations = ((0, 0), (0, 0), (1, 1), (0, 0))
    actions = ("reset_zero", "passive", "reset_zero", "reset_zero")
    integrated = compare_with_joint_action_posterior(
        observations, actions, sensor_count=2, hazard=.15, noise=.05,
        joint_reliability_posterior=posterior,
        p_common_mode_fault_reset=.1)
    plug_in = _likelihood(
        observations, actions, sensor_count=2, hazard=.15, noise=.05,
        reset_probability=posterior["joint_success_probability"],
        hypothesis="environment")
    insufficient = compare_with_joint_action_posterior(
        observations, actions, sensor_count=2, hazard=.15, noise=.05,
        joint_reliability_posterior=make_posterior(2, 1, min_pairs=20),
        p_common_mode_fault_reset=.1)
    result = {
        "benchmark": "pcse_joint_action_likelihood_v1",
        "synthetic_only": True,
        "paired_posterior": posterior,
        "integrated_likelihood": integrated,
        "posterior_mean_plugin_likelihood": plug_in,
        "integration_vs_plugin_absolute_delta": abs(
            integrated["environment_posterior_predictive_likelihood"] - plug_in),
        "insufficient_evidence_control": insufficient,
    }
    assert integrated["action_constraint_used"]
    assert abs(integrated["posterior_predictive_weight_sum"] - 1.0) < 1e-10
    assert integrated["posterior_predictive_action_patterns"] == 8
    assert integrated["environment_likelihood_parameter_variance"] >= 0
    assert not insufficient["action_constraint_used"]
    assert insufficient["absolute_likelihood_gap"] == 0
    with open("pcse_joint_action_likelihood_benchmark.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, sort_keys=True)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
