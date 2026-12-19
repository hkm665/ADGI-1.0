"""Sweep action reliability, dynamics validity, and fault/action coupling."""
import json
from pcse_action_model_uncertainty import (
    compare_uncertain_action_constraints, enumerate_binary_observations,
)


def main():
    observations = list(enumerate_binary_observations(2, 4))
    actions = ("passive", "passive", "reset_zero", "passive")
    rows = []
    for p_exec in (0.0, .25, .5, .75, 1.0):
        for p_valid in (0.0, .5, 1.0):
            for p_fault_reset in (0.0, .5, 1.0):
                gaps = []
                equivalent = 0
                for obs in observations:
                    result = compare_uncertain_action_constraints(
                        obs, actions, sensor_count=2, hazard=.2, noise=.05,
                        p_execution_success=p_exec,
                        p_dynamics_validity=p_valid,
                        p_common_mode_fault_reset=p_fault_reset)
                    gaps.append(result["absolute_likelihood_gap"])
                    equivalent += result["observationally_equivalent"]
                rows.append({
                    "p_execution_success": p_exec,
                    "p_dynamics_validity": p_valid,
                    "p_common_mode_fault_reset": p_fault_reset,
                    "effective_environment_reset_probability": p_exec * p_valid,
                    "equivalent_trajectory_fraction": equivalent / len(observations),
                    "mean_absolute_likelihood_gap": sum(gaps) / len(gaps),
                    "max_absolute_likelihood_gap": max(gaps),
                })
    result = {
        "benchmark": "pcse_action_model_uncertainty_v1",
        "synthetic_only": True,
        "trajectory_count_per_condition": len(observations),
        "condition_count": len(rows),
        "results": rows,
        "interpretation": (
            "Action-based separation weakens as execution/dynamics validity falls. "
            "Untrusted evidence is quarantined. If common-mode fault response to "
            "the action matches the environment reset probability, the symmetry "
            "returns. This is a finite model-based identifiability sweep."
        ),
    }
    with open("pcse_action_model_uncertainty_benchmark.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, sort_keys=True)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
