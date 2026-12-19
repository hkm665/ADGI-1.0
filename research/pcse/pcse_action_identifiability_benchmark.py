"""Exhaustive paired action/no-action identifiability benchmark."""
import json
from pcse_action_identifiability import (
    compare_action_conditioned_hypotheses, enumerate_binary_observations,
)


def main():
    rows = []
    total = 0
    for sensors in (1, 2, 3):
        for steps in (2, 3, 4):
            trajectories = list(enumerate_binary_observations(sensors, steps))
            # Compare a passive sequence with a sequence containing a confirmed
            # reset at the midpoint. The same observations are scored by both.
            passive = ("passive",) * steps
            reset = list(passive)
            reset[steps // 2] = "confirmed_reset_zero"
            action_arms = (
                (passive, "passive", True),
                (tuple(reset), "confirmed_reset", True),
                (tuple(reset), "unconfirmed_reset", False),
            )
            for actions, label, execution_confirmed in action_arms:
                gaps = []
                for obs in trajectories:
                    result = compare_action_conditioned_hypotheses(
                        obs, actions, sensor_count=sensors,
                        hazard=.2, noise=.05,
                        execution_confirmed=execution_confirmed)
                    gaps.append(result["absolute_likelihood_gap"])
                rows.append({
                    "sensor_count": sensors, "steps": steps, "action_condition": label,
                    "trajectories": len(trajectories),
                    "equivalent_fraction": sum(g <= 1e-15 for g in gaps) / len(gaps),
                    "mean_absolute_likelihood_gap": sum(gaps) / len(gaps),
                    "max_absolute_likelihood_gap": max(gaps),
                })
                total += len(trajectories)
    result = {
        "benchmark": "pcse_action_conditioned_identifiability_v1",
        "synthetic_only": True,
        "scored_trajectory_action_pairs": total,
        "results": rows,
        "interpretation": (
            "Passive observation-only sequences preserve the constructed symmetry. "
            "A confirmed, independently validated reset action can make the two "
            "models' likelihoods differ, but finite traces may still be ambiguous. "
            "Unconfirmed actions must not be treated as interventions."
        ),
    }
    with open("pcse_action_identifiability_benchmark.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, sort_keys=True)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
