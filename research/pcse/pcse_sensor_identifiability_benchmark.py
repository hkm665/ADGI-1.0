"""Exhaustive synthetic proof-check for unanchored observational equivalence."""
import json
from pcse_sensor_identifiability import (
    compare_unanchored_hypotheses, enumerate_trajectories,
)


def main():
    rows = []
    for sensors in (1, 2, 3, 5):
        for steps in (2, 3):
            trajectories = list(enumerate_trajectories(sensors, steps))
            mismatches = 0
            max_abs_gap = 0.0
            for trajectory in trajectories:
                result = compare_unanchored_hypotheses(
                    trajectory, sensor_count=sensors, hazard=.17, noise=.08)
                gap = abs(result["environment_switch_likelihood"]
                          - result["common_mode_sensor_fault_likelihood"])
                max_abs_gap = max(max_abs_gap, gap)
                mismatches += not result["observationally_equivalent"]
            rows.append({
                "sensor_count": sensors, "steps": steps,
                "trajectories_exhaustively_checked": len(trajectories),
                "non_equivalent_trajectories": mismatches,
                "max_absolute_likelihood_gap": max_abs_gap,
            })
    result = {
        "benchmark": "pcse_unanchored_sensor_environment_identifiability_v1",
        "synthetic_only": True,
        "total_trajectories": sum(r["trajectories_exhaustively_checked"] for r in rows),
        "all_trajectories_observationally_equivalent": all(
            r["non_equivalent_trajectories"] == 0 for r in rows),
        "results": rows,
        "interpretation": (
            "This is a constructive non-identifiability result for the specified "
            "generative pair, not evidence that every real sensor/environment "
            "problem is unidentifiable. Breaking the equivalence requires an "
            "asymmetric source such as a trusted anchor, independently grounded "
            "dynamics/action constraint, or non-common-mode sensor assumption."
        ),
    }
    with open("pcse_sensor_identifiability_benchmark.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, sort_keys=True)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
