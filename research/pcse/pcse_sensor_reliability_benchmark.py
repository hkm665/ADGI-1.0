"""Deterministic sensor-channel benchmark; synthetic evidence only."""
import json
import random
from pcse_sensor_reliability import OnlineSensorReliability


def run_condition(name, fault, seed, n=240):
    rng = random.Random(seed)
    model = OnlineSensorReliability("sensor", ["red", "green"],
                                    ["red", "green", "blank"])
    for i in range(n):
        truth = "red" if i % 2 == 0 else "green"
        if fault == "healthy":
            observed = truth if rng.random() < 0.97 else ("green" if truth == "red" else "red")
        elif fault == "stuck":
            observed = "blank"
        elif fault == "random":
            observed = rng.choice(["red", "green", "blank"])
        elif fault == "drift":
            p = min(0.95, 0.02 + 0.9 * i / (n - 1))
            observed = "blank" if rng.random() < p else truth
        else:
            raise ValueError(fault)
        model.add_event(event_id=f"{name}-{i}", event_time=i, observed=observed,
                        anchor_true=truth, anchor_confidence=0.999,
                        anchor_source="independent_anchor")
    return model.diagnostics()


def main():
    conditions = {}
    for j, fault in enumerate(("healthy", "stuck", "random", "drift")):
        rows = [run_condition(fault, fault, 8100 + j * 100 + seed)
                for seed in range(40)]
        values = [x["mean_diagonal_reliability"] for x in rows]
        conditions[fault] = {
            "seeds": len(rows),
            "mean_reliability": sum(values) / len(values),
            "min_reliability": min(values),
            "max_reliability": max(values),
            "trusted_anchors_per_seed": rows[0]["trusted_anchor_count"],
        }
    result = {
        "benchmark": "pcse_sensor_reliability_v1",
        "synthetic_only": True,
        "conditions": conditions,
        "interpretation": (
            "Dirichlet confusion estimates recover anchored observation-channel "
            "quality in this finite categorical setup; this does not establish "
            "real-world fault detection or environment-regime identification."
        ),
    }
    with open("pcse_sensor_reliability_benchmark.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, sort_keys=True)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
