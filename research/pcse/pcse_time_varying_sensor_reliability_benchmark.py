"""Paired synthetic benchmark for time-varying sensor reliability; not real-world evidence."""
import json
import random
from pcse_time_varying_sensor_reliability import TimeVaryingSensorReliability


def run(seed, condition):
    rng = random.Random(seed)
    model = TimeVaryingSensorReliability(
        "cam", ["red", "green"], ["red", "green", "blank"],
        window_size=30, expected_error_rate=.05,
        cusum_drift=.25, cusum_threshold=5.0)
    alarm_time = None
    shift_at = 120 if condition in ("sensor_shift", "environment_and_sensor_shift") else None
    for t in range(240):
        truth = ("red" if t % 2 == 0 else "green")
        if condition in ("environment_shift", "environment_and_sensor_shift") and t >= 120:
            truth = "green" if truth == "red" else "red"
        faulty = condition in ("sensor_shift", "environment_and_sensor_shift") and t >= 120
        if faulty:
            observed = "blank" if rng.random() < .95 else truth
        else:
            observed = truth if rng.random() < .97 else ("green" if truth == "red" else "red")
        d = model.add_event(
            event_id=f"{condition}-{seed}-{t}", event_time=t, observed=observed,
            anchor_true=truth, anchor_confidence=.999,
            anchor_source="independent_anchor")
        if shift_at is not None and alarm_time is None and d["change_points"]:
            alarm_time = d["change_points"][0]["event_time"]
    return {
        "seed": seed, "condition": condition, "alarm_time": alarm_time,
        "detection_delay": None if alarm_time is None else alarm_time - shift_at,
        "final_window_matrix": model.diagnostics()["posterior_confusion_matrix"],
        "change_points": model.diagnostics()["change_points"],
    }


def main():
    conditions = {}
    for condition in ("stable", "sensor_shift", "environment_shift",
                      "environment_and_sensor_shift"):
        rows = [run(93000 + i, condition) for i in range(40)]
        alarms = [r for r in rows if r["alarm_time"] is not None]
        delays = [r["detection_delay"] for r in alarms if r["detection_delay"] is not None]
        conditions[condition] = {
            "seeds": len(rows), "alarms": len(alarms),
            "false_alarm_rate": len(alarms) / len(rows) if condition in ("stable", "environment_shift") else None,
            "detection_rate": len(alarms) / len(rows) if condition in ("sensor_shift", "environment_and_sensor_shift") else None,
            "mean_detection_delay": sum(delays) / len(delays) if delays else None,
            "per_seed": rows,
        }
    result = {
        "benchmark": "pcse_time_varying_sensor_reliability_v1",
        "synthetic_only": True, "seeds_per_condition": 40,
        "cusum_threshold": 5.0, "window_size": 30,
        "conditions": conditions,
        "interpretation": (
            "The detector is evaluated against externally supplied trusted anchors. "
            "Environment-only changes preserve sensor correctness; this benchmark "
            "does not establish anchor trustworthiness or real-world fault diagnosis."
        ),
    }
    with open("pcse_time_varying_sensor_reliability_benchmark.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, sort_keys=True)
    summary = {k: {x: v for x, v in row.items() if x != "per_seed"}
               for k, row in conditions.items()}
    print(json.dumps({"summary": summary, "benchmark": result["benchmark"]}, indent=2))


if __name__ == "__main__":
    main()
