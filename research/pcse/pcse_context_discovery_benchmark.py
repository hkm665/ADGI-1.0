import json
import random
from pathlib import Path
from pcse_context_discovery import OnlineMechanismDiscovery


def make(seed):
    return OnlineMechanismDiscovery(["s0", "s1", "s2"], ["move"],
                                    warmup_events=30, candidate_train_events=8,
                                    candidate_validation_events=4,
                                    anomaly_probability_threshold=0.20,
                                    min_log_loss_gain=0.35)


def run(seed, shifted):
    rng = random.Random(seed)
    model = make(seed)
    t = 0
    for _ in range(30):
        model.add_observation(event_id=f"{seed}-warm-{t}", event_time=t,
                              state="s0", action="move", next_state="s1")
        t += 1
    # Sparse isolated noise before the possible shift.
    for _ in range(40):
        outcome = "s2" if rng.random() < 0.05 else "s1"
        model.add_observation(event_id=f"{seed}-pre-{t}", event_time=t,
                              state="s0", action="move", next_state=outcome)
        t += 1
    shift_index = t
    for j in range(30 if shifted else 120):
        outcome = "s2" if shifted else ("s2" if rng.random() < 0.05 else "s1")
        model.add_observation(event_id=f"{seed}-post-{t}", event_time=t,
                              state="s0", action="move", next_state=outcome)
        t += 1
        if model.diagnostics()["accepted_mechanisms"]:
            return {"seed": seed, "shifted": shifted, "detected": True,
                    "delay": t - shift_index if shifted else None,
                    "false_discovery": not shifted,
                    "accepted_at": model.diagnostics()["accepted_mechanisms"][0]["accepted_at_event"]}
    return {"seed": seed, "shifted": shifted, "detected": False,
            "delay": None, "false_discovery": False, "accepted_at": None}


def main():
    shifted = [run(seed, True) for seed in range(10)]
    stable = [run(seed + 100, False) for seed in range(10)]
    detected = sum(x["detected"] for x in shifted)
    false = sum(x["false_discovery"] for x in stable)
    delays = [x["delay"] for x in shifted if x["delay"] is not None]
    result = {
        "benchmark": "pcse_residual_context_discovery_v1",
        "protocol": {"seeds_per_condition": 10, "warmup": 30,
                     "pre_shift_observations": 40, "post_shift_observations": 30,
                     "stable_control_observations": 120,
                     "candidate_train": 8, "candidate_validation": 4,
                     "noise_probability": 0.05},
        "shifted": shifted, "stable_controls": stable,
        "summary": {"shift_detection_rate": detected / len(shifted),
                    "false_discovery_rate": false / len(stable),
                    "mean_detection_delay": sum(delays) / len(delays) if delays else None,
                    "max_detection_delay": max(delays) if delays else None},
        "limitations": [
            "single finite categorical state-action transition signature",
            "candidate detector uses a fixed warmup incumbent and fixed thresholds",
            "candidate training and validation are sequential blocks, not randomized holdout",
            "no simultaneous multiple mechanisms or overlapping context mixtures",
            "synthetic stationary noise and abrupt single-regime shift only"
        ]
    }
    Path("pcse_context_discovery_benchmark.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, sort_keys=True))
    assert detected == 10, "all synthetic shifts should be detected"
    assert false == 0, "stable controls must have zero false discoveries"
    assert min(delays) >= 12 and max(delays) <= 12
    print("PCSE_CONTEXT_DISCOVERY_BENCHMARK=PASS")


if __name__ == "__main__":
    main()
