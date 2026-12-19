import json
import random
from pathlib import Path
from pcse_multiregime_discovery import MultiRegimeMechanismDiscovery


def make():
    return MultiRegimeMechanismDiscovery(
        ["s0", "s1", "s2"], ["move"], warmup_events=30,
        candidate_train_events=8, candidate_validation_events=4,
        anomaly_probability_threshold=0.20, min_log_loss_gain=0.35)


def add(model, seed, index, outcome):
    model.add_observation(event_id=f"{seed}-{index}", event_time=index,
                          state="s0", action="move", next_state=outcome)


def run(seed, pattern):
    rng = random.Random(seed)
    model = make()
    for i in range(30):
        add(model, seed, i, "s1")
    if pattern == "stable_noise":
        outcomes = ["s2" if rng.random() < 0.05 else "s1" for _ in range(240)]
    elif pattern == "short_burst":
        outcomes = ["s2" if 80 <= i < 90 else "s1" for i in range(160)]
    elif pattern == "single_shift":
        outcomes = ["s1"] * 40 + ["s2"] * 30
    elif pattern == "return_shift":
        outcomes = ["s1"] * 20 + ["s2"] * 24 + ["s1"] * 20 + ["s0"] * 24
    else:
        raise ValueError(pattern)
    for offset, outcome in enumerate(outcomes, 30):
        add(model, seed, offset, outcome)
    d = model.diagnostics()
    return {
        "seed": seed, "pattern": pattern,
        "accepted_regimes": len(d["accepted_regimes"]),
        "accepted_at": [r["accepted_at_event"] for r in d["accepted_regimes"]],
        "pending": d["candidate_pending_counts"],
    }


def main():
    results = {
        pattern: [run(seed, pattern) for seed in range(30)]
        for pattern in ("stable_noise", "short_burst", "single_shift", "return_shift")
    }
    summary = {
        "stable_noise_false_discoveries": sum(x["accepted_regimes"] > 1 for x in results["stable_noise"]),
        "short_burst_false_discoveries": sum(x["accepted_regimes"] > 1 for x in results["short_burst"]),
        "single_shift_detection_rate": sum(x["accepted_regimes"] == 2 for x in results["single_shift"]) / 30,
        "return_shift_two_new_regime_rate": sum(x["accepted_regimes"] == 3 for x in results["return_shift"]) / 30,
    }
    payload = {
        "benchmark": "pcse_multi_regime_recurrence_v1",
        "protocol": {"seeds_per_condition": 30, "warmup": 30, "candidate_train": 8,
                     "candidate_validation": 4, "stable_noise_probability": 0.05,
                     "short_burst_length": 10},
        "results": results, "summary": summary,
        "limitations": [
            "one finite categorical state-action signature",
            "abrupt deterministic regime transitions except stable iid noise",
            "fixed thresholds; no parameter tuning on benchmark streams",
            "candidate validation is sequential and does not establish open-world causal discovery",
        ],
    }
    Path("pcse_multiregime_discovery_benchmark.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2, sort_keys=True))
    assert summary["stable_noise_false_discoveries"] == 0
    assert summary["short_burst_false_discoveries"] == 0
    assert summary["single_shift_detection_rate"] == 1.0
    assert summary["return_shift_two_new_regime_rate"] == 1.0
    print("PCSE_MULTI_REGIME_BENCHMARK=PASS")


if __name__ == "__main__":
    main()
