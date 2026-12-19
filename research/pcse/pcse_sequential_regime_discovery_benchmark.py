"""Calibrated paired comparison of sequential regime evidence and baselines.

Threshold selection uses disjoint stable calibration seeds for each noise level.
Evaluation seeds are never used for threshold selection. All algorithms receive
the same generated observation stream within each evaluation seed.
"""
import json
import math
import random
from pathlib import Path
from statistics import mean

from pcse_regime_shift import BOCPD, FixedForgetting
from pcse_sequential_regime_discovery import SequentialRegimeDiscovery


THRESHOLDS = (math.log(20), math.log(50), math.log(100), math.log(200), math.log(500))


def make_detector(threshold):
    return SequentialRegimeDiscovery(
        ["s0", "s1"], ["probe"], warmup_events=30,
        candidate_train_events=12, candidate_window_events=30,
        anomaly_probability_threshold=0.15, evidence_threshold=threshold)


def stream(seed, noise, pattern):
    rng = random.Random(seed)
    if pattern == "stable":
        truth = ["A"] * 240
        switch = None
    elif pattern == "A_B_A":
        truth = ["A"] * 30 + ["B"] * 60 + ["A"] * 60
        switch = 30
    else:
        raise ValueError(pattern)
    observed = [0 if x == "A" else 1 for x in truth]
    observed = [x if rng.random() >= noise else 1-x for x in observed]
    return truth, observed, switch


def evaluate(seed, noise, pattern, threshold):
    truth, observations, switch = stream(seed, noise, pattern)
    detector = make_detector(threshold)
    bocpd, forgetting = BOCPD(hazard=0.04), FixedForgetting(discount=0.90)
    events = [
        {"event_id": f"{seed}-{pattern}-{t}", "event_time": t,
         "state": "s0", "action": "probe",
         "next_state": "s0" if y == 0 else "s1"}
        for t, y in enumerate(observations)
    ]
    d = detector.add_observations(events)
    accepted_events = [
        x["accepted_at_event"] for x in d["regimes"]
        if x["state"] == "s0" and x["origin"] == "discovered"
    ]
    event_index = {e["event_id"]: i for i, e in enumerate(events)}
    first_accept = min((event_index[x] for x in accepted_events), default=None)
    b_post, f_post = [], []
    for y in observations:
        b_post.append(bocpd.update(y, noise))
        f_post.append(forgetting.update(y, noise))

    if pattern == "stable":
        return {
            "seed": seed,
            "sequential_false_discovery": first_accept is not None,
            "bocpd_false_alarm": any(x["B"] >= .8 for x in b_post[30:]),
            "fixed_forgetting_false_alarm": any(x["B"] >= .8 for x in f_post[30:])
        }
    delay = (first_accept - switch) if first_accept is not None else len(observations)-switch
    b_delay = next((t-switch for t in range(switch, 90)
                    if b_post[t]["B"] >= .8), 60)
    f_delay = next((t-switch for t in range(switch, 90)
                    if f_post[t]["B"] >= .8), 60)
    recurrence_assignments = [
        d["assignments"].get(f"{seed}-{pattern}-{t}") for t in range(90, len(observations))
    ]
    recurrence_rate = sum(x == 0 for x in recurrence_assignments) / len(recurrence_assignments)
    return {
        "seed": seed,
        "sequential_detection_delay": max(0, delay),
        "bocpd_detection_delay": b_delay,
        "fixed_forgetting_detection_delay": f_delay,
        "sequential_A_recurrence_rate": recurrence_rate,
        "sequential_regime_count": len([x for x in d["regimes"] if x["state"] == "s0"])
    }


def main():
    n_calibration = 40
    n_evaluation = 40
    noise_levels = (0.05, 0.15, 0.25)
    results = {}
    for noise in noise_levels:
        calibration = {}
        for threshold in THRESHOLDS:
            rows = [evaluate(30000+i, noise, "stable", threshold)
                    for i in range(n_calibration)]
            calibration[str(round(threshold, 6))] = mean(
                x["sequential_false_discovery"] for x in rows)
        eligible = [t for t in THRESHOLDS
                    if calibration[str(round(t, 6))] <= 0.05]
        chosen = min(eligible) if eligible else max(THRESHOLDS)

        stable = [evaluate(40000+i, noise, "stable", chosen)
                  for i in range(n_evaluation)]
        shifted = [evaluate(50000+i, noise, "A_B_A", chosen)
                   for i in range(n_evaluation)]
        results[str(noise)] = {
            "calibration_false_discovery_by_threshold": calibration,
            "selected_threshold": chosen,
            "evaluation_stable": {
                "sequential_false_discovery_rate": mean(x["sequential_false_discovery"] for x in stable),
                "bocpd_false_alarm_rate": mean(x["bocpd_false_alarm"] for x in stable),
                "fixed_forgetting_false_alarm_rate": mean(x["fixed_forgetting_false_alarm"] for x in stable)},
            "evaluation_A_B_A": {
                "sequential_mean_detection_delay": mean(x["sequential_detection_delay"] for x in shifted),
                "bocpd_mean_detection_delay": mean(x["bocpd_detection_delay"] for x in shifted),
                "fixed_forgetting_mean_detection_delay": mean(x["fixed_forgetting_detection_delay"] for x in shifted),
                "sequential_A_recurrence_rate": mean(x["sequential_A_recurrence_rate"] for x in shifted),
                "sequential_mean_regime_count": mean(x["sequential_regime_count"] for x in shifted)},
            "per_seed": {"stable": stable, "A_B_A": shifted}
        }

    payload = {
        "benchmark": "pcse_sequential_regime_evidence_calibrated_v1",
        "protocol": {
            "calibration_seeds_per_threshold_and_noise": n_calibration,
            "evaluation_seeds_per_condition": n_evaluation,
            "calibration_seed_range": [30000, 30000+n_calibration-1],
            "stable_evaluation_seed_range": [40000, 40000+n_evaluation-1],
            "shift_evaluation_seed_range": [50000, 50000+n_evaluation-1],
            "noise_levels": list(noise_levels),
            "candidate_train": 12, "candidate_window": 30,
            "threshold_grid": list(THRESHOLDS),
            "calibration_target_false_discovery_rate": 0.05,
            "bocpd_hazard": 0.04, "fixed_forgetting_discount": 0.90,
            "posterior_threshold": 0.8,
            "paired_observation_streams": True
        },
        "results": results,
        "limitations": [
            "finite two-outcome categorical probe and one state-action signature",
            "calibration uses stable synthetic streams, not a real environment",
            "threshold is selected separately per known noise level; unknown noise adaptation is not implemented",
            "BOCPD and fixed forgetting receive the known observation-noise parameter",
            "sequential candidate prototypes are frozen after training",
            "no multiple-testing correction across many state-action signatures"
        ]
    }
    Path("pcse_sequential_regime_discovery_benchmark.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2, sort_keys=True))
    print("PCSE_SEQUENTIAL_REGIME_DISCOVERY_BENCHMARK=COMPLETE")


if __name__ == "__main__":
    main()
