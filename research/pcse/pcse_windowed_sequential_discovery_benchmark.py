"""Calibrated paired benchmark for window-proposed sequential regime discovery."""
import json
import math
import random
from pathlib import Path
from statistics import mean

from pcse_regime_shift import BOCPD, FixedForgetting
from pcse_windowed_sequential_discovery import WindowedSequentialRegimeDiscovery


THRESHOLDS = (math.log(20), math.log(50), math.log(100), math.log(200), math.log(500))


def make_detector(threshold):
    return WindowedSequentialRegimeDiscovery(
        ["s0", "s1"], ["probe"], warmup_events=30,
        candidate_train_events=8, proposal_check_events=4,
        proposal_window_events=12, min_proposal_gain=0.08,
        min_js_distance=0.08, evidence_threshold=threshold,
        validation_horizon=30)


def stream(seed, noise, pattern):
    rng = random.Random(seed)
    if pattern == "stable":
        truth = ["A"] * 270
        switch = None
    elif pattern == "A_B_A":
        truth = ["A"] * 30 + ["B"] * 60 + ["A"] * 60
        switch = 30
    else:
        raise ValueError(pattern)
    observed = [0 if x == "A" else 1 for x in truth]
    observed = [x if rng.random() >= noise else 1-x for x in observed]
    return observed, switch


def evaluate(seed, noise, pattern, threshold, include_baselines=True):
    observations, switch = stream(seed, noise, pattern)
    detector = make_detector(threshold)
    events = [
        {"event_id": f"{seed}-{pattern}-{t}", "event_time": t,
         "state": "s0", "action": "probe",
         "next_state": "s0" if y == 0 else "s1"}
        for t, y in enumerate(observations)
    ]
    d = detector.add_observations(events)
    accepted = [x["accepted_at_event"] for x in d["regimes"]
                if x["state"] == "s0" and x["origin"] == "discovered"]
    idx = {x["event_id"]: i for i, x in enumerate(events)}
    first_accept = min((idx[x] for x in accepted), default=None)
    bp, fp = [], []
    if include_baselines:
        b, f = BOCPD(hazard=0.04), FixedForgetting(discount=0.90)
        for y in observations:
            bp.append(b.update(y, noise))
            fp.append(f.update(y, noise))
    if pattern == "stable":
        return {"seed": seed, "false_discovery": first_accept is not None,
                "bocpd_false_alarm": any(x["B"] >= .8 for x in bp[30:]) if bp else None,
                "fixed_forgetting_false_alarm": any(x["B"] >= .8 for x in fp[30:]) if fp else None}
    delay = first_accept-switch if first_accept is not None else len(observations)-switch
    bdelay = next((t-switch for t in range(switch, 90) if bp[t]["B"] >= .8), 60)
    fdelay = next((t-switch for t in range(switch, 90) if fp[t]["B"] >= .8), 60)
    returned = [d["assignments"].get(f"{seed}-{pattern}-{t}") for t in range(90, 150)]
    regime_count = len([x for x in d["regimes"] if x["state"] == "s0"])
    recurrence_rate = sum(x == 0 for x in returned)/len(returned)
    return {"seed": seed, "detection_delay": max(0, delay),
            "detected_new_regime": regime_count >= 2,
            "bocpd_detection_delay": bdelay, "fixed_forgetting_detection_delay": fdelay,
            "A_recurrence_rate": recurrence_rate,
            "A_recurrence_success": regime_count >= 2 and recurrence_rate >= max(0.50, 1.0-noise-0.05),
            "regime_count": regime_count}


def binomial_cdf(k, n, p):
    return sum(math.comb(n, i) * (p ** i) * ((1-p) ** (n-i))
               for i in range(k+1))


def clopper_pearson_upper(k, n, confidence=0.95):
    if k >= n:
        return 1.0
    target = 1.0-confidence
    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if binomial_cdf(k, n, mid) > target:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def main():
    calibration_n, evaluation_n = 200, 40
    noise_levels = (0.05, 0.15, 0.25)
    results = {}
    for noise in noise_levels:
        calibration = {}
        calibration_upper = {}
        for threshold in THRESHOLDS:
            rows = [evaluate(30000+i, noise, "stable", threshold, include_baselines=False)
                    for i in range(calibration_n)]
            false_count = sum(x["false_discovery"] for x in rows)
            key = str(round(threshold, 6))
            calibration[key] = false_count / calibration_n
            calibration_upper[key] = clopper_pearson_upper(false_count, calibration_n)
        eligible = [t for t in THRESHOLDS
                    if calibration_upper[str(round(t, 6))] <= 0.025]
        chosen = min(eligible) if eligible else max(THRESHOLDS)
        stable = [evaluate(40000+i, noise, "stable", chosen) for i in range(evaluation_n)]
        shifted = [evaluate(50000+i, noise, "A_B_A", chosen) for i in range(evaluation_n)]
        results[str(noise)] = {
            "calibration_false_discovery_by_threshold": calibration,
            "calibration_false_discovery_upper95_by_threshold": calibration_upper,
            "selected_threshold": chosen,
            "evaluation_stable": {
                "sequential_false_discovery_rate": mean(x["false_discovery"] for x in stable),
                "bocpd_false_alarm_rate": mean(x["bocpd_false_alarm"] for x in stable),
                "fixed_forgetting_false_alarm_rate": mean(x["fixed_forgetting_false_alarm"] for x in stable)},
            "evaluation_A_B_A": {
                "sequential_detection_rate": mean(x["detected_new_regime"] for x in shifted),
                "sequential_recurrence_success_rate": mean(x["A_recurrence_success"] for x in shifted),
                "sequential_mean_detection_delay": mean(x["detection_delay"] for x in shifted),
                "bocpd_mean_detection_delay": mean(x["bocpd_detection_delay"] for x in shifted),
                "fixed_forgetting_mean_detection_delay": mean(x["fixed_forgetting_detection_delay"] for x in shifted),
                "sequential_A_recurrence_rate": mean(x["A_recurrence_rate"] for x in shifted),
                "sequential_mean_regime_count": mean(x["regime_count"] for x in shifted)},
            "per_seed": {"stable": stable, "A_B_A": shifted}
        }
    payload = {
        "benchmark": "pcse_windowed_sequential_regime_discovery_v2",
        "protocol": {"calibration_seeds_per_threshold_and_noise": calibration_n,
                     "evaluation_seeds_per_condition": evaluation_n,
                     "calibration_seed_range": [30000, 30000+calibration_n-1],
                     "stable_evaluation_seed_range": [40000, 40000+evaluation_n-1],
                     "shift_evaluation_seed_range": [50000, 50000+evaluation_n-1],
                     "noise_levels": list(noise_levels),
                     "candidate_train": 8, "proposal_check": 4,
                     "proposal_window": 12, "min_proposal_gain": 0.08,
                     "min_js_distance": 0.08, "validation_horizon": 30,
                     "threshold_grid": list(THRESHOLDS),
                     "calibration_target_upper_95pct_false_discovery_rate": 0.025,
                     "recurrence_success_noise_margin": 0.05,
                     "bocpd_hazard": 0.04, "fixed_forgetting_discount": 0.90,
                     "posterior_threshold": 0.8, "paired_observation_streams": True},
        "results": results,
        "limitations": [
            "finite two-outcome categorical probe and one state-action signature",
            "calibration uses synthetic stable streams, not a real environment",
            "threshold is selected separately per known noise level; unknown-noise adaptation is not implemented",
            "BOCPD and fixed forgetting receive the known observation-noise parameter",
            "candidate proposals use a fixed training/check window and are not shared across signatures",
            "no multiple-testing correction across many state-action signatures"
        ]}
    Path("pcse_windowed_sequential_discovery_benchmark.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2, sort_keys=True))
    print("PCSE_WINDOWED_SEQUENTIAL_DISCOVERY_BENCHMARK=COMPLETE")


if __name__ == "__main__":
    main()
