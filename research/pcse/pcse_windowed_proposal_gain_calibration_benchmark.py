"""Calibrate proposal strength for the windowed sequential regime detector.

For each known synthetic observation-noise level, proposal-gain selection uses
200 independent stable calibration streams and a one-sided 95% exact binomial
upper bound. Selected gains are evaluated on disjoint stable and A->B->A seeds.
"""
import json
import math
import random
from pathlib import Path
from statistics import mean

from pcse_regime_shift import BOCPD, FixedForgetting
from pcse_windowed_sequential_discovery import WindowedSequentialRegimeDiscovery


PROPOSAL_GAINS = (0.08, 0.12, 0.16, 0.20, 0.25)
EVIDENCE_THRESHOLDS = {0.05: math.log(20), 0.15: math.log(500), 0.25: math.log(500)}


def make_detector(evidence_threshold, proposal_gain):
    return WindowedSequentialRegimeDiscovery(
        ["s0", "s1"], ["probe"], warmup_events=30,
        candidate_train_events=8, proposal_check_events=4,
        proposal_window_events=12, min_proposal_gain=proposal_gain,
        min_js_distance=0.08, evidence_threshold=evidence_threshold,
        validation_horizon=30)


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
    return (lo+hi)/2


def make_stream(seed, noise, pattern):
    rng = random.Random(seed)
    if pattern == "stable":
        truth, switch = ["A"]*270, None
    else:
        truth, switch = ["A"]*30 + ["B"]*60 + ["A"]*60, 30
    obs = [0 if x == "A" else 1 for x in truth]
    return [x if rng.random() >= noise else 1-x for x in obs], switch


def evaluate(seed, noise, pattern, evidence_threshold, proposal_gain, comparators=True):
    obs, switch = make_stream(seed, noise, pattern)
    detector = make_detector(evidence_threshold, proposal_gain)
    events = [{"event_id": f"{seed}-{pattern}-{t}", "event_time": t,
               "state": "s0", "action": "probe",
               "next_state": "s0" if y == 0 else "s1"}
              for t, y in enumerate(obs)]
    d = detector.add_observations(events)
    accepted = [x["accepted_at_event"] for x in d["regimes"]
                if x["state"] == "s0" and x["origin"] == "discovered"]
    idx = {x["event_id"]: i for i, x in enumerate(events)}
    first = min((idx[x] for x in accepted), default=None)
    bp, fp = [], []
    if comparators:
        b, f = BOCPD(hazard=0.04), FixedForgetting(discount=0.90)
        for y in obs:
            bp.append(b.update(y, noise))
            fp.append(f.update(y, noise))
    if pattern == "stable":
        return {"seed": seed, "false_discovery": first is not None,
                "bocpd_false_alarm": any(x["B"] >= .8 for x in bp[30:]) if bp else None,
                "fixed_forgetting_false_alarm": any(x["B"] >= .8 for x in fp[30:]) if fp else None}
    delay = first-switch if first is not None else len(obs)-switch
    bdelay = next((t-switch for t in range(switch,90) if bp[t]["B"] >= .8),60) if bp else None
    fdelay = next((t-switch for t in range(switch,90) if fp[t]["B"] >= .8),60) if fp else None
    returned = [d["assignments"].get(f"{seed}-{pattern}-{t}") for t in range(90,150)]
    rate = sum(x == 0 for x in returned)/len(returned)
    regimes = len([x for x in d["regimes"] if x["state"] == "s0"])
    return {"seed": seed, "detected": regimes >= 2, "delay": max(0,delay),
            "bocpd_delay": bdelay, "fixed_forgetting_delay": fdelay,
            "A_recurrence_accuracy": rate,
            "A_recurrence_success": regimes >= 2 and rate >= max(0.5,1.0-noise-0.05),
            "regime_count": regimes}


def main():
    calibration_n, evaluation_n = 200, 40
    results = {}
    for noise in (0.05,0.15,0.25):
        evidence = EVIDENCE_THRESHOLDS[noise]
        calibration = {}
        for gain in PROPOSAL_GAINS:
            rows = [evaluate(60000+i,noise,"stable",evidence,gain,comparators=False)
                    for i in range(calibration_n)]
            k = sum(x["false_discovery"] for x in rows)
            calibration[str(gain)] = {
                "false_discovery_rate": k/calibration_n,
                "upper95": clopper_pearson_upper(k,calibration_n)}
        eligible = [g for g in PROPOSAL_GAINS if calibration[str(g)]["upper95"] <= 0.025]
        chosen = min(eligible) if eligible else max(PROPOSAL_GAINS)
        stable = [evaluate(70000+i,noise,"stable",evidence,chosen) for i in range(evaluation_n)]
        shifted = [evaluate(80000+i,noise,"A_B_A",evidence,chosen) for i in range(evaluation_n)]
        results[str(noise)] = {
            "evidence_threshold": evidence,
            "calibration_by_proposal_gain": calibration,
            "selected_proposal_gain": chosen,
            "evaluation_stable": {
                "false_discovery_rate": mean(x["false_discovery"] for x in stable),
                "bocpd_false_alarm_rate": mean(x["bocpd_false_alarm"] for x in stable),
                "fixed_forgetting_false_alarm_rate": mean(x["fixed_forgetting_false_alarm"] for x in stable)},
            "evaluation_A_B_A": {
                "detection_rate": mean(x["detected"] for x in shifted),
                "mean_detection_delay": mean(x["delay"] for x in shifted),
                "bocpd_mean_delay": mean(x["bocpd_delay"] for x in shifted),
                "fixed_forgetting_mean_delay": mean(x["fixed_forgetting_delay"] for x in shifted),
                "A_recurrence_accuracy": mean(x["A_recurrence_accuracy"] for x in shifted),
                "A_recurrence_success_rate": mean(x["A_recurrence_success"] for x in shifted),
                "mean_regime_count": mean(x["regime_count"] for x in shifted)}
        }
    payload = {
        "benchmark": "pcse_windowed_proposal_gain_calibration_v1",
        "protocol": {"calibration_seeds_per_gain_and_noise": calibration_n,
                     "evaluation_seeds_per_condition": evaluation_n,
                     "calibration_seed_range": [60000,60199],
                     "stable_evaluation_seed_range": [70000,70039],
                     "shift_evaluation_seed_range": [80000,80039],
                     "proposal_gain_grid": list(PROPOSAL_GAINS),
                     "evidence_threshold_by_noise": EVIDENCE_THRESHOLDS,
                     "upper95_target": 0.025,
                     "candidate_train": 8, "proposal_check": 4,
                     "proposal_window": 12, "min_js_distance": 0.08,
                     "validation_horizon": 30},
        "results": results,
        "limitations": [
            "finite two-outcome categorical stream and one state-action signature",
            "noise level is supplied; this is not unknown-noise adaptation",
            "proposal gain is selected on stable calibration streams only",
            "no multiple-testing correction across many state-action signatures",
            "synthetic evidence only; not production-ready"
        ]}
    Path("pcse_windowed_proposal_gain_calibration_benchmark.json").write_text(
        json.dumps(payload,indent=2,sort_keys=True)+"\n",encoding="utf-8")
    print(json.dumps(payload,indent=2,sort_keys=True))
    print("PCSE_WINDOWED_PROPOSAL_GAIN_CALIBRATION=COMPLETE")


if __name__ == "__main__":
    main()
