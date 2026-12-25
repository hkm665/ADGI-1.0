"""Paired head-to-head: residual regime discovery vs fixed forgetting and BOCPD.

All methods receive the exact same noisy categorical stream per seed. The
discovery method is evaluated on first acceptance and recurrence assignment;
the Bayesian baselines are evaluated by posterior threshold crossings.
Synthetic finite-regime evidence only.
"""
import json
import random
from pathlib import Path
from statistics import mean

from pcse_multi_regime_discovery import MultiRegimeDiscovery
from pcse_regime_shift import BOCPD, FixedForgetting


def make_discovery():
    return MultiRegimeDiscovery(
        ["s0", "s1"], ["probe"], warmup_events=30,
        candidate_train_events=12, candidate_validation_events=8,
        anomaly_probability_threshold=0.15, min_log_loss_gain=0.25)


def run(seed, noise, pattern):
    rng = random.Random(seed)
    if pattern == "stable":
        truth = ["A"] * 240
        changes = []
    elif pattern == "A_B_A":
        truth = ["A"] * 30 + ["A"] * 20 + ["B"] * 60 + ["A"] * 60
        changes = [50, 110]
    else:
        raise ValueError(pattern)
    obs = [0 if r == "A" else 1 for r in truth]
    obs = [y if rng.random() >= noise else 1-y for y in obs]

    discovery = make_discovery()
    bocpd, forgetting = BOCPD(hazard=0.04), FixedForgetting(discount=0.90)
    first_accept, recurrence = None, None
    b_post, f_post = [], []
    discovered_indices = []
    for t, y in enumerate(obs):
        nxt = "s1" if y == 0 else "s0"
        event_id = f"{seed}-{pattern}-{t}"
        d = discovery.add_observation(event_id=event_id, event_time=t,
                                      state="s0", action="probe", next_state=nxt)
        regs = [x for x in d["regimes"] if x["state"] == "s0" and x["action"] == "probe"]
        if len(regs) >= 2 and first_accept is None:
            first_accept = t
        assignment = d["assignments"].get(event_id)
        discovered_indices.append(assignment)
        b_post.append(bocpd.update(y, noise))
        f_post.append(forgetting.update(y, noise))

    if pattern == "stable":
        false_discovery = first_accept is not None
        return {"seed": seed, "first_accept": first_accept,
                "false_discovery": false_discovery,
                "bocpd_false_alarm": any(p["B"] >= .8 for p in b_post[30:]),
                "forgetting_false_alarm": any(p["B"] >= .8 for p in f_post[30:])}

    # First B discovery is scored from the true B onset; A recurrence is scored
    # only if the residual detector assigns the returning observations to regime 0.
    b_delay = None if first_accept is None else first_accept - changes[0]
    b_delay = max(0, b_delay) if b_delay is not None else len(truth)-changes[0]
    b_bocpd = next((t-changes[0] for t in range(changes[0], changes[1])
                    if b_post[t]["B"] >= .8), changes[1]-changes[0])
    b_forget = next((t-changes[0] for t in range(changes[0], changes[1])
                     if f_post[t]["B"] >= .8), changes[1]-changes[0])
    a_bocpd = next((t-changes[1] for t in range(changes[1], len(truth))
                    if b_post[t]["A"] >= .8), len(truth)-changes[1])
    a_forget = next((t-changes[1] for t in range(changes[1], len(truth))
                     if f_post[t]["A"] >= .8), len(truth)-changes[1])
    return_assignments = discovered_indices[changes[1]:]
    recurrence_ok = (sum(x == 0 for x in return_assignments) / len(return_assignments) >= 0.80
                     and len([x for x in discovery.diagnostics()["regimes"]
                              if x["state"] == "s0" and x["action"] == "probe"]) == 2)
    return {"seed": seed, "discovery_B_delay": b_delay,
            "bocpd_B_delay": b_bocpd, "forgetting_B_delay": b_forget,
            "bocpd_A_return_delay": a_bocpd, "forgetting_A_return_delay": a_forget,
            "discovery_A_recurrence": recurrence_ok,
            "discovery_regime_count": len([x for x in discovery.diagnostics()["regimes"]
                                            if x["state"] == "s0" and x["action"] == "probe"])}


def main():
    seeds = 40
    noise_levels = (0.05, 0.15, 0.25)
    results = {}
    for noise in noise_levels:
        stable = [run(10000+i, noise, "stable") for i in range(seeds)]
        shifted = [run(20000+i, noise, "A_B_A") for i in range(seeds)]
        results[str(noise)] = {
            "stable_controls": {
                "discovery_false_discovery_rate": mean(x["false_discovery"] for x in stable),
                "bocpd_false_alarm_rate": mean(x["bocpd_false_alarm"] for x in stable),
                "fixed_forgetting_false_alarm_rate": mean(x["forgetting_false_alarm"] for x in stable)},
            "A_B_A": {
                "discovery_B_mean_delay": mean(x["discovery_B_delay"] for x in shifted),
                "bocpd_B_mean_delay": mean(x["bocpd_B_delay"] for x in shifted),
                "fixed_forgetting_B_mean_delay": mean(x["forgetting_B_delay"] for x in shifted),
                "bocpd_A_return_mean_delay": mean(x["bocpd_A_return_delay"] for x in shifted),
                "fixed_forgetting_A_return_mean_delay": mean(x["forgetting_A_return_delay"] for x in shifted),
                "discovery_A_recurrence_rate": mean(x["discovery_A_recurrence"] for x in shifted),
                "discovery_mean_regime_count": mean(x["discovery_regime_count"] for x in shifted)},
            "per_seed": {"stable": stable, "A_B_A": shifted}}
    payload = {
        "benchmark": "pcse_paired_multiregime_vs_bocpd_v1",
        "protocol": {"seeds_per_condition": seeds, "noise_levels": list(noise_levels),
                     "stream_length_stable": 240, "warmup": 30,
                     "candidate_train": 12, "candidate_validation": 8,
                     "bocpd_hazard": 0.04, "fixed_forgetting_discount": 0.90,
                     "posterior_detection_threshold": 0.8,
                     "paired_observations": True,
                     "same_seed_noise_stream_per_method": True},
        "results": results,
        "limitations": [
            "finite two-regime categorical probe; no unknown continuous dynamics",
            "the residual detector accepts a new prototype after sequential holdout",
            "BOCPD and fixed forgetting classify only the supplied A/B alternatives",
            "stable-control false alarms use posterior threshold crossing, not a multiple-testing-adjusted test",
            "synthetic symmetric observation noise; no real environment evidence"
        ]}
    Path("pcse_paired_multiregime_benchmark.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2, sort_keys=True))
    print("PCSE_PAIRED_MULTIREGIME_BENCHMARK=COMPLETE")


if __name__ == "__main__":
    main()
