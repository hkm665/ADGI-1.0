import json
import random
from pathlib import Path
from pcse_multi_regime_discovery import MultiRegimeDiscovery


def model():
    return MultiRegimeDiscovery(
        ["s0", "s1", "s2"], ["move", "wait"],
        warmup_events=30, candidate_train_events=12,
        candidate_validation_events=8,
        anomaly_probability_threshold=0.15,
        min_log_loss_gain=0.25)


def add(m, seed, t, nxt, key="move"):
    return m.add_observation(event_id=f"{seed}-{key}-{t}", event_time=t,
                             state="s0", action=key, next_state=nxt)


def abrupt_aba(seed):
    m, t = model(), 0
    for _ in range(30):
        add(m, seed, t, "s1"); t += 1
    for _ in range(20):
        add(m, seed, t, "s2"); t += 1
    discovered_at = t - 1
    for _ in range(20):
        add(m, seed, t, "s1"); t += 1
    d = m.diagnostics()
    regimes = [r for r in d["regimes"] if r["state"] == "s0" and r["action"] == "move"]
    return {"seed": seed, "regime_count": len(regimes),
            "b_discovery_delay": discovered_at - 30 + 1,
            "a_recurrence_without_new_regime": len(regimes) == 2,
            "pending_after_return": d["pending_counts"].get("s0|move", 0)}


def burst_negative(seed):
    m, t = model(), 0
    for _ in range(30):
        add(m, seed, t, "s1"); t += 1
    for _ in range(7):
        add(m, seed, t, "s2"); t += 1
    for _ in range(100):
        add(m, seed, t, "s1"); t += 1
    d = m.diagnostics()
    regimes = [r for r in d["regimes"] if r["state"] == "s0" and r["action"] == "move"]
    return {"seed": seed, "regime_count": len(regimes),
            "false_discovery": len(regimes) > 1,
            "rejected_blocks": d["rejected_candidate_blocks"].get("s0|move", 0)}


def gradual_drift(seed):
    rng = random.Random(seed)
    m, t = model(), 0
    for _ in range(30):
        add(m, seed, t, "s1"); t += 1
    first_candidate = None
    for j in range(120):
        p_s2 = 0.02 + 0.96 * (j / 119)
        nxt = "s2" if rng.random() < p_s2 else "s1"
        add(m, seed, t, nxt); t += 1
        d = m.diagnostics()
        if len([r for r in d["regimes"] if r["action"] == "move"]) > 1 and first_candidate is None:
            first_candidate = j + 1
    d = m.diagnostics()
    regimes = [r for r in d["regimes"] if r["state"] == "s0" and r["action"] == "move"]
    return {"seed": seed, "accepted_regime_count": len(regimes),
            "first_discovery_offset": first_candidate,
            "pending_count": d["pending_counts"].get("s0|move", 0)}


def multi_signature(seed):
    m, t = model(), 0
    # Warm-up two distinct action signatures.
    for _ in range(30):
        m.add_observation(event_id=f"{seed}-m-{t}", event_time=t, state="s0",
                          action="move", next_state="s1"); t += 1
    for _ in range(30):
        m.add_observation(event_id=f"{seed}-w-{t}", event_time=t, state="s0",
                          action="wait", next_state="s0"); t += 1
    for _ in range(20):
        m.add_observation(event_id=f"{seed}-mb-{t}", event_time=t, state="s0",
                          action="move", next_state="s2"); t += 1
    d = m.diagnostics()
    counts = {a: sum(1 for r in d["regimes"] if r["action"] == a)
              for a in ("move", "wait")}
    return {"seed": seed, "regime_counts_by_action": counts}


def main():
    seeds = list(range(20))
    aba = [abrupt_aba(s) for s in seeds]
    bursts = [burst_negative(s + 100) for s in seeds]
    gradual = [gradual_drift(s + 200) for s in seeds]
    signatures = [multi_signature(s + 300) for s in seeds]
    result = {
        "benchmark": "pcse_multi_regime_discovery_v0_9",
        "protocol": {
            "seeds_per_condition": 20,
            "fixed_parameters": {"warmup": 30, "candidate_train": 12,
                                 "candidate_validation": 8,
                                 "anomaly_probability_threshold": 0.15,
                                 "minimum_log_loss_gain": 0.25},
            "conditions": ["A_to_B_to_A", "seven_event_anomaly_burst_negative_control",
                           "linear_probability_drift", "two_state_action_signatures"],
            "thresholds_not_tuned_on_test_seeds": True
        },
        "a_to_b_to_a": aba,
        "anomaly_burst_negative_control": bursts,
        "gradual_drift": gradual,
        "multiple_signatures": signatures,
        "summary": {
            "aba_two_regimes_rate": sum(x["regime_count"] == 2 for x in aba) / len(aba),
            "aba_recurrence_rate": sum(x["a_recurrence_without_new_regime"] for x in aba) / len(aba),
            "burst_false_discovery_rate": sum(x["false_discovery"] for x in bursts) / len(bursts),
            "gradual_discovery_rate": sum(x["accepted_regime_count"] > 1 for x in gradual) / len(gradual),
            "gradual_mean_first_discovery_offset": (
                sum(x["first_discovery_offset"] for x in gradual if x["first_discovery_offset"] is not None) /
                max(1, sum(x["first_discovery_offset"] is not None for x in gradual))),
            "signature_isolation_rate": sum(
                x["regime_counts_by_action"] == {"move": 2, "wait": 1} for x in signatures) / len(signatures)
        },
        "limitations": [
            "each state-action signature has its own categorical regime bank; no shared latent mechanism",
            "abrupt A-B-A and gradual drift are synthetic; no real environment evidence",
            "candidate validation is sequential and fixed-size, not randomized across independent environments",
            "no BOCPD or fixed-forgetting head-to-head on these exact streams yet",
            "frozen regime prototypes do not adapt within-regime parameter drift",
            "no multiple-testing correction across many state-action signatures"
        ]
    }
    Path("pcse_multi_regime_discovery_benchmark.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, sort_keys=True))
    assert result["summary"]["aba_two_regimes_rate"] == 1.0
    assert result["summary"]["aba_recurrence_rate"] == 1.0
    assert result["summary"]["burst_false_discovery_rate"] == 0.0
    assert result["summary"]["signature_isolation_rate"] == 1.0
    print("PCSE_MULTI_REGIME_DISCOVERY_BENCHMARK=PASS")


if __name__ == "__main__":
    main()
