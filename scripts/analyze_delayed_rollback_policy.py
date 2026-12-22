"""Evaluate a predeclared immediate-validation-loss trigger on independent rollback seeds."""
from __future__ import annotations
import argparse, json, random
from pathlib import Path


def analyze(payload: dict, resamples: int = 10000, seed: int = 20261222) -> dict:
    rows = []
    for item in payload["seeds"]:
        observed = float(item["delayed_rollback"]["observed_update_255_validation_loss_delta"])
        loss_effect = float(item["final_loss_delta_rollback_minus_keep"])
        accuracy_effect = float(item["final_accuracy_delta_rollback_minus_keep"])
        trigger = observed > 0.0
        rows.append({
            "seed": int(item["seed"]),
            "observed_update_255_validation_loss_delta": observed,
            "rollback_triggered": trigger,
            "rollback_minus_keep_final_loss": loss_effect,
            "rollback_minus_keep_final_accuracy": accuracy_effect,
            "policy_final_loss_delta_vs_always_keep": loss_effect if trigger else 0.0,
            "policy_final_accuracy_delta_vs_always_keep": accuracy_effect if trigger else 0.0,
        })
    n = len(rows)
    if n < 2:
        raise ValueError("at least two independent seeds are required")
    if resamples < 1:
        raise ValueError("resamples must be positive")
    triggered = [r for r in rows if r["rollback_triggered"]]
    policy_loss = [r["policy_final_loss_delta_vs_always_keep"] for r in rows]
    policy_acc = [r["policy_final_accuracy_delta_vs_always_keep"] for r in rows]
    always_loss = [r["rollback_minus_keep_final_loss"] for r in rows]
    always_acc = [r["rollback_minus_keep_final_accuracy"] for r in rows]
    rng = random.Random(seed)
    boot_loss, boot_acc = [], []
    for _ in range(resamples):
        sample = [rows[rng.randrange(n)] for _ in range(n)]
        boot_loss.append(sum(x["policy_final_loss_delta_vs_always_keep"] for x in sample) / n)
        boot_acc.append(sum(x["policy_final_accuracy_delta_vs_always_keep"] for x in sample) / n)
    def interval(values):
        values = sorted(values)
        return [values[int(0.025 * (len(values)-1))], values[int(0.975 * (len(values)-1))]]
    mean_policy_loss = sum(policy_loss) / n
    mean_policy_acc = sum(policy_acc) / n
    return {
        "experiment": "independent replication of trigger: rollback update 255 iff its immediate validation loss delta is positive",
        "seed_count": n,
        "trigger_threshold": 0.0,
        "bootstrap_resamples": resamples,
        "bootstrap_seed": seed,
        "triggered_seed_count": len(triggered),
        "triggered_seed_ids": [x["seed"] for x in triggered],
        "triggered_loss_better_count": sum(x["rollback_minus_keep_final_loss"] < 0 for x in triggered),
        "triggered_accuracy_better_count": sum(x["rollback_minus_keep_final_accuracy"] > 0 for x in triggered),
        "triggered_mean_final_loss_delta_rollback_minus_keep": (
            sum(x["rollback_minus_keep_final_loss"] for x in triggered) / len(triggered) if triggered else None
        ),
        "triggered_mean_final_accuracy_delta_rollback_minus_keep": (
            sum(x["rollback_minus_keep_final_accuracy"] for x in triggered) / len(triggered) if triggered else None
        ),
        "mean_policy_final_loss_delta_vs_always_keep": mean_policy_loss,
        "mean_policy_final_accuracy_delta_vs_always_keep": mean_policy_acc,
        "mean_always_rollback_final_loss_delta_vs_keep": sum(always_loss) / n,
        "mean_always_rollback_final_accuracy_delta_vs_keep": sum(always_acc) / n,
        "policy_loss_gain_bootstrap_95_interval": [-x for x in reversed(interval(boot_loss))],
        "policy_accuracy_gain_bootstrap_95_interval": interval(boot_acc),
        "bootstrap_probability_policy_improves_loss": sum(x < 0 for x in boot_loss) / resamples,
        "bootstrap_probability_policy_improves_accuracy": sum(x > 0 for x in boot_acc) / resamples,
        "per_seed": rows,
        "claim_boundary": "Synthetic arithmetic task only. The zero threshold is fixed before this independent seed batch; no general language-model or production rollback claim.",
    }


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--resamples", type=int, default=10000)
    args = parser.parse_args(argv)
    result = analyze(json.loads(Path(args.input).read_text(encoding="utf-8")), args.resamples)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({k:v for k,v in result.items() if k != "per_seed"}, indent=2, sort_keys=True))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
