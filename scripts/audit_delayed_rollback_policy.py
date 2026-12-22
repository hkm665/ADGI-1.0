"""Independent, strict audit of the frozen delayed-rollback policy on raw seed records."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from pathlib import Path


EXPECTED_SEEDS = list(range(20261281, 20261297))


def _mean(values):
    return sum(values) / len(values)


def _quantile(values, q):
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    lo = math.floor(position)
    hi = math.ceil(position)
    if lo == hi:
        return ordered[lo]
    return ordered[lo] * (hi - position) + ordered[hi] * (position - lo)


def audit(payload: dict, resamples: int = 10000, seed: int = 20261222) -> dict:
    if resamples < 1000:
        raise ValueError("at least 1000 bootstrap resamples are required")
    records = payload.get("seeds")
    if not isinstance(records, list):
        raise ValueError("input must contain a seeds list")
    by_seed = {}
    for item in records:
        sid = int(item["seed"])
        if sid in by_seed:
            raise ValueError(f"duplicate seed: {sid}")
        observed = float(item["delayed_rollback"]["observed_update_255_validation_loss_delta"])
        loss = float(item["final_loss_delta_rollback_minus_keep"])
        accuracy = float(item["final_accuracy_delta_rollback_minus_keep"])
        if not all(math.isfinite(x) for x in (observed, loss, accuracy)):
            raise ValueError(f"non-finite metric for seed {sid}")
        by_seed[sid] = (observed, loss, accuracy)
    actual = sorted(by_seed)
    if actual != EXPECTED_SEEDS:
        raise ValueError(f"expected exactly seeds {EXPECTED_SEEDS}, got {actual}")

    rows = []
    for sid in actual:
        observed, rollback_loss, rollback_accuracy = by_seed[sid]
        triggered = observed > 0.0
        rows.append({
            "seed": sid,
            "observed_update_255_validation_loss_delta": observed,
            "rollback_triggered": triggered,
            "rollback_minus_keep_final_loss": rollback_loss,
            "rollback_minus_keep_final_accuracy": rollback_accuracy,
            "selective_minus_always_keep_loss": rollback_loss if triggered else 0.0,
            "selective_minus_always_keep_accuracy": rollback_accuracy if triggered else 0.0,
        })

    n = len(rows)
    policy_loss = [r["selective_minus_always_keep_loss"] for r in rows]
    policy_accuracy = [r["selective_minus_always_keep_accuracy"] for r in rows]
    always_loss = [r["rollback_minus_keep_final_loss"] for r in rows]
    always_accuracy = [r["rollback_minus_keep_final_accuracy"] for r in rows]
    rng = random.Random(seed)
    boot_loss, boot_accuracy = [], []
    for _ in range(resamples):
        sample = [rng.randrange(n) for _ in range(n)]
        boot_loss.append(_mean([policy_loss[i] for i in sample]))
        boot_accuracy.append(_mean([policy_accuracy[i] for i in sample]))

    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return {
        "audit": "independent_seed_level_paired_bootstrap",
        "input_sha256_canonical_json": hashlib.sha256(canonical).hexdigest(),
        "expected_seed_ids": EXPECTED_SEEDS,
        "seed_count": n,
        "threshold": 0.0,
        "triggered_seed_ids": [r["seed"] for r in rows if r["rollback_triggered"]],
        "triggered_seed_count": sum(r["rollback_triggered"] for r in rows),
        "selective_minus_always_keep_mean_final_loss": _mean(policy_loss),
        "selective_minus_always_keep_mean_final_accuracy": _mean(policy_accuracy),
        "always_rollback_minus_always_keep_mean_final_loss": _mean(always_loss),
        "always_rollback_minus_always_keep_mean_final_accuracy": _mean(always_accuracy),
        "selective_loss_delta_bootstrap_95_ci": [_quantile(boot_loss, .025), _quantile(boot_loss, .975)],
        "selective_accuracy_delta_bootstrap_95_ci": [_quantile(boot_accuracy, .025), _quantile(boot_accuracy, .975)],
        "probability_selective_improves_loss": sum(x < 0 for x in boot_loss) / resamples,
        "probability_selective_improves_accuracy": sum(x > 0 for x in boot_accuracy) / resamples,
        "per_seed": rows,
        "claim_boundary": "Synthetic arithmetic task and this fixed 16-seed batch only; not a production training policy.",
    }


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--resamples", type=int, default=10000)
    args = parser.parse_args(argv)
    result = audit(json.loads(Path(args.input).read_text(encoding="utf-8")), args.resamples)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "per_seed"}, indent=2, sort_keys=True))


if __name__ == "__main__":
    raise SystemExit(main())
