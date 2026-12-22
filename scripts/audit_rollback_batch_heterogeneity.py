"""Independent batch-heterogeneity audit for the frozen delayed-rollback rule."""
from __future__ import annotations
import argparse, hashlib, json, math, random
from pathlib import Path

BATCHES = {
    "batch_1": set(range(20261281, 20261297)),
    "batch_2": set(range(20261297, 20261313)),
}

def canonical_sha(payload):
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(raw).hexdigest()

def load_batch(root, expected, label):
    raw_matches = []
    for path in root.rglob("*.json"):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            continue
        records = payload.get("seeds")
        if isinstance(records, list):
            try:
                ids = {int(x["seed"]) for x in records}
            except (KeyError, TypeError, ValueError):
                continue
            if ids == expected and len(records) == len(expected):
                raw_matches.append((path, payload))
    if len(raw_matches) != 1:
        raise ValueError(f"{label}: expected exactly one raw file for the frozen seed set")
    raw_path, payload = raw_matches[0]
    rows = []
    seen = set()
    for item in payload["seeds"]:
        sid = int(item["seed"])
        observed = float(item["delayed_rollback"]["observed_update_255_validation_loss_delta"])
        loss = float(item["final_loss_delta_rollback_minus_keep"])
        accuracy = float(item["final_accuracy_delta_rollback_minus_keep"])
        if sid in seen or not all(math.isfinite(x) for x in (observed, loss, accuracy)):
            raise ValueError(f"{label}: duplicate or non-finite record for seed {sid}")
        seen.add(sid)
        trigger = observed > 0.0
        rows.append({
            "seed": sid, "triggered": trigger,
            "loss": loss if trigger else 0.0,
            "accuracy": accuracy if trigger else 0.0,
        })
    audit_matches = []
    for path in root.rglob("*.json"):
        if path == raw_path:
            continue
        try:
            candidate = json.loads(path.read_text(encoding="utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            continue
        if candidate.get("audit") == "independent_seed_level_paired_bootstrap":
            audit_matches.append(candidate)
    if len(audit_matches) != 1 or audit_matches[0].get("input_sha256_canonical_json") != canonical_sha(payload):
        raise ValueError(f"{label}: independent audit digest missing, duplicated, or mismatched")
    return sorted(rows, key=lambda x: x["seed"]), {
        "seed_count": len(rows),
        "triggered_seed_count": sum(x["triggered"] for x in rows),
        "raw_sha256_canonical_json": canonical_sha(payload),
        "independent_audit_digest_match": True,
        "rollback_exact_all": payload.get("rollback_exact_all"),
        "same_update_256_batch_all": payload.get("same_update_256_batch_all"),
    }

def mean(rows, key):
    return sum(row[key] for row in rows) / len(rows)

def quantile(sorted_values, p):
    return sorted_values[min(len(sorted_values)-1, max(0, int(p * (len(sorted_values)-1))))]

def analyze(batch1, batch2, resamples=10000, seed=20261222):
    if len(batch1) != 16 or len(batch2) != 16:
        raise ValueError("both frozen batches must contain exactly 16 seeds")
    if {x["seed"] for x in batch1} & {x["seed"] for x in batch2}:
        raise ValueError("batch seed sets overlap")
    rng = random.Random(seed)
    result = {"analysis": "independent_batch_effect_heterogeneity", "threshold": 0.0,
              "resamples": resamples, "batch_1_seed_count": len(batch1),
              "batch_2_seed_count": len(batch2), "seed_sets_disjoint": True}
    for metric in ("accuracy", "loss"):
        m1, m2 = mean(batch1, metric), mean(batch2, metric)
        observed = m2 - m1
        draws = []
        for _ in range(resamples):
            a = [batch1[rng.randrange(len(batch1))] for _ in batch1]
            b = [batch2[rng.randrange(len(batch2))] for _ in batch2]
            draws.append(mean(b, metric) - mean(a, metric))
        draws.sort()
        result[metric] = {
            "batch_1_mean_policy_minus_keep": m1,
            "batch_2_mean_policy_minus_keep": m2,
            "batch_2_minus_batch_1_effect": observed,
            "effect_difference_bootstrap_95_ci": [quantile(draws, .025), quantile(draws, .975)],
            "probability_batch_2_effect_exceeds_batch_1": sum(x > 0 for x in draws) / resamples,
            "probability_batch_1_effect_exceeds_batch_2": sum(x < 0 for x in draws) / resamples,
        }
    result["trigger_rate"] = {
        "batch_1": sum(x["triggered"] for x in batch1) / len(batch1),
        "batch_2": sum(x["triggered"] for x in batch2) / len(batch2),
    }
    result["claim_boundary"] = "Batch heterogeneity audit for two fixed 16-seed replications of a synthetic arithmetic task; not a general language-model or production-policy claim."
    return result

def load_and_analyze(batch1_dir, batch2_dir, output, resamples=10000):
    b1, meta1 = load_batch(Path(batch1_dir), BATCHES["batch_1"], "batch_1")
    b2, meta2 = load_batch(Path(batch2_dir), BATCHES["batch_2"], "batch_2")
    result = analyze(b1, b2, resamples)
    result["batch_inputs"] = {"batch_1": meta1, "batch_2": meta2}
    result["seed_ids_exact"] = ({x["seed"] for x in b1} == BATCHES["batch_1"] and
                                {x["seed"] for x in b2} == BATCHES["batch_2"])
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2, sort_keys=True) + chr(10), encoding="utf-8")
    print(json.dumps(result, indent=2, sort_keys=True))
    return result

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-1-dir", required=True)
    parser.add_argument("--batch-2-dir", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--resamples", type=int, default=10000)
    args = parser.parse_args()
    if args.resamples < 1000:
        raise ValueError("at least 1000 bootstrap resamples are required")
    load_and_analyze(args.batch_1_dir, args.batch_2_dir, args.output, args.resamples)

if __name__ == "__main__":
    main()
