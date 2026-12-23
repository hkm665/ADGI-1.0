"""Compare first differing named module boundary across XOR runner replicas."""
from __future__ import annotations
import argparse, json, math
from pathlib import Path


def _numeric_delta(left, right, field):
    if field not in left or field not in right:
        raise ValueError(f"missing required numeric diagnostic: {field}")
    try:
        a, b = float(left[field]), float(right[field])
    except (TypeError, ValueError):
        return {"comparable": False, "reason": "non_numeric",
                "left_value": repr(left[field]), "right_value": repr(right[field])}
    if not math.isfinite(a) or not math.isfinite(b):
        return {"comparable": False, "reason": "non_finite",
                "left_value": repr(a), "right_value": repr(b)}
    absolute = abs(a - b)
    scale = max(abs(a), abs(b))
    relative = absolute / scale if scale else 0.0
    return {"comparable": True, "left_value": a, "right_value": b,
            "exact": a == b, "absolute_delta": absolute,
            "relative_delta": relative}


def compare_payloads(payloads):
    names = sorted(payloads)
    if len(names) < 2: raise ValueError("at least two replicas are required")
    expected = sorted(int(x) for x in payloads[names[0]]["seed_ids"])
    rows = {}
    for name in names:
        p = payloads[name]
        if sorted(int(x) for x in p["seed_ids"]) != expected: raise ValueError("replicas must use identical seed IDs")
        if not p["summary"]["within_runner_exact_all"]: raise ValueError(f"{name}: within-runner exactness failed")
        rows[name] = {int(x["seed"]): x for x in p["per_seed"]}
        if sorted(rows[name]) != expected: raise ValueError(f"{name}: per-seed rows do not match seed_ids")
    pairs = []
    for i, left in enumerate(names):
        for right in names[i+1:]:
            counts, per_seed = {}, {}
            for seed in expected:
                a, b = rows[left][seed]["repeat_1"], rows[right][seed]["repeat_1"]
                gradient = _numeric_delta(a, b, "gradient_norm_pre_clip")
                update = _numeric_delta(a, b, "parameter_update_l2")
                if a["initial"] != b["initial"]:
                    stage = "initial_checkpoint_or_batch"
                else:
                    ta, tb = a["module_trace"], b["module_trace"]
                    stage = "module_trace_length" if len(ta) != len(tb) else None
                    if stage is None:
                        for index, (x, y) in enumerate(zip(ta, tb)):
                            if (x["module"], x["module_type"]) != (y["module"], y["module_type"]):
                                stage = f"module_order.{index}"; break
                            if x["input_sha256"] != y["input_sha256"]:
                                stage = f"{x['module']}.input"; break
                            if x["output_sha256"] != y["output_sha256"]:
                                stage = f"{x['module']}.output"; break
                    if stage is None and a["loss_hex"] != b["loss_hex"]: stage = "loss"
                    if stage is None and not gradient.get("exact", False): stage = "gradient_norm_pre_clip"
                    if stage is None and not update.get("exact", False): stage = "parameter_update_l2"
                    if stage is None and a["model_after_sha256"] != b["model_after_sha256"]: stage = "model_after_update"
                    if stage is None and a["optimizer_after_sha256"] != b["optimizer_after_sha256"]: stage = "optimizer_after_update"
                if stage is not None: counts[stage] = counts.get(stage, 0) + 1
                per_seed[str(seed)] = {"first_mismatch_stage": stage, "exact": stage is None,
                    "gradient_norm_pre_clip": gradient, "parameter_update_l2": update}
            pairs.append({"replica_a": left, "replica_b": right, "seed_count": len(expected),
                "mismatch_seed_count": sum(not x["exact"] for x in per_seed.values()),
                "first_mismatch_stage_counts": counts, "per_seed": per_seed})
    return {"experiment": "XOR module-boundary pairwise numerical forensics", "seed_ids": expected,
        "replica_count": len(names), "replicas": {n: payloads[n]["environment"] for n in names},
        "pairwise": pairs,
        "claim_boundary": "The earliest mismatch is the first captured module boundary or recorded scalar diagnostic that differs. Scalar deltas quantify gradient and update magnitudes; functional operations inside a module remain unresolved."}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replica-dir", required=True); parser.add_argument("--output", required=True)
    args = parser.parse_args(argv); payloads = {}
    for path in sorted(Path(args.replica_dir).glob("adgi-xor-module-forensics-*/module_*.json")):
        name = path.parent.name.removeprefix("adgi-xor-module-forensics-")
        payloads[name] = json.loads(path.read_text(encoding="utf-8"))
    result = compare_payloads(payloads)
    out = Path(args.output); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, sort_keys=True) + chr(10), encoding="utf-8")
    print(json.dumps({"replica_count": result["replica_count"], "pair_count": len(result["pairwise"]),
        "mismatch_counts": [p["first_mismatch_stage_counts"] for p in result["pairwise"]]}, sort_keys=True))
    return 0


if __name__ == "__main__": raise SystemExit(main())
