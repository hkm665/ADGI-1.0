"""Compare first-update numerical traces across XOR CI replicas."""
from __future__ import annotations
import argparse, json
from pathlib import Path

STAGES = [
    "initial.model_sha256",
    "initial.optimizer_sha256",
    "initial.rng_sha256",
    "batch_sha256",
]

def _get(row, path):
    value = row
    for part in path.split("."):
        value = value[part]
    return value

def _ordered_forward_tensor_keys(keys):
    """Return forward stages in execution order, not alphabetical order."""
    def order(key):
        if key == "embedding":
            return (0, 0, key)
        if key.startswith("layer_") and key[6:].isdigit():
            return (1, int(key[6:]), key)
        if key == "final_norm":
            return (2, 0, key)
        if key == "lm_head_logits":
            return (3, 0, key)
        return (4, 0, key)
    return sorted(keys, key=order)

def _summary_metric_deltas(left, right):
    metrics = ("min", "max", "mean", "rms", "l2")
    deltas = {}
    for metric in metrics:
        a, b = left.get(metric), right.get(metric)
        if a is None or b is None:
            deltas[metric] = None if a == b else "nonfinite-mismatch"
        else:
            deltas[metric] = abs(float(a) - float(b))
    finite = [value for value in deltas.values() if isinstance(value, (int, float))]
    deltas["max_abs_summary_metric_delta"] = max(finite) if finite else None
    deltas["nonfinite_count_delta"] = int(left.get("nonfinite_count", 0)) - int(right.get("nonfinite_count", 0))
    return deltas


def _numeric_summary_comparison(a, b):
    """Compare summary magnitudes for every recorded forward and parameter-gradient tensor."""
    first = a["first_update"]
    second = b["first_update"]
    output = {"forward": {}, "backward": {}, "parameter_gradients": {}}
    for category, field in (
        ("forward", "forward_tensor_numeric_summaries"),
        ("backward", "backward_tensor_numeric_summaries"),
        ("parameter_gradients", "gradient_parameter_numeric_summaries"),
    ):
        left_map = first.get(field, {})
        right_map = second.get(field, {})
        for key in sorted(set(left_map) | set(right_map)):
            if key not in left_map or key not in right_map:
                output[category][key] = {"status": "missing-on-one-replica"}
            else:
                output[category][key] = {
                    "status": "compared",
                    "deltas": _summary_metric_deltas(left_map[key], right_map[key]),
                }
    return output


def _sampled_gradient_differences(a, b):
    """Compare fixed sampled gradient elements without storing full tensors."""
    left = a["first_update"].get("gradient_parameter_samples", {})
    right = b["first_update"].get("gradient_parameter_samples", {})
    output = {}
    for name in sorted(set(left) | set(right)):
        if name not in left or name not in right:
            output[name] = {"status": "missing-on-one-replica"}
            continue
        x, y = left[name], right[name]
        if x.get("indices") != y.get("indices") or x.get("numel") != y.get("numel"):
            output[name] = {"status": "sample-layout-mismatch"}
            continue
        differences = []
        for index, hx, hy in zip(x["indices"], x["values_hex"], y["values_hex"]):
            vx, vy = float.fromhex(hx), float.fromhex(hy)
            if vx != vy:
                differences.append({"index": index, "left_hex": hx, "right_hex": hy,
                                    "abs_delta": abs(vx - vy)})
        if differences:
            output[name] = {
                "status": "sampled-values-differ",
                "different_sample_count": len(differences),
                "sample_count": len(x["indices"]),
                "max_sampled_abs_delta": max(item["abs_delta"] for item in differences),
                "first_differences": differences[:8],
            }
    return output


def _first_parameter_update_mismatch(a, b):
    """Return the earliest named parameter/Adam-state mismatch after clipping."""
    first = a["first_update"]
    second = b["first_update"]
    left = first.get("parameter_update_by_parameter", {})
    right = second.get("parameter_update_by_parameter", {})
    for name in sorted(set(left) | set(right)):
        if name not in left or name not in right:
            return f"first_update.parameter_update_by_parameter.{name}.missing"
        for field in ("delta_sha256", "after_sha256", "before_sha256"):
            if left[name].get(field) != right[name].get(field):
                return f"first_update.parameter_update_by_parameter.{name}.{field}"
    left_state = first.get("optimizer_state_by_parameter", {})
    right_state = second.get("optimizer_state_by_parameter", {})
    for name in sorted(set(left_state) | set(right_state)):
        if name not in left_state or name not in right_state:
            return f"first_update.optimizer_state_by_parameter.{name}.missing"
        for slot in sorted(set(left_state[name]) | set(right_state[name])):
            if left_state[name].get(slot) != right_state[name].get(slot):
                return f"first_update.optimizer_state_by_parameter.{name}.{slot}"
    return None


def compare_payloads(payloads):
    names = sorted(payloads)
    if len(names) < 2:
        raise ValueError("at least two forensic replicas are required")
    seed_sets = {n: sorted(int(x) for x in payloads[n]["seed_ids"]) for n in names}
    expected = seed_sets[names[0]]
    if any(seed_sets[n] != expected for n in names[1:]):
        raise ValueError("all forensic replicas must use identical seed IDs")
    rows = {}
    for name in names:
        rows[name] = {int(x["seed"]): x for x in payloads[name]["per_seed"]}
        if sorted(rows[name]) != expected:
            raise ValueError(f"{name}: seed IDs do not match per_seed rows")
        if not payloads[name]["summary"]["within_runner_exact_all"]:
            raise ValueError(f"{name}: within-runner repeatability failed")
    pairs = []
    for i, left in enumerate(names):
        for right in names[i+1:]:
            first_stage_counts = {}
            mismatch_seed_count = 0
            numeric_summary_deltas = {}
            sampled_gradient_differences = {}
            for seed in expected:
                a = rows[left][seed]["repeat_1"]
                b = rows[right][seed]["repeat_1"]
                numeric_summary_deltas[str(seed)] = _numeric_summary_comparison(a, b)
                sampled_gradient_differences[str(seed)] = _sampled_gradient_differences(a, b)
                stage = next((s for s in STAGES if _get(a, s) != _get(b, s)), None)
                if stage is None:
                    forward_keys = set(a["first_update"].get("forward_tensor_sha256", {})) | set(b["first_update"].get("forward_tensor_sha256", {}))
                    for key in _ordered_forward_tensor_keys(forward_keys):
                        if a["first_update"].get("forward_tensor_sha256", {}).get(key) != b["first_update"].get("forward_tensor_sha256", {}).get(key):
                            stage = f"first_update.forward_tensor_sha256.{key}"
                            break
                if stage is None and a["first_update"].get("loss_hex") != b["first_update"].get("loss_hex"):
                    stage = "first_update.loss_hex"
                if stage is None:
                    backward_keys = set(a["first_update"].get("backward_tensor_sha256", {})) | set(b["first_update"].get("backward_tensor_sha256", {}))
                    for key in _ordered_forward_tensor_keys(backward_keys):
                        if a["first_update"].get("backward_tensor_sha256", {}).get(key) != b["first_update"].get("backward_tensor_sha256", {}).get(key):
                            stage = f"first_update.backward_tensor_sha256.{key}"
                            break
                if stage is None:
                    for key in sorted(set(a["first_update"].get("gradient_parameter_sha256", {})) |
                                      set(b["first_update"].get("gradient_parameter_sha256", {}))):
                        if a["first_update"].get("gradient_parameter_sha256", {}).get(key) != b["first_update"].get("gradient_parameter_sha256", {}).get(key):
                            stage = f"first_update.gradient_parameter_sha256.{key}"
                            break
                if stage is None:
                    for path in (
                        "first_update.gradient_preclip_sha256",
                        "first_update.gradient_norm_preclip_hex",
                        "first_update.gradient_postclip_sha256",
                    ):
                        if _get(a, path) != _get(b, path):
                            stage = path
                            break
                if stage is None:
                    stage = _first_parameter_update_mismatch(a, b)
                if stage is None:
                    for path in (
                        "first_update.gradient_preclip_sha256",
                        "first_update.gradient_norm_preclip_hex",
                        "first_update.gradient_postclip_sha256",
                        "first_update.parameter_update_l2_hex",
                        "first_update.model_after_sha256",
                        "first_update.optimizer_after_sha256",
                    ):
                        if _get(a, path) != _get(b, path):
                            stage = path
                            break
                if stage is not None:
                    mismatch_seed_count += 1
                    first_stage_counts[stage] = first_stage_counts.get(stage, 0) + 1
            pairs.append({
                "replica_a": left,
                "replica_b": right,
                "seed_count": len(expected),
                "mismatch_seed_count": mismatch_seed_count,
                "first_mismatch_stage_counts": first_stage_counts,
                "numeric_summary_deltas_by_seed": numeric_summary_deltas,
                "sampled_gradient_differences_by_seed": sampled_gradient_differences,
                "all_first_updates_exact": mismatch_seed_count == 0,
            })
    return {
        "experiment": "pairwise first-update XOR numerical forensics",
        "seed_ids": expected,
        "replica_count": len(names),
        "replicas": {n: payloads[n]["environment"] for n in names},
        "pairwise": pairs,
        "summary": {
            "pair_count": len(pairs),
            "all_pairs_exact": all(x["all_first_updates_exact"] for x in pairs),
        },
        "claim_boundary": "The first unequal recorded stage localizes divergence in this instrumented run; it does not prove a specific CPU, library, or kernel caused it.",
    }

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replica-dir", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    payloads = {}
    for path in sorted(Path(args.replica_dir).glob("adgi-xor-first-update-forensics-*/forensics_*.json")):
        name = path.parent.name.removeprefix("adgi-xor-first-update-forensics-")
        payloads[name] = json.loads(path.read_text(encoding="utf-8"))
    result = compare_payloads(payloads)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print("REANALYSIS_SUMMARY=" + json.dumps(result["summary"], sort_keys=True))
    print("REPLICA_ENVIRONMENTS=" + json.dumps(result["replicas"], sort_keys=True))
    for pair in result["pairwise"]:
        print("PAIRWISE_FIRST_MISMATCH=" + json.dumps(pair, sort_keys=True))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
