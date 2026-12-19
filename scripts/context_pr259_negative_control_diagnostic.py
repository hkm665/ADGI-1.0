"""Per-example audit for the PR259 one-sided mismatch negative-control baseline.

This diagnostic deliberately reruns only the preregistered failing seed/depth/mode.
It does not change PR259's thresholds or acceptance result.
"""
from __future__ import annotations

import argparse
import collections
import json
import random
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = REPO_ROOT / "scripts"
# Direct script execution places scripts/, not the repository root, on sys.path.
# The imported base module depends on the top-level adgi package.
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(SCRIPT_DIR))

import context_factorized_disjoint_namespace_native_kv as base
from context_native_kv_hard_decoy_address_audit import _encode_side


def _mode(values):
    counts = collections.Counter(int(x) for x in values)
    return min(counts, key=lambda x: (-counts[x], x))


@torch.no_grad()
def _diagnose(model, reader, programs, *, mismatch_side, mismatch_seed):
    rows = []
    for index, program in enumerate(programs):
        query_id = int(program["query_variable"])
        lhs_ids = [int(row[0]) for row in program["records"]]
        rhs_ids = [int(row[2]) for row in program["records"]]
        query = _encode_side(
            model, [query_id], "query",
            mismatch_seed=mismatch_seed if mismatch_side == "query" else None,
        )
        keys = _encode_side(
            model, lhs_ids, "record",
            mismatch_seed=mismatch_seed if mismatch_side == "record" else None,
        ).unsqueeze(0)
        rhs = torch.tensor([rhs_ids], dtype=torch.long)
        logits, weights = reader(query, keys, rhs, torch.ones((1, len(lhs_ids)), dtype=torch.bool))
        values = torch.topk(logits[0], k=2).values
        top_index = int(weights.argmax(dim=-1).item())
        prediction = int(logits.argmax(dim=-1).item())
        rows.append({
            "index": index,
            "query": query_id,
            "target": int(program["target"]),
            "prediction": prediction,
            "correct": prediction == int(program["target"]),
            "top1_lhs": lhs_ids[top_index],
            "top1_rhs": rhs_ids[top_index],
            "top1_lhs_is_gold": lhs_ids[top_index] == query_id,
            "rhs_mode": _mode(rhs_ids),
            "rhs_mode_correct": _mode(rhs_ids) == int(program["target"]),
            "target_rhs_count": rhs_ids.count(int(program["target"])),
            "attention_margin": float((values[0] - values[1]).item()),
            "records": [{"lhs": l, "rhs": r} for l, r in zip(lhs_ids, rhs_ids)],
        })
    return rows


def run():
    seed, depth, steps, count = 65537, 1, 600, 96
    torch.set_num_threads(1)
    schedule, schedule_sha = base.build_schedule(seed, steps)
    (model, reader), training = base.train_one(seed, schedule, "shared_learnable")
    model.eval()
    reader.eval()
    rng = random.Random(seed * 1009 + depth * 97)
    programs = [
        base.make_program(rng, depth, base.HELDOUT_IDS)
        for _ in range(count)
    ]
    paired = base.paired_order_programs(programs, seed * 31 + depth)
    controls = {}
    for side in ("query", "record"):
        rows = _diagnose(
            model, reader, paired, mismatch_side=side, mismatch_seed=seed + depth
        )
        controls[side + "_side_only"] = {
            "accuracy": sum(row["correct"] for row in rows) / len(rows),
            "top1_lhs_accuracy": sum(row["top1_lhs_is_gold"] for row in rows) / len(rows),
            "rhs_mode_baseline_accuracy": sum(row["rhs_mode_correct"] for row in rows) / len(rows),
            "rows": rows,
        }
    target_counts = collections.Counter(int(p["target"]) for p in programs)
    query_target = collections.defaultdict(collections.Counter)
    for p in programs:
        query_target[int(p["query_variable"])][int(p["target"])] += 1
    query_mode_hits = sum(max(counts.values()) for counts in query_target.values())
    rhs_mode_hits = sum(
        _mode([int(record[2]) for record in p["records"]]) == int(p["target"])
        for p in programs
    )
    return {
        "experiment": "pr259_one_sided_negative_control_per_example_diagnostic",
        "scope": "single failing cell only; diagnostic, not a replacement acceptance run",
        "seed": seed,
        "depth": depth,
        "mode": "shared_learnable",
        "program_count": count,
        "paired_count": len(paired),
        "training": {**training, "schedule_sha256": schedule_sha},
        "baselines": {
            "global_target_mode_accuracy": max(target_counts.values()) / count,
            "query_conditioned_target_mode_accuracy": query_mode_hits / count,
            "per_program_rhs_mode_accuracy": rhs_mode_hits / count,
            "target_counts": dict(target_counts),
        },
        "controls": controls,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="artifacts/pr259_negative_control_diagnostic.json")
    args = parser.parse_args()
    result = run()
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "controls"}, indent=2))


if __name__ == "__main__":
    main()
