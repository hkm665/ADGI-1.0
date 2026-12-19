"""Targeted per-query diagnostic for the PR261 full-address mismatch residual."""

from __future__ import annotations

import collections
import json
import random
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import context_factorized_disjoint_namespace_native_kv as base
import context_pr261_balanced_injective_kv_control as experiment


def main():
    seed = 42424
    steps = 600
    programs_per_seed = 96
    torch.set_num_threads(1)
    schedule, schedule_sha = base.build_schedule(seed, steps)
    program_rng = random.Random(seed * 1009 + experiment.DEPTH * 97)
    code_rng_seed = seed * 1_000_003 + 91_117
    raw_programs = [
        base.make_program(program_rng, experiment.DEPTH, base.HELDOUT_IDS)
        for _ in range(programs_per_seed)
    ]
    mismatch_seed = seed + experiment.DEPTH
    mismatch_map = experiment._build_mismatch_address_map(mismatch_seed)
    modes = []

    for mode in experiment.MODES:
        torch.set_grad_enabled(True)
        (model, reader), training = base.train_one(seed, schedule, mode)
        torch.set_grad_enabled(False)
        model.eval()
        reader.eval()
        code_rng = random.Random(code_rng_seed)
        programs = [experiment._injective_codebook(p, code_rng) for p in raw_programs]
        rows = []
        for condition, mismatch in (("clean", False), ("query_side_only", True)):
            condition_rows = []
            for index, program in enumerate(programs):
                query_id = int(program["query_variable"])
                lhs_ids = [int(row[0]) for row in program["records"]]
                rhs_ids = [int(row[2]) for row in program["records"]]
                query = experiment._encode_side(
                    model, [query_id], "query",
                    mismatch_seed=mismatch_seed if mismatch else None,
                )
                keys = experiment._encode_side(model, lhs_ids, "record").unsqueeze(0)
                rhs = torch.tensor([rhs_ids], dtype=torch.long)
                _, weights = reader(
                    query, keys, rhs,
                    torch.ones((1, len(lhs_ids)), dtype=torch.bool),
                )
                weight_values = [float(x) for x in weights[0].detach().cpu().tolist()]
                gold_index = lhs_ids.index(query_id)
                ranked = sorted(
                    range(len(lhs_ids)),
                    key=lambda i: (-weight_values[i], lhs_ids[i]),
                )
                top_indices = ranked[:3]
                row = {
                    "program_index": index,
                    "query_lhs": query_id,
                    "original_pair": list(base._factor_pair(query_id)),
                    "mapped_query_pair": list(mismatch_map[query_id]) if mismatch else None,
                    "target_rhs": int(program["target"]),
                    "gold_lhs_rank": ranked.index(gold_index) + 1,
                    "gold_lhs_attention": weight_values[gold_index],
                    "top1_lhs": lhs_ids[top_indices[0]],
                    "top1_attention": weight_values[top_indices[0]],
                    "top3": [
                        {"lhs": lhs_ids[i], "attention": weight_values[i]}
                        for i in top_indices
                    ],
                    "top1_is_gold": lhs_ids[top_indices[0]] == query_id,
                }
                condition_rows.append(row)
            grouped = collections.defaultdict(list)
            for row in condition_rows:
                grouped[row["query_lhs"]].append(row)
            summary = {
                "condition": condition,
                "program_count": len(condition_rows),
                "top1_gold_rate": sum(r["top1_is_gold"] for r in condition_rows) / len(condition_rows),
                "per_query": {
                    str(q): {
                        "count": len(group),
                        "top1_gold_hits": sum(r["top1_is_gold"] for r in group),
                        "mean_gold_attention": sum(r["gold_lhs_attention"] for r in group) / len(group),
                        "mean_gold_rank": sum(r["gold_lhs_rank"] for r in group) / len(group),
                        "original_pair": group[0]["original_pair"],
                        "mapped_query_pair": group[0]["mapped_query_pair"],
                    }
                    for q, group in sorted(grouped.items())
                },
                "rows": condition_rows,
            }
            rows.append(summary)
        modes.append({
            "mode": mode,
            "training": training,
            "conditions": rows,
        })

    result = {
        "diagnostic": "pr261_full_address_query_alias_diagnostic_v1",
        "seed": seed,
        "training_steps": steps,
        "programs_per_seed": programs_per_seed,
        "schedule_sha256": schedule_sha,
        "mismatch_seed": mismatch_seed,
        "mismatch_mapping": {
            str(symbol): {
                "original_pair": list(base._factor_pair(symbol)),
                "mapped_pair": list(pair),
            }
            for symbol, pair in sorted(mismatch_map.items())
        },
        "modes": modes,
        "scope": "targeted representation diagnostic; not an acceptance experiment",
    }
    out = ROOT / "artifacts" / "pr261_address_alias_diagnostic.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({
        "diagnostic": result["diagnostic"],
        "seed": seed,
        "summary": [
            {
                "mode": mode["mode"],
                "clean_top1": mode["conditions"][0]["top1_gold_rate"],
                "query_side_negative_top1": mode["conditions"][1]["top1_gold_rate"],
            }
            for mode in modes
        ],
        "artifact": str(out.relative_to(ROOT)),
    }, indent=2))


if __name__ == "__main__":
    main()
