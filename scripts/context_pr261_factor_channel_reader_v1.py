"""Factor-channel address reader prototype for PR261 alias diagnosis."""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import context_factorized_disjoint_namespace_native_kv as base
import context_pr261_balanced_injective_kv_control as experiment


def encode_factor_pairs(model, pairs, side):
    if side not in {"query", "record"}:
        raise ValueError("side must be query or record")
    role = base.QUERY_ROLE_ID if side == "query" else base.RECORD_ROLE_ID
    a_base = base.QUERY_A_BASE if side == "query" else base.RECORD_A_BASE
    b_base = base.QUERY_B_BASE if side == "query" else base.RECORD_B_BASE
    prompts = torch.tensor(
        [[base.BOS_ID, role, a_base + int(a), b_base + int(b), base.SEP_ID]
         for a, b in pairs],
        dtype=torch.long,
    )
    hidden = model.forward_layer_range(
        model.token_embedding(prompts), layer_start=0, layer_end=1
    )["hidden_states"]
    return hidden[:, 2, :], hidden[:, 3, :]


class FactorChannelReader(nn.Module):
    def __init__(self, d_model, mode):
        super().__init__()
        self.mode = mode
        self.log_temperature = nn.Parameter(torch.tensor(2.5), requires_grad=False)
        self.a_projection = nn.Linear(d_model, d_model, bias=False)
        self.b_projection = nn.Linear(d_model, d_model, bias=False)
        nn.init.eye_(self.a_projection.weight)
        nn.init.eye_(self.b_projection.weight)
        if mode == "factor_channel_fixed":
            self.a_projection.weight.requires_grad_(False)
            self.b_projection.weight.requires_grad_(False)
        elif mode != "factor_channel_shared_learnable":
            raise ValueError(f"unknown factor-channel mode: {mode}")

    def forward(self, query_a, query_b, keys_a, keys_b, rhs_ids, record_mask):
        qa = F.normalize(self.a_projection(query_a), dim=-1)
        ka = F.normalize(self.a_projection(keys_a), dim=-1)
        qb = F.normalize(self.b_projection(query_b), dim=-1)
        kb = F.normalize(self.b_projection(keys_b), dim=-1)
        score_a = torch.einsum("bd,brd->br", qa, ka)
        score_b = torch.einsum("bd,brd->br", qb, kb)
        scores = (score_a + score_b) * 0.5
        scores = scores * self.log_temperature.exp().clamp(max=100)
        scores = scores.masked_fill(
            ~record_mask.bool(), torch.finfo(scores.dtype).min
        )
        weights = torch.softmax(scores, dim=-1)
        distribution = torch.zeros(
            (weights.shape[0], base.VOCAB_SIZE),
            dtype=weights.dtype,
            device=weights.device,
        )
        distribution.scatter_add_(1, rhs_ids, weights)
        return distribution.clamp_min(1e-12).log(), weights


def train(seed, schedule, mode):
    torch.manual_seed(seed)
    model = base.build_factorized_model(seed)
    reader = FactorChannelReader(model.config.d_model, mode)
    trainable = [
        p for p in list(model.parameters()) + list(reader.parameters())
        if p.requires_grad
    ]
    optimizer = torch.optim.AdamW(trainable, lr=0.004, weight_decay=0.0)
    losses = []
    for batch in schedule:
        model.train()
        reader.train()
        optimizer.zero_grad(set_to_none=True)
        lhs_ids, rhs_ids, mask = base._record_batch(batch)
        batch_size, record_count = lhs_ids.shape
        record_pairs = [base._factor_pair(x) for x in lhs_ids.reshape(-1).tolist()]
        key_a, key_b = encode_factor_pairs(model, record_pairs, "record")
        key_a = key_a.reshape(batch_size, record_count, -1)
        key_b = key_b.reshape(batch_size, record_count, -1)
        hop_losses = []
        for hop in range(max(len(p["path"]) for p in batch)):
            active_indices = [
                i for i, program in enumerate(batch)
                if len(program["path"]) > hop
            ]
            active = [batch[i] for i in active_indices]
            query_ids = [int(p["path"][hop]) for p in active]
            next_ids = [
                int(p["path"][hop + 1])
                if hop + 1 < len(p["path"]) else int(p["target"])
                for p in active
            ]
            query_pairs = [base._factor_pair(x) for x in query_ids]
            query_a, query_b = encode_factor_pairs(model, query_pairs, "query")
            logits, _ = reader(
                query_a, query_b,
                key_a[active_indices], key_b[active_indices],
                rhs_ids[active_indices], mask[active_indices],
            )
            targets = torch.tensor(next_ids, dtype=torch.long)
            hop_losses.append(F.nll_loss(F.log_softmax(logits, dim=-1), targets))
        loss = torch.stack(hop_losses).mean()
        if not torch.isfinite(loss):
            raise RuntimeError("non-finite factor-channel task loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        optimizer.step()
        losses.append(float(loss.detach()))
    model.eval()
    reader.eval()
    return (model, reader), {
        "mode": mode,
        "seed": seed,
        "steps": len(schedule),
        "task_loss_first_20": sum(losses[:20]) / min(20, len(losses)),
        "task_loss_last_20": sum(losses[-20:]) / min(20, len(losses)),
        "trainable_parameter_count": sum(p.numel() for p in trainable),
    }


@torch.no_grad()
def evaluate(model, reader, programs, mismatch_side, mismatch_map):
    rows = []
    for program in programs:
        query_id = int(program["query_variable"])
        lhs_ids = [int(row[0]) for row in program["records"]]
        rhs_ids = torch.tensor([[int(row[2]) for row in program["records"]]], dtype=torch.long)
        query_pair = (
            mismatch_map[query_id]
            if mismatch_side == "query" else base._factor_pair(query_id)
        )
        key_pairs = [
            mismatch_map[lhs] if mismatch_side == "record" else base._factor_pair(lhs)
            for lhs in lhs_ids
        ]
        query_a, query_b = encode_factor_pairs(model, [query_pair], "query")
        key_a, key_b = encode_factor_pairs(model, key_pairs, "record")
        logits, weights = reader(
            query_a, query_b, key_a.unsqueeze(0), key_b.unsqueeze(0),
            rhs_ids, torch.ones_like(rhs_ids, dtype=torch.bool),
        )
        top_index = int(weights.argmax(dim=-1).item())
        prediction = int(logits.argmax(dim=-1).item())
        rows.append({
            "correct": prediction == int(program["target"]),
            "prediction": prediction,
            "gold": int(program["target"]),
            "query": query_id,
            "top1_lhs": lhs_ids[top_index],
            "top1_lhs_is_gold": lhs_ids[top_index] == query_id,
            "top1_attention": float(weights[0, top_index]),
            "rhs_mode_correct": experiment._mode(
                [int(row[2]) for row in program["records"]]
            ) == int(program["target"]),
        })
    return rows


def run(seed=42424, steps=600, programs_per_seed=96):
    torch.set_num_threads(1)
    schedule, schedule_sha = base.build_schedule(seed, steps)
    program_rng = random.Random(seed * 1009 + experiment.DEPTH * 97)
    code_rng_seed = seed * 1_000_003 + 91_117
    raw_programs = [
        base.make_program(program_rng, experiment.DEPTH, base.HELDOUT_IDS)
        for _ in range(programs_per_seed)
    ]
    mismatch_map = experiment._build_mismatch_address_map(seed + experiment.DEPTH)
    modes = []
    for mode in ("factor_channel_fixed", "factor_channel_shared_learnable"):
        (model, reader), training = train(seed, schedule, mode)
        code_rng = random.Random(code_rng_seed)
        programs = [experiment._injective_codebook(p, code_rng) for p in raw_programs]
        paired = base.paired_order_programs(programs, seed * 31 + experiment.DEPTH)
        conditions = []
        for label, side in (("clean", None), ("query_side_only", "query"),
                            ("record_side_only", "record")):
            rows = evaluate(model, reader, paired, side, mismatch_map)
            conditions.append({
                "condition": label,
                "paired_accuracy": sum(r["correct"] for r in rows) / len(rows),
                "paired_top1_lhs_accuracy": sum(r["top1_lhs_is_gold"] for r in rows) / len(rows),
                "paired_rhs_mode_baseline_accuracy": sum(r["rhs_mode_correct"] for r in rows) / len(rows),
                "paired_count": len(rows),
                "rows": rows,
            })
        target_counts = {}
        query_targets = {}
        rhs_mode_hits = 0
        for p in programs:
            target = int(p["target"])
            target_counts[target] = target_counts.get(target, 0) + 1
            q = int(p["query_variable"])
            query_targets.setdefault(q, {})
            query_targets[q][target] = query_targets[q].get(target, 0) + 1
            rhs_mode_hits += experiment._mode([int(row[2]) for row in p["records"]]) == target
        query_mode_hits = sum(max(counts.values()) for counts in query_targets.values())
        baselines = {
            "global_target_mode_accuracy": max(target_counts.values()) / programs_per_seed,
            "query_conditioned_target_mode_accuracy": query_mode_hits / programs_per_seed,
            "per_program_rhs_mode_accuracy": rhs_mode_hits / programs_per_seed,
            "all_program_rhs_values_injective": all(
                len({int(row[2]) for row in p["records"]}) == len(p["records"])
                for p in programs
            ),
        }
        gates = {
            "clean_accuracy": conditions[0]["paired_accuracy"] >= experiment.POSITIVE_MIN,
            "clean_top1_lhs": conditions[0]["paired_top1_lhs_accuracy"] >= experiment.POSITIVE_MIN,
            "query_side_negative": conditions[1]["paired_accuracy"] <= experiment.NEGATIVE_MAX,
            "record_side_negative": conditions[2]["paired_accuracy"] <= experiment.NEGATIVE_MAX,
            "global_baseline": baselines["global_target_mode_accuracy"] <= experiment.BASELINE_MAX,
            "query_conditioned_baseline": baselines["query_conditioned_target_mode_accuracy"] <= experiment.BASELINE_MAX,
            "per_program_rhs_mode_baseline": baselines["per_program_rhs_mode_accuracy"] <= experiment.BASELINE_MAX,
            "injective_codebook": baselines["all_program_rhs_values_injective"],
        }
        modes.append({
            "mode": mode,
            "training": training,
            "baselines": baselines,
            "conditions": conditions,
            "acceptance_gates": gates,
            "failed_gates": [name for name, passed in gates.items() if not passed],
        })
    return {
        "experiment": "pr261_factor_channel_reader_v1",
        "scope": "targeted single-seed architecture diagnostic; not full five-seed acceptance",
        "protocol": {
            "seed": seed,
            "steps": steps,
            "programs_per_seed": programs_per_seed,
            "paired_rows": programs_per_seed * 2,
            "schedule_sha256": schedule_sha,
            "mismatch_transform": "full-address injective A/B remapping from v3",
            "modes": ["factor_channel_fixed", "factor_channel_shared_learnable"],
        },
        "modes": modes,
    }


def run_matrix(seeds, steps=600, programs_per_seed=96):
    results = [run(int(seed), steps, programs_per_seed) for seed in seeds]
    failed = []
    total_gates = 0
    passed_gates = 0
    seed_summaries = []
    for result in results:
        seed = result["protocol"]["seed"]
        seed_gates = 0
        seed_passed = 0
        for mode in result["modes"]:
            for name, passed in mode["acceptance_gates"].items():
                total_gates += 1
                seed_gates += 1
                if passed:
                    passed_gates += 1
                    seed_passed += 1
                else:
                    failed.append({"seed": seed, "mode": mode["mode"], "gate": name})
        seed_summaries.append({
            "seed": seed,
            "passed_gates": seed_passed,
            "total_gates": seed_gates,
            "modes": [
                {
                    "mode": mode["mode"],
                    "clean": mode["conditions"][0]["paired_accuracy"],
                    "query_side_negative": mode["conditions"][1]["paired_accuracy"],
                    "record_side_negative": mode["conditions"][2]["paired_accuracy"],
                    "failed_gates": mode["failed_gates"],
                }
                for mode in result["modes"]
            ],
        })
    return {
        "experiment": "pr261_factor_channel_reader_v2",
        "scope": "five-seed targeted architecture experiment; synthetic depth-1 KV task only",
        "protocol": {
            "seeds": [int(seed) for seed in seeds],
            "steps": steps,
            "programs_per_seed": programs_per_seed,
            "paired_rows_per_seed": programs_per_seed * 2,
            "modes": ["factor_channel_fixed", "factor_channel_shared_learnable"],
            "positive_minimum": experiment.POSITIVE_MIN,
            "negative_maximum": experiment.NEGATIVE_MAX,
            "baseline_maximum": experiment.BASELINE_MAX,
            "mismatch_transform": "full-address injective A/B remapping from v3",
        },
        "aggregate": {
            "passed_gates": passed_gates,
            "total_gates": total_gates,
            "failed_gates": failed,
            "all_gates_passed": passed_gates == total_gates,
        },
        "per_seed": results,
        "seed_summaries": seed_summaries,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=list(base.SEEDS))
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--programs-per-seed", type=int, default=96)
    parser.add_argument("--output", default="artifacts/pr261_factor_channel_reader_v2.json")
    args = parser.parse_args()
    result = run_matrix(args.seeds, args.steps, args.programs_per_seed)
    path = ROOT / args.output
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\\n", encoding="utf-8")
    print(json.dumps({
        "experiment": result["experiment"],
        "protocol": result["protocol"],
        "aggregate": result["aggregate"],
        "seed_summaries": result["seed_summaries"],
        "artifact": args.output,
    }, indent=2))


if __name__ == "__main__":
    main()
