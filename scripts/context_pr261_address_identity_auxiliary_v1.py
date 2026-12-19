"""Targeted auxiliary LHS-identity supervision experiment for PR261."""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import context_factorized_disjoint_namespace_native_kv as base
import context_pr261_balanced_injective_kv_control as experiment


def train_with_address_identity_loss(seed, schedule, mode, weight):
    torch.manual_seed(seed)
    model = base.build_factorized_model(seed)
    reader = base.AddressReader(model.config.d_model, mode, seed)
    trainable = [
        p for p in list(model.parameters()) + list(reader.parameters())
        if p.requires_grad
    ]
    optimizer = torch.optim.AdamW(trainable, lr=0.004, weight_decay=0.0)
    task_losses, address_losses, total_losses = [], [], []

    for batch in schedule:
        model.train()
        reader.train()
        optimizer.zero_grad(set_to_none=True)
        lhs_ids, rhs_ids, mask = base._record_batch(batch)
        batch_size, record_count = lhs_ids.shape
        key_states = base._encode_side(
            model, lhs_ids.reshape(-1).tolist(), "record"
        ).reshape(batch_size, record_count, -1)
        hop_task_losses, hop_address_losses = [], []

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
            query_states = base._encode_side(model, query_ids, "query")
            active_keys = key_states[active_indices]
            active_rhs = rhs_ids[active_indices]
            active_mask = mask[active_indices]
            logits, _ = reader(query_states, active_keys, active_rhs, active_mask)
            targets = torch.tensor(next_ids, dtype=torch.long)
            hop_task_losses.append(
                F.nll_loss(F.log_softmax(logits, dim=-1), targets)
            )

            # Directly supervise exact LHS identity, not only the RHS token.
            q = F.normalize(reader.query_projection(query_states), dim=-1)
            k = F.normalize(reader.key_projection(active_keys), dim=-1)
            scores = torch.einsum("bd,brd->br", q, k)
            scores = scores * reader.log_temperature.exp().clamp(max=100)
            scores = scores.masked_fill(
                ~active_mask.bool(), torch.finfo(scores.dtype).min
            )
            query_tensor = torch.tensor(query_ids, dtype=lhs_ids.dtype)
            address_targets = (
                lhs_ids[active_indices] == query_tensor.unsqueeze(1)
            ).long().argmax(dim=-1)
            hop_address_losses.append(
                F.cross_entropy(scores, address_targets)
            )

        task_loss = torch.stack(hop_task_losses).mean()
        address_loss = torch.stack(hop_address_losses).mean()
        loss = task_loss + float(weight) * address_loss
        if not torch.isfinite(loss):
            raise RuntimeError("non-finite auxiliary address-identity loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        optimizer.step()
        task_losses.append(float(task_loss.detach()))
        address_losses.append(float(address_loss.detach()))
        total_losses.append(float(loss.detach()))

    model.eval()
    reader.eval()
    return (model, reader), {
        "seed": seed,
        "mode": mode,
        "steps": len(schedule),
        "address_identity_loss_weight": float(weight),
        "task_loss_first_20": sum(task_losses[:20]) / min(20, len(task_losses)),
        "task_loss_last_20": sum(task_losses[-20:]) / min(20, len(task_losses)),
        "address_loss_first_20": sum(address_losses[:20]) / min(20, len(address_losses)),
        "address_loss_last_20": sum(address_losses[-20:]) / min(20, len(address_losses)),
        "total_loss_first_20": sum(total_losses[:20]) / min(20, len(total_losses)),
        "total_loss_last_20": sum(total_losses[-20:]) / min(20, len(total_losses)),
        "trainable_parameter_count": sum(p.numel() for p in trainable),
    }


def run(seed=42424, steps=600, programs_per_seed=96, weight=0.5):
    torch.set_num_threads(1)
    schedule, schedule_sha = base.build_schedule(seed, steps)
    program_rng = random.Random(seed * 1009 + experiment.DEPTH * 97)
    code_rng_seed = seed * 1_000_003 + 91_117
    raw_programs = [
        base.make_program(program_rng, experiment.DEPTH, base.HELDOUT_IDS)
        for _ in range(programs_per_seed)
    ]
    modes = []
    for mode in experiment.MODES:
        (model, reader), training = train_with_address_identity_loss(
            seed, schedule, mode, weight
        )
        code_rng = random.Random(code_rng_seed)
        programs = [
            experiment._injective_codebook(p, code_rng) for p in raw_programs
        ]
        paired = base.paired_order_programs(
            programs, seed * 31 + experiment.DEPTH
        )
        conditions = []
        for condition, mismatch_side in (
            ("clean", None),
            ("query_side_only", "query"),
            ("record_side_only", "record"),
        ):
            rows = experiment._evaluate(
                model, reader, paired,
                mismatch_side=mismatch_side,
                mismatch_seed=seed + experiment.DEPTH if mismatch_side else None,
            )
            conditions.append({
                "condition": condition,
                "paired_accuracy": experiment._accuracy(rows, "correct"),
                "paired_top1_lhs_accuracy": experiment._accuracy(rows, "top1_lhs_is_gold"),
                "paired_rhs_mode_baseline_accuracy": experiment._accuracy(rows, "rhs_mode_correct"),
                "paired_count": len(rows),
                "rows": rows,
            })
        target_counts = __import__("collections").Counter(
            int(p["target"]) for p in programs
        )
        query_targets = __import__("collections").defaultdict(
            __import__("collections").Counter
        )
        for p in programs:
            query_targets[int(p["query_variable"])][int(p["target"])] += 1
        query_mode_hits = sum(max(counts.values()) for counts in query_targets.values())
        rhs_mode_hits = sum(
            experiment._mode([int(row[2]) for row in p["records"]]) == int(p["target"])
            for p in programs
        )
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
        "experiment": "pr261_address_identity_auxiliary_loss_v1",
        "scope": "targeted single-seed mechanism diagnostic; not full five-seed acceptance",
        "protocol": {
            "seed": seed,
            "steps": steps,
            "programs_per_seed": programs_per_seed,
            "paired_rows": programs_per_seed * 2,
            "address_identity_loss_weight": float(weight),
            "positive_minimum": experiment.POSITIVE_MIN,
            "negative_maximum": experiment.NEGATIVE_MAX,
            "baseline_maximum": experiment.BASELINE_MAX,
            "schedule_sha256": schedule_sha,
            "mismatch_transform": "full-address injective A/B remapping from v3",
        },
        "modes": modes,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42424)
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--programs-per-seed", type=int, default=96)
    parser.add_argument("--weight", type=float, default=0.5)
    parser.add_argument("--output", default="artifacts/pr261_address_identity_auxiliary_v1.json")
    args = parser.parse_args()
    result = run(args.seed, args.steps, args.programs_per_seed, args.weight)
    path = ROOT / args.output
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({
        "experiment": result["experiment"],
        "protocol": result["protocol"],
        "summary": [
            {
                "mode": m["mode"],
                "clean": m["conditions"][0]["paired_accuracy"],
                "query_side_negative": m["conditions"][1]["paired_accuracy"],
                "record_side_negative": m["conditions"][2]["paired_accuracy"],
                "failed_gates": m["failed_gates"],
            }
            for m in result["modes"]
        ],
        "artifact": args.output,
    }, indent=2))


if __name__ == "__main__":
    main()
