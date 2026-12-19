"""Scheduled self-rollout training for iterative LCSI key-value binding.

Compares the existing teacher-forced hop objective with a scheduled-sampling
objective that increasingly follows the model's own predicted intermediate
variable. Targets are looked up from the supplied record table at the current
(predicted or teacher-forced) address; the oracle path is not used by the
rollout arm. Synthetic mechanism evidence only.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import random
import statistics
from pathlib import Path

import torch
from torch.nn import functional as F

from scripts.context_multihop_variable_binding_experiment import (
    CONSTANT_IDS, EVAL_DEPTHS, EVAL_PROGRAMS_PER_DEPTH, MIN_ACCURACY,
    SEEDS, make_program,
)
from scripts.context_iterative_kv_variable_binding import (
    MAX_HOPS, _paired_predictions, _record_tensors,
    _query_hidden, build_pair, make_schedule, train_arm,
)

STEPS = 600


def teacher_forcing_probability(step: int, total_steps: int) -> float:
    if isinstance(step, bool) or not isinstance(step, int) or step < 0:
        raise ValueError("step must be a non-negative integer")
    if isinstance(total_steps, bool) or not isinstance(total_steps, int) or total_steps <= 0:
        raise ValueError("total_steps must be a positive integer")
    if step >= total_steps:
        raise ValueError("step must be smaller than total_steps")
    # Start at 0.5 teacher forcing and decay linearly to fully self-conditioned.
    if total_steps == 1:
        return 0.0
    return 0.5 * (1.0 - step / (total_steps - 1))


def _address_hidden(model, lhs_ids):
    """Embed the LHS address symbols exactly as the paired KV reader does."""
    return model.token_embedding(lhs_ids)


def _target_for_address(program, address):
    for lhs, _operator, rhs in program["records"]:
        if int(lhs) == int(address):
            return int(rhs)
    return None


def _classify_constant_termination(next_address, gold_next, supervised_hops, expected_depth):
    """Classify a constant prediction without treating a wrong constant as completion."""
    if (
        gold_next in CONSTANT_IDS
        and next_address == gold_next
        and supervised_hops == expected_depth
    ):
        return "correct"
    if supervised_hops < expected_depth:
        return "early"
    return "incorrect"


def train_rollout_arm(seed, schedule):
    """Train with scheduled self-rollout; never reads program['path']."""
    (_, _), (model, reader) = build_pair(seed)
    initial_model = {name: p.detach().clone() for name, p in model.named_parameters()}
    initial_reader = {name: p.detach().clone() for name, p in reader.named_parameters()}
    trainable = [p for p in list(model.parameters()) + list(reader.parameters()) if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=0.004, weight_decay=0.0)
    rng = random.Random(seed + 900_001)
    losses = []
    teacher_forcing_rates = []
    rollout_coverage = {
        "examples": 0,
        "supervised_hops": 0,
        "rollout_transitions": 0,
        "predicted_invalid_addresses": 0,
        "constant_terminations": 0,
        "cycle_terminations": 0,
        "examples_with_invalid_address": 0,
        "teacher_forced_transitions": 0,
        "self_conditioned_transitions": 0,
        "early_constant_terminations": 0,\n        "incorrect_constant_terminations": 0,
        "completed_at_expected_depth": 0,
        "max_hop_exhaustions": 0,
        "by_depth": {},
    }

    for step, programs in enumerate(schedule):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        lhs, rhs, mask = _record_tensors(programs)
        lhs_embeddings = _address_hidden(model, lhs)
        rhs_embeddings = model.token_embedding(rhs)
        current = [int(p["query_variable"]) for p in programs]
        active = [True] * len(programs)
        visited = [{address} for address in current]
        per_example = [
            {"depth": int(p["depth"]), "supervised": 0, "invalid": False,
             "terminated": False, "cycle": False}
            for p in programs
        ]
        rollout_coverage["examples"] += len(programs)
        for row in per_example:
            bucket = rollout_coverage["by_depth"].setdefault(str(row["depth"]), {
                "examples": 0, "supervised_hops": 0, "completed": 0,
                "invalid_address": 0, "cycle": 0, "early_constant": 0,\n                "incorrect_constant": 0,
                "max_hop_exhaustion": 0,
            })
            bucket["examples"] += 1
        probability = teacher_forcing_probability(step, len(schedule))
        teacher_forcing_rates.append(probability)
        hop_losses = []

        for _hop in range(MAX_HOPS):
            missing = [
                i for i, address in enumerate(current)
                if active[i] and _target_for_address(programs[i], address) is None
            ]
            for i in missing:
                active[i] = False
                per_example[i]["invalid"] = True
            indices = [
                i for i, address in enumerate(current)
                if active[i] and _target_for_address(programs[i], address) is not None
            ]
            if not indices:
                break
            qids = torch.tensor([current[i] for i in indices], dtype=torch.long)
            q = _query_hidden(model, qids)
            index_tensor = torch.tensor(indices, dtype=torch.long)
            read, _ = reader(
                q, lhs_embeddings[index_tensor], rhs_embeddings[index_tensor], mask[index_tensor],
            )
            logits = model.lm_head(model.final_norm(read))
            targets = torch.tensor([
                _target_for_address(programs[i], current[i]) for i in indices
            ], dtype=torch.long)
            hop_losses.append(F.cross_entropy(logits, targets))
            predicted = logits.argmax(dim=-1).tolist()

            for local_index, program_index in enumerate(indices):
                gold_next = int(targets[local_index])
                per_example[program_index]["supervised"] += 1
                rollout_coverage["supervised_hops"] += 1
                rollout_coverage["by_depth"][str(per_example[program_index]["depth"])]["supervised_hops"] += 1
                use_teacher = rng.random() < probability
                next_address = gold_next if use_teacher else int(predicted[local_index])
                if use_teacher:
                    rollout_coverage["teacher_forced_transitions"] += 1
                else:
                    rollout_coverage["self_conditioned_transitions"] += 1
                rollout_coverage["rollout_transitions"] += 1
                if next_address in CONSTANT_IDS:
                    rollout_coverage["constant_terminations"] += 1
                    per_example[program_index]["terminated"] = True
                    bucket = rollout_coverage["by_depth"][str(per_example[program_index]["depth"])]
                    termination_kind = _classify_constant_termination(
                        next_address, gold_next,
                        per_example[program_index]["supervised"],
                        per_example[program_index]["depth"],
                    )
                    if termination_kind == "correct":
                        rollout_coverage["completed_at_expected_depth"] += 1
                        bucket["completed"] += 1
                    elif termination_kind == "early":
                        rollout_coverage["early_constant_terminations"] += 1
                        bucket["early_constant"] += 1
                    else:
                        rollout_coverage["incorrect_constant_terminations"] += 1
                        bucket["incorrect_constant"] += 1
                    active[program_index] = False
                elif _target_for_address(programs[program_index], next_address) is None:
                    rollout_coverage["predicted_invalid_addresses"] += 1
                    per_example[program_index]["invalid"] = True
                    rollout_coverage["by_depth"][str(per_example[program_index]["depth"])]["invalid_address"] += 1
                    active[program_index] = False
                elif next_address in visited[program_index]:
                    rollout_coverage["cycle_terminations"] += 1
                    per_example[program_index]["cycle"] = True
                    rollout_coverage["by_depth"][str(per_example[program_index]["depth"])]["cycle"] += 1
                    active[program_index] = False
                else:
                    visited[program_index].add(next_address)
                    current[program_index] = next_address
                    active[program_index] = True

        if not hop_losses:
            raise RuntimeError("rollout batch produced no supervised hops")
        loss = torch.stack(hop_losses).mean()
        if not torch.isfinite(loss):
            raise RuntimeError("non-finite scheduled-rollout loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        optimizer.step()
        losses.append(float(loss.detach()))
        for row in per_example:
            bucket = rollout_coverage["by_depth"][str(row["depth"])]
            if row["invalid"]:
                rollout_coverage["examples_with_invalid_address"] += 1
            if row["supervised"] >= MAX_HOPS and not row["terminated"] and not row["invalid"] and not row["cycle"]:
                rollout_coverage["max_hop_exhaustions"] += 1
                bucket["max_hop_exhaustion"] += 1

    changed_model = sum(
        not torch.equal(initial_model[name], parameter.detach())
        for name, parameter in model.named_parameters()
    )
    changed_reader = sum(
        not torch.equal(initial_reader[name], parameter.detach())
        for name, parameter in reader.named_parameters()
    )
    rollout_coverage["by_depth"] = {
        depth: {
            **values,
            "completion_rate": values["completed"] / values["examples"] if values["examples"] else 0.0,
            "invalid_address_rate": values["invalid_address"] / values["examples"] if values["examples"] else 0.0,
            "cycle_rate": values["cycle"] / values["examples"] if values["examples"] else 0.0,
            "early_constant_rate": values["early_constant"] / values["examples"] if values["examples"] else 0.0,\n            "incorrect_constant_rate": values["incorrect_constant"] / values["examples"] if values["examples"] else 0.0,
            "mean_supervised_hops": values["supervised_hops"] / values["examples"] if values["examples"] else 0.0,
        }
        for depth, values in sorted(rollout_coverage["by_depth"].items(), key=lambda item: int(item[0]))
    }
    rollout_coverage["supervised_hops_per_example"] = (
        rollout_coverage["supervised_hops"] / rollout_coverage["examples"]
        if rollout_coverage["examples"] else 0.0
    )
    rollout_coverage["invalid_address_rate"] = (
        rollout_coverage["predicted_invalid_addresses"] / rollout_coverage["rollout_transitions"]
        if rollout_coverage["rollout_transitions"] else 0.0
    )
    rollout_coverage["constant_termination_rate"] = (
        rollout_coverage["constant_terminations"] / rollout_coverage["rollout_transitions"]
        if rollout_coverage["rollout_transitions"] else 0.0
    )
    model.eval()
    reader.eval()
    return (model, reader), {
        "seed": seed,
        "steps": len(schedule),
        "changed_model_parameter_count": changed_model,
        "changed_reader_parameter_count": changed_reader,
        "loss_first_20_mean": statistics.mean(losses[:min(20, len(losses))]),
        "loss_last_20_mean": statistics.mean(losses[-min(20, len(losses)):]),
        "teacher_forcing_probability_first": teacher_forcing_rates[0],
        "teacher_forcing_probability_last": teacher_forcing_rates[-1],
        "self_rollout_used": True,
        "oracle_path_read_by_training_loop": False,
        "rollout_coverage": rollout_coverage,
    }


def _variant(program, kind):
    result = copy.deepcopy(program)
    if kind == "original":
        return result
    if kind == "renaming":
        variables = list(range(10, 22))
        mapping = dict(zip(variables, random.Random(
            71_003 + int(program["query_variable"]) * 97 + int(program["depth"])
        ).sample(variables, len(variables))))
        result["query_variable"] = mapping[result["query_variable"]]
        result["records"] = [
            (mapping[lhs], op, mapping[rhs] if rhs in mapping else rhs)
            for lhs, op, rhs in result["records"]
        ]
        return result
    if kind == "counterfactual":
        terminal = result["path"][-1]
        old = int(result["target"])
        new = CONSTANT_IDS[(CONSTANT_IDS.index(old) + 1) % len(CONSTANT_IDS)]
        result["records"] = [
            (lhs, op, new if lhs == terminal else rhs)
            for lhs, op, rhs in result["records"]
        ]
        result["target"] = new
        return result
    raise ValueError("unknown variant")


def _evaluate(model, reader, programs, seed):
    return _paired_predictions(model, reader, programs, seed=seed, candidate=True)


def run(steps=STEPS):
    if isinstance(steps, bool) or not isinstance(steps, int) or steps <= 0:
        raise ValueError("steps must be a positive integer")
    torch.set_num_threads(1)
    per_seed = []
    for seed in SEEDS:
        schedule, schedule_sha = make_schedule(seed, steps)
        (teacher_model, teacher_reader), teacher_training = train_arm(
            seed, schedule, candidate=True,
        )
        rollout_schedule = []
        for batch in schedule:
            stripped = []
            for program in batch:
                item = copy.deepcopy(program)
                item.pop("path", None)
                stripped.append(item)
            rollout_schedule.append(stripped)
        (rollout_model, rollout_reader), rollout_training = train_rollout_arm(
            seed, rollout_schedule,
        )
        teacher_training["training_schedule_sha256"] = schedule_sha
        rollout_training["training_schedule_sha256"] = schedule_sha
        depth_rows = []
        for depth in EVAL_DEPTHS:
            rng = random.Random(seed * 1009 + depth)
            programs = [make_program(rng, depth) for _ in range(EVAL_PROGRAMS_PER_DEPTH)]
            variants = {
                name: [_variant(p, name) for p in programs]
                for name in ("original", "renaming", "counterfactual")
            }
            metrics = {
                name: {
                    "teacher_forced": _evaluate(teacher_model, teacher_reader, rows, seed * 13 + depth),
                    "scheduled_rollout": _evaluate(rollout_model, rollout_reader, rows, seed * 13 + depth),
                }
                for name, rows in variants.items()
            }
            depth_rows.append({
                "depth": depth,
                "metrics": {
                    name: {
                        arm: {k: v for k, v in values[arm].items() if k != "predictions"}
                        for arm in values
                    }
                    for name, values in metrics.items()
                },
                "raw_predictions": {
                    name: {arm: values[arm]["predictions"] for arm in values}
                    for name, values in metrics.items()
                },
            })
        per_seed.append({
            "seed": seed,
            "training_schedule_sha256": schedule_sha,
            "teacher_forced_training": teacher_training,
            "scheduled_rollout_training": rollout_training,
            "depth_results": depth_rows,
        })

    summary = {}
    for depth in EVAL_DEPTHS:
        rows = [seed_row["depth_results"][depth - 1] for seed_row in per_seed]
        summary[str(depth)] = {}
        for variant in ("original", "renaming", "counterfactual"):
            summary[str(depth)][variant] = {}
            for arm in ("teacher_forced", "scheduled_rollout"):
                accuracies = [
                    row["metrics"][variant][arm]["accuracy"] for row in rows
                ]
                summary[str(depth)][variant][arm] = {
                    "mean_accuracy": statistics.mean(accuracies),
                    "min_seed_accuracy": min(accuracies),
                    "worst_margin_to_0_95": min(x - MIN_ACCURACY for x in accuracies),
                    "min_seed_order_invariance": min(
                        row["metrics"][variant][arm]["order_invariant_rate"] for row in rows
                    ),
                }

    rollout_pass = all(
        summary[str(depth)][variant]["scheduled_rollout"]["min_seed_accuracy"] >= MIN_ACCURACY
        for depth in EVAL_DEPTHS
        for variant in ("original", "renaming", "counterfactual")
    )
    teacher_mean = statistics.mean(
        row["metrics"]["original"]["teacher_forced"]["accuracy"]
        for seed_row in per_seed for row in seed_row["depth_results"]
    )
    rollout_mean = statistics.mean(
        row["metrics"]["original"]["scheduled_rollout"]["accuracy"]
        for seed_row in per_seed for row in seed_row["depth_results"]
    )
    gates = {
        "all_rollout_model_parameters_update": all(
            row["scheduled_rollout_training"]["changed_model_parameter_count"] > 0
            for row in per_seed
        ),
        "all_rollout_depths_and_variants_min_seed_accuracy_at_least_0_95": rollout_pass,
        "all_rollout_depths_and_variants_order_invariant": all(
            summary[str(depth)][variant]["scheduled_rollout"]["min_seed_order_invariance"] == 1.0
            for depth in EVAL_DEPTHS
            for variant in ("original", "renaming", "counterfactual")
        ),
        "rollout_original_mean_not_below_teacher_forced": rollout_mean >= teacher_mean,
        "rollout_counterfactual_uses_changed_memory": all(
            row["metrics"]["counterfactual"]["scheduled_rollout"]["accuracy"] >= MIN_ACCURACY
            for seed_row in per_seed for row in seed_row["depth_results"]
        ),
    }
    return {
        "schema_version": 1,
        "experiment": "LCSI scheduled self-rollout versus teacher-forced hop supervision",
        "scope": "synthetic mechanism evidence only; not natural-language or production evidence",
        "protocol": {
            "steps_per_seed": steps,
            "seeds": list(SEEDS),
            "evaluation_depths": list(EVAL_DEPTHS),
            "programs_per_depth_per_seed": EVAL_PROGRAMS_PER_DEPTH,
            "teacher_forcing_probability": "linear 0.5 to 0.0 across training steps",
            "rollout_training_uses_oracle_path": False,
            "rollout_training_uses_record_table_for_current_address_targets": True,
            "inference_uses_model_predictions": True,
            "minimum_accuracy": MIN_ACCURACY,
        },
        "per_depth_summary": summary,
        "mean_accuracy_comparison": {
            "teacher_forced_original": teacher_mean,
            "scheduled_rollout_original": rollout_mean,
            "paired_mean_delta": rollout_mean - teacher_mean,
        },
        "per_seed": per_seed,
        "acceptance_gates": gates,
        "failed_acceptance_gates": [name for name, passed in gates.items() if not passed],
    }


def main(output_path, steps):
    result = run(steps)
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({
        "failed_acceptance_gates": result["failed_acceptance_gates"],
        "mean_accuracy_comparison": result["mean_accuracy_comparison"],
        "per_depth_summary": result["per_depth_summary"],
        "output": str(output),
    }, indent=2))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=STEPS)
    parser.add_argument("--output", default="artifacts/context_lcsi_scheduled_rollout.json")
    args = parser.parse_args()
    result = main(args.output, args.steps)
    raise SystemExit(0 if not result["failed_acceptance_gates"] else 1)
