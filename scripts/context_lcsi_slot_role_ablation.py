"""Paired ablation of explicit subject/operator/object slot embeddings in LCSI.

Control and candidate have identical model/optimizer parameter counts and
identical training examples. The candidate adds learned record-slot embeddings
before the existing LCSI record MLP. Synthetic mechanism evidence only.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import random
import statistics
import os
import platform
from pathlib import Path

import torch
from torch import nn

from scripts.context_multihop_variable_binding_experiment import (
    BATCH_SIZE, CONSTANT_IDS, EVAL_DEPTHS, EVAL_PROGRAMS_PER_DEPTH,
    MIN_ACCURACY, SEEDS, TRAIN_DEPTHS, encode_batch, make_program,
    resolve_program,
)
from scripts.context_recurrent_depth_variable_binding import (
    build_recurrent_model, counterfactual_program, rename_program,
)

STEPS = 600
SLOT_COUNT = 3
D_MODEL = 32


def provenance():
    event = {}
    event_path = os.environ.get("GITHUB_EVENT_PATH")
    if event_path and Path(event_path).is_file():
        try:
            event = json.loads(Path(event_path).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            event = {}
    pull_request = event.get("pull_request", {}) if isinstance(event, dict) else {}
    here = Path(__file__).resolve().parent
    return {
        "python_version": platform.python_version(),
        "torch_version": str(torch.__version__),
        "github_run_id": os.environ.get("GITHUB_RUN_ID"),
        "github_sha": os.environ.get("GITHUB_SHA"),
        "github_ref": os.environ.get("GITHUB_REF"),
        "github_event_name": os.environ.get("GITHUB_EVENT_NAME"),
        "pull_request_number": event.get("number") if isinstance(event, dict) else None,
        "pull_request_head_sha": pull_request.get("head", {}).get("sha"),
        "pull_request_base_sha": pull_request.get("base", {}).get("sha"),
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "recurrent_model_script_sha256": hashlib.sha256(
            (here / "context_recurrent_depth_variable_binding.py").read_bytes()
        ).hexdigest(),
        "base_generator_sha256": hashlib.sha256(
            (here / "context_multihop_variable_binding_experiment.py").read_bytes()
        ).hexdigest(),
    }


def build_paired_models(seed):
    """Clone one initialized model and one slot table into identical arms."""
    base = build_recurrent_model(seed, 1)
    torch.manual_seed(seed + 2027)
    slots = nn.Embedding(SLOT_COUNT, D_MODEL)
    nn.init.normal_(slots.weight, mean=0.0, std=0.02)
    control = copy.deepcopy(base)
    candidate = copy.deepcopy(base)
    control_slots = copy.deepcopy(slots)
    candidate_slots = copy.deepcopy(slots)
    return (control, control_slots), (candidate, candidate_slots)


def encode_slot_records(model, slot_embedding, input_ids, type_ids, attention_mask, *, enabled):
    """Use the native LCSI record encoder, with optional explicit token-slot roles."""
    valid = attention_mask.bool()
    embedded = model.token_embedding(input_ids) + model.context_type_embedding(type_ids)
    slot_ids = torch.arange(input_ids.shape[2], device=input_ids.device).view(1, 1, -1)
    slot_delta = slot_embedding(slot_ids).to(dtype=embedded.dtype)
    if not enabled:
        slot_delta = slot_delta * 0.0
    embedded = embedded + slot_delta
    positions = (valid.to(torch.long).cumsum(dim=2) - 1).clamp_min(0).to(torch.float32)
    half = (model.config.d_model + 1) // 2
    frequencies = torch.exp(
        torch.arange(half, device=input_ids.device, dtype=torch.float32)
        * (-torch.log(torch.tensor(10000.0, device=input_ids.device)) / max(half - 1, 1))
    )
    angles = positions.unsqueeze(-1) * frequencies[None, None, None, :]
    positional = torch.zeros(
        (*input_ids.shape, model.config.d_model),
        device=input_ids.device, dtype=torch.float32,
    )
    positional[..., 0::2] = torch.sin(angles[..., :positional[..., 0::2].shape[-1]])
    if model.config.d_model > 1:
        positional[..., 1::2] = torch.cos(angles[..., :positional[..., 1::2].shape[-1]])
    positioned = embedded + positional.to(dtype=embedded.dtype)
    encoded = embedded + model.cognitive_state_record_mlp(
        model.cognitive_state_record_norm(positioned)
    )
    weights = valid.to(encoded.dtype).unsqueeze(-1)
    denominator = weights.sum(dim=2).clamp_min(1.0)
    vectors = (encoded * weights).sum(dim=2) / denominator
    return vectors, valid.any(dim=2)


def make_schedule(seed, steps=STEPS):
    rng = random.Random(seed + 101)
    schedule = []
    digest = hashlib.sha256()
    for _ in range(steps):
        programs = [make_program(rng, rng.choice(TRAIN_DEPTHS)) for _ in range(BATCH_SIZE)]
        for program in programs:
            rng.shuffle(program["records"])
        row = [{
            "depth": p["depth"], "query_variable": p["query_variable"],
            "target": p["target"], "records": p["records"],
        } for p in programs]
        digest.update(json.dumps(row, sort_keys=True).encode("utf-8") + b"\n")
        schedule.append(programs)
    return schedule, digest.hexdigest()


def acceptance_exit_code(result):
    if not isinstance(result, dict) or not isinstance(result.get("failed_acceptance_gates"), list):
        raise ValueError("experiment result must contain failed_acceptance_gates")
    return 1 if result["failed_acceptance_gates"] else 0


def module_digest(module):
    digest = hashlib.sha256()
    for name, parameter in sorted(module.named_parameters()):
        digest.update(name.encode("utf-8"))
        digest.update(bytes(parameter.detach().cpu().contiguous().reshape(-1).view(torch.uint8).reshape(-1).tolist()))
    return digest.hexdigest()


def parameter_digest(model, slots):
    digest = hashlib.sha256()
    for name, parameter in sorted(
        [(f"model.{n}", p) for n, p in model.named_parameters()]
        + [(f"slots.{n}", p) for n, p in slots.named_parameters()]
    ):
        digest.update(name.encode("utf-8"))
        digest.update(bytes(parameter.detach().cpu().contiguous().reshape(-1).view(torch.uint8).reshape(-1).tolist()))
    return digest.hexdigest()


def train_arm(seed, schedule, *, enabled):
    model = build_recurrent_model(seed, 1)
    torch.manual_seed(seed + 2027)
    slots = nn.Embedding(SLOT_COUNT, D_MODEL)
    nn.init.normal_(slots.weight, mean=0.0, std=0.02)
    initial = parameter_digest(model, slots)
    initial_model = module_digest(model)
    initial_slots = slots.weight.detach().clone()
    slot_gradient_nonzero_seen = False
    optimizer = torch.optim.AdamW(
        list(model.parameters()) + list(slots.parameters()),
        lr=0.004, weight_decay=0.0,
    )
    losses = []
    for programs in schedule:
        x, labels, record_ids, record_types, record_masks = encode_batch(
            programs, [0] * len(programs),
        )
        vectors, state_mask = encode_slot_records(
            model, slots, record_ids, record_types, record_masks, enabled=enabled,
        )
        model.train()
        optimizer.zero_grad(set_to_none=True)
        output = model(
            x, labels=labels, cognitive_state_vectors=vectors,
            cognitive_state_mask=state_mask, cognitive_state_mode="cross_attention",
        )
        loss = output["loss"]
        if not torch.isfinite(loss):
            raise RuntimeError("non-finite slot-role ablation loss")
        loss.backward()
        if slots.weight.grad is not None and torch.count_nonzero(slots.weight.grad).item():
            slot_gradient_nonzero_seen = True
        torch.nn.utils.clip_grad_norm_(
            list(model.parameters()) + list(slots.parameters()), 1.0,
        )
        optimizer.step()
        losses.append(float(loss.detach()))
    final = parameter_digest(model, slots)
    final_model = module_digest(model)
    slot_gradient = slots.weight.grad
    model.eval()
    return (model, slots), {
        "seed": seed,
        "slot_roles_enabled": enabled,
        "steps": len(schedule),
        "unique_parameter_count": sum(p.numel() for p in model.parameters())
        + sum(p.numel() for p in slots.parameters()),
        "initial_parameter_sha256": initial,
        "final_parameter_sha256": final,
        "parameters_changed": initial != final,
        "model_parameters_changed": initial_model != final_model,
        "slot_embedding_changed": not torch.equal(slots.weight.detach(), initial_slots),
        "slot_embedding_gradient_nonzero_seen": slot_gradient_nonzero_seen,
        "loss_first_20_mean": statistics.mean(losses[:min(20, len(losses))]),
        "loss_last_20_mean": statistics.mean(losses[-min(20, len(losses)):]),
    }


@torch.no_grad()
def predict_pairs(model, slots, programs, *, seed, enabled):
    rng = random.Random(seed)
    expanded = []
    permutations = []
    for program in programs:
        order = list(range(len(program["records"])))
        rng.shuffle(order)
        permutations.append(order)
        sampled = dict(program)
        sampled["records"] = [program["records"][i] for i in order]
        reverse = dict(program)
        reverse["records"] = list(reversed(sampled["records"]))
        expanded.extend((sampled, reverse))
    x, _, record_ids, record_types, record_masks = encode_batch(
        expanded, [0] * len(expanded),
    )
    vectors, state_mask = encode_slot_records(
        model, slots, record_ids, record_types, record_masks, enabled=enabled,
    )
    generated = model.generate(
        x[:, :4], max_new_tokens=1,
        cognitive_state_vectors=vectors, cognitive_state_mask=state_mask,
        cognitive_state_mode="cross_attention",
    )
    predictions = generated[:, 4].tolist()
    targets = [p["target"] for p in expanded]
    correct = [int(a == b) for a, b in zip(predictions, targets)]
    pairs = len(programs)
    return {
        "accuracy": sum(correct) / max(len(correct), 1),
        "sampled_order_accuracy": sum(correct[0::2]) / pairs,
        "reverse_order_accuracy": sum(correct[1::2]) / pairs,
        "record_order_invariant_rate": sum(
            predictions[i] == predictions[i + 1] for i in range(0, len(predictions), 2)
        ) / pairs,
        "permutation_sha256": hashlib.sha256(
            json.dumps(permutations, separators=(",", ":")).encode("utf-8")
        ).hexdigest(),
        "predictions": predictions,
    }


def evaluate_depth(model, slots, depth, *, seed, enabled):
    rng = random.Random(seed * 1009 + depth)
    programs = [make_program(rng, depth) for _ in range(EVAL_PROGRAMS_PER_DEPTH)]
    for program in programs:
        value, hops = resolve_program(program)
        if value != program["target"] or hops != depth:
            raise AssertionError("oracle rejected slot-role evaluation program")
    rename_rng = random.Random(seed * 7919 + depth)
    renamed = [rename_program(p, rename_rng) for p in programs]
    counterfactuals = [counterfactual_program(p) for p in programs]
    permutation_seed = seed * 13 + depth
    original = predict_pairs(model, slots, programs, seed=permutation_seed, enabled=enabled)
    renamed_result = predict_pairs(model, slots, renamed, seed=permutation_seed, enabled=enabled)
    counterfactual = predict_pairs(
        model, slots, counterfactuals, seed=permutation_seed, enabled=enabled,
    )
    schedules_match = (
        original["permutation_sha256"] == renamed_result["permutation_sha256"]
        == counterfactual["permutation_sha256"]
    )
    changed_rate = sum(
        int(a != b) for a, b in zip(
            original["predictions"][0::2], counterfactual["predictions"][0::2],
        )
    ) / len(programs)
    def compact(row):
        return {k: v for k, v in row.items() if k != "predictions"}
    return {
        "depth": depth,
        "original": compact(original),
        "variable_renaming": compact(renamed_result),
        "terminal_counterfactual": compact(counterfactual),
        "counterfactual_changed_prediction_rate": changed_rate,
        "paired_permutation_schedule_identical": schedules_match,
    }


def main(output_path="artifacts/context_lcsi_slot_role_ablation.json", steps=STEPS):
    torch.set_num_threads(1)
    if steps <= 0:
        raise ValueError("steps must be positive")
    results = []
    for seed in SEEDS:
        schedule, schedule_sha = make_schedule(seed, steps)
        (control_model, control_slots), control_training = train_arm(
            seed, schedule, enabled=False,
        )
        (candidate_model, candidate_slots), candidate_training = train_arm(
            seed, schedule, enabled=True,
        )
        if control_training["unique_parameter_count"] != candidate_training["unique_parameter_count"]:
            raise AssertionError("paired arms have different parameter counts")
        if control_training["initial_parameter_sha256"] != candidate_training["initial_parameter_sha256"]:
            raise AssertionError("paired arms have different initial parameters")
        control_depths = [
            evaluate_depth(control_model, control_slots, d, seed=seed, enabled=False)
            for d in EVAL_DEPTHS
        ]
        candidate_depths = [
            evaluate_depth(candidate_model, candidate_slots, d, seed=seed, enabled=True)
            for d in EVAL_DEPTHS
        ]
        results.append({
            "seed": seed,
            "training_schedule_sha256": schedule_sha,
            "control": {"training": control_training, "depth_results": control_depths},
            "candidate": {"training": candidate_training, "depth_results": candidate_depths},
        })

    summary = {}
    for depth in EVAL_DEPTHS:
        control_rows = [r["control"]["depth_results"][depth - 1] for r in results]
        candidate_rows = [r["candidate"]["depth_results"][depth - 1] for r in results]
        summary[str(depth)] = {}
        for condition in ("original", "variable_renaming", "terminal_counterfactual"):
            control_acc = [row[condition]["accuracy"] for row in control_rows]
            candidate_acc = [row[condition]["accuracy"] for row in candidate_rows]
            summary[str(depth)][condition] = {
                "control_mean": statistics.mean(control_acc),
                "control_min_seed": min(control_acc),
                "candidate_mean": statistics.mean(candidate_acc),
                "candidate_min_seed": min(candidate_acc),
                "paired_delta_mean": statistics.mean(
                    c - b for b, c in zip(control_acc, candidate_acc)
                ),
                "paired_delta_min": min(c - b for b, c in zip(control_acc, candidate_acc)),
            }
        summary[str(depth)]["candidate_min_seed_order_invariance"] = min(
            row["original"]["record_order_invariant_rate"] for row in candidate_rows
        )
        summary[str(depth)]["candidate_min_seed_renaming_order_invariance"] = min(
            row["variable_renaming"]["record_order_invariant_rate"] for row in candidate_rows
        )
        summary[str(depth)]["candidate_min_seed_counterfactual_order_invariance"] = min(
            row["terminal_counterfactual"]["record_order_invariant_rate"] for row in candidate_rows
        )
        summary[str(depth)]["candidate_min_seed_counterfactual_changed_rate"] = min(
            row["counterfactual_changed_prediction_rate"] for row in candidate_rows
        )

    gates = {
        "paired_initialization_and_parameter_count_identical": all(
            r["control"]["training"]["initial_parameter_sha256"]
            == r["candidate"]["training"]["initial_parameter_sha256"]
            and r["control"]["training"]["unique_parameter_count"]
            == r["candidate"]["training"]["unique_parameter_count"]
            for r in results
        ),
        "paired_training_schedules_identical": len({
            r["training_schedule_sha256"] for r in results
        }) == len(SEEDS),
        "candidate_slot_embedding_receives_gradient": all(
            r["candidate"]["training"]["slot_embedding_gradient_nonzero_seen"] for r in results
        ),
        "control_slot_embedding_receives_no_gradient": all(
            not r["control"]["training"]["slot_embedding_gradient_nonzero_seen"] for r in results
        ),
        "candidate_slot_embedding_parameters_update": all(
            r["candidate"]["training"]["slot_embedding_changed"] for r in results
        ),
        "control_slot_embedding_parameters_remain_frozen": all(
            not r["control"]["training"]["slot_embedding_changed"] for r in results
        ),
        "all_control_and_candidate_model_parameters_update": all(
            r[arm]["training"]["model_parameters_changed"]
            for r in results for arm in ("control", "candidate")
        ),
        "paired_eval_record_order_schedule_identical_across_conditions": all(
            row["paired_permutation_schedule_identical"]
            for result in results
            for arm in ("control", "candidate")
            for row in result[arm]["depth_results"]
        ),
        "candidate_all_original_depths_accuracy": all(
            summary[str(d)]["original"]["candidate_min_seed"] >= MIN_ACCURACY for d in EVAL_DEPTHS
        ),
        "candidate_all_renaming_depths_accuracy": all(
            summary[str(d)]["variable_renaming"]["candidate_min_seed"] >= MIN_ACCURACY for d in EVAL_DEPTHS
        ),
        "candidate_all_counterfactual_depths_accuracy": all(
            summary[str(d)]["terminal_counterfactual"]["candidate_min_seed"] >= MIN_ACCURACY for d in EVAL_DEPTHS
        ),
        "candidate_all_depths_order_invariant": all(
            summary[str(d)]["candidate_min_seed_order_invariance"] == 1.0 for d in EVAL_DEPTHS
        ),
        "candidate_all_depths_counterfactual_sensitive": all(
            summary[str(d)]["candidate_min_seed_counterfactual_changed_rate"] >= MIN_ACCURACY
            for d in EVAL_DEPTHS
        ),
        "candidate_paired_improves_original_accuracy": all(
            summary[str(d)]["original"]["paired_delta_mean"] > 0 for d in EVAL_DEPTHS
        ),
        "candidate_never_worse_than_control_on_original_accuracy": all(
            summary[str(d)]["original"]["paired_delta_min"] >= 0 for d in EVAL_DEPTHS
        ),
    }
    result = {
        "schema_version": 1,
        "experiment": "LCSI explicit record-slot role embedding paired ablation",
        "environment": provenance(),
        "scope": "synthetic mechanism evidence only; not natural-language or production evidence",
        "slot_mapping": {"0": "subject/LHS variable", "1": "assignment operator", "2": "object/RHS variable or constant"},
        "seeds": list(SEEDS), "train_depths": list(TRAIN_DEPTHS),
        "evaluation_depths": list(EVAL_DEPTHS), "steps_per_seed_per_arm": steps,
        "batch_size": BATCH_SIZE, "programs_per_eval_depth_per_seed": EVAL_PROGRAMS_PER_DEPTH,
        "acceptance_threshold": MIN_ACCURACY,
        "paired_schedule_sha256_by_seed": {str(r["seed"]): r["training_schedule_sha256"] for r in results},
        "summary": summary, "per_seed": results,
        "acceptance_gates": gates,
        "failed_acceptance_gates": [name for name, passed in gates.items() if not passed],
    }
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps({
        "failed_acceptance_gates": result["failed_acceptance_gates"],
        "summary": summary, "output": str(path),
    }, indent=2))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="artifacts/context_lcsi_slot_role_ablation.json")
    parser.add_argument("--steps", type=int, default=STEPS)
    args = parser.parse_args()
    result = main(args.output, args.steps)
    raise SystemExit(acceptance_exit_code(result))
