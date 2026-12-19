"""Paired baseline / raw auxiliary / PCGrad held-out composition ablation.

PCGrad projects the auxiliary gradient away from the main-task gradient only
when their dot product is negative. The auxiliary head remains trainable using
its auxiliary gradient. Synthetic mechanism evidence only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import statistics
from pathlib import Path

import torch
import torch.nn.functional as F

from scripts.context_factorized_composition_experiment import (
    AUXILIARY_WEIGHT,
    CONSISTENCY_WEIGHT,
    LEARNING_RATE,
    build_experiment_model,
    evaluate_pairs,
    factorized_record_targets,
    fingerprint,
    train_seed,
)
from scripts.context_heldout_composition_experiment import (
    HELDOUT_BY_SEED,
    MIN_ACCURACY,
    SEEDS,
    make_training_batch,
    split_factor_combinations,
)
from scripts.context_lcsi_heldout_composition_experiment import (
    ROLE_SCHEDULE,
    _update_batch_tensor_digest,
    _update_framed_digest,
)


def pcgrad_combine(main_grad, auxiliary_grad, eps=1e-12):
    """Return g_main + projected(g_aux), preserving main descent direction."""
    if main_grad is None and auxiliary_grad is None:
        return None, False, None
    if main_grad is None:
        return auxiliary_grad, False, None
    if auxiliary_grad is None:
        return main_grad, False, None
    dot = torch.sum(main_grad * auxiliary_grad)
    main_sq = torch.sum(main_grad * main_grad)
    cosine_denom = torch.linalg.vector_norm(main_grad) * torch.linalg.vector_norm(auxiliary_grad)
    cosine = float(dot / cosine_denom) if float(cosine_denom) > 0 else None
    conflict = float(dot) < 0.0
    projected = auxiliary_grad
    if conflict and float(main_sq) > eps:
        projected = auxiliary_grad - (dot / main_sq) * main_grad
    return main_grad + projected, conflict, cosine


def _forward_losses(model, batch):
    (input_ids, labels, context_ids, context_types), _, _ = batch
    state_vectors, state_mask = model.encode_cognitive_state_records(
        context_ids.unsqueeze(-1), context_types.unsqueeze(-1),
        torch.ones_like(context_ids.unsqueeze(-1)),
    )
    role_ids = torch.tensor(
        ROLE_SCHEDULE, dtype=torch.long,
    ).unsqueeze(0).expand(input_ids.shape[0], -1)
    output = model(
        input_ids, labels=labels,
        cognitive_state_vectors=state_vectors,
        cognitive_state_mask=state_mask,
        cognitive_state_mode="cross_attention",
        cognitive_state_role_ids=role_ids,
    )
    main_loss = output["loss"]
    task_pos, evidence_pos, task_targets, evidence_targets = factorized_record_targets(
        context_ids, context_types,
    )
    rows = torch.arange(context_ids.shape[0])
    task_logits = model.factorized_value_head(state_vectors[rows, task_pos])
    evidence_logits = model.factorized_value_head(state_vectors[rows, evidence_pos])
    factor_loss = (
        F.cross_entropy(task_logits, task_targets)
        + F.cross_entropy(evidence_logits, evidence_targets)
    ) / 2

    from scripts.context_heldout_composition_experiment import PROMPT, OUTPUT_VALUE_IDS
    content_logits = output["logits"][:, len(PROMPT) - 1, list(OUTPUT_VALUE_IDS)]
    channel_logits = output["logits"][:, len(PROMPT), list(OUTPUT_VALUE_IDS)]
    content_logp = F.log_softmax(content_logits, -1)
    channel_logp = F.log_softmax(channel_logits, -1)
    task_logp = F.log_softmax(task_logits, -1)
    evidence_logp = F.log_softmax(evidence_logits, -1)
    consistency = (
        F.kl_div(content_logp, task_logp.exp(), reduction="batchmean")
        + F.kl_div(task_logp, content_logp.exp(), reduction="batchmean")
        + F.kl_div(channel_logp, evidence_logp.exp(), reduction="batchmean")
        + F.kl_div(evidence_logp, channel_logp.exp(), reduction="batchmean")
    ) / 4
    auxiliary_loss = AUXILIARY_WEIGHT * factor_loss + (
        AUXILIARY_WEIGHT * CONSISTENCY_WEIGHT * consistency
    )
    return main_loss, auxiliary_loss


def train_pcgrad(seed, heldout, *, steps, initial_state_dict):
    torch.manual_seed(seed)
    model = build_experiment_model(seed)
    model.load_state_dict(initial_state_dict, strict=True)
    initial_fingerprint = fingerprint(model)
    initial_head = {
        name: parameter.detach().clone()
        for name, parameter in model.factorized_value_head.named_parameters()
    }
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=0.0)
    generator = torch.Generator().manual_seed(seed + 1)
    schedule_digest = hashlib.sha256()
    _update_framed_digest(schedule_digest, {
        "kind": "factorized_schedule",
        "seed": seed,
        "heldout": [list(pair) for pair in heldout],
        "steps": steps,
        "role_schedule": list(ROLE_SCHEDULE),
        "learning_rate": LEARNING_RATE,
        "treatment_variable": "factorized_auxiliary_loss_weight",
    })

    shared = [
        (name, parameter) for name, parameter in model.named_parameters()
        if parameter.requires_grad and not name.startswith("factorized_value_head.")
    ]
    head = list(model.factorized_value_head.named_parameters())
    head_parameters = [parameter for _, parameter in head]
    conflict_steps = 0
    cosine_values = []
    projection_norm_ratios = []

    for _ in range(steps):
        batch, rows, permutations = make_training_batch(heldout, generator)
        (input_ids, labels, context_ids, context_types) = batch
        for name, tensor in (
            ("input_ids", input_ids), ("labels", labels),
            ("context_ids", context_ids), ("context_types", context_types),
        ):
            _update_batch_tensor_digest(schedule_digest, name, tensor)
        _update_framed_digest(schedule_digest, {
            "kind": "batch_order", "rows": rows, "permutations": permutations,
        })

        optimizer.zero_grad(set_to_none=True)
        model.train()
        main_loss, auxiliary_loss = _forward_losses(model, batch)
        shared_parameters = [parameter for _, parameter in shared]
        main_grads = torch.autograd.grad(
            main_loss, shared_parameters, retain_graph=True, allow_unused=True,
        )
        auxiliary_grads = torch.autograd.grad(
            auxiliary_loss, shared_parameters, retain_graph=True, allow_unused=True,
        )
        head_grads = torch.autograd.grad(
            auxiliary_loss, head_parameters, allow_unused=True,
        )

        for (_, parameter), main_grad, auxiliary_grad in zip(
            shared, main_grads, auxiliary_grads,
        ):
            combined, conflict, cosine = pcgrad_combine(main_grad, auxiliary_grad)
            parameter.grad = combined
            conflict_steps += int(conflict)
            if cosine is not None:
                cosine_values.append(cosine)
            if main_grad is not None and auxiliary_grad is not None:
                main_norm = torch.linalg.vector_norm(main_grad)
                aux_norm = torch.linalg.vector_norm(auxiliary_grad)
                if float(main_norm) > 0:
                    projection_norm_ratios.append(float(aux_norm / main_norm))

        for (_, parameter), gradient in zip(head, head_grads):
            parameter.grad = None if gradient is None else gradient.detach().clone()

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

    head_changed = any(
        not torch.equal(initial_head[name], parameter.detach())
        for name, parameter in head
    )
    model.eval()
    return model, {
        "seed": seed,
        "steps": steps,
        "initial_parameter_fingerprint": initial_fingerprint,
        "final_parameter_fingerprint": fingerprint(model),
        "training_batch_schedule_sha256": schedule_digest.hexdigest(),
        "pcgrad_conflict_parameter_step_count": conflict_steps,
        "pcgrad_mean_preprojection_cosine": (
            statistics.mean(cosine_values) if cosine_values else None
        ),
        "pcgrad_min_preprojection_cosine": min(cosine_values) if cosine_values else None,
        "auxiliary_to_main_gradient_norm_ratio_mean": (
            statistics.mean(projection_norm_ratios) if projection_norm_ratios else None
        ),
        "factorized_head_parameters_changed": head_changed,
    }


def run(*, steps=1200, seeds=SEEDS):
    if steps <= 0 or not seeds:
        raise ValueError("steps and seeds must be positive/non-empty")
    torch.set_num_threads(1)
    rows = []
    for seed in seeds:
        heldout = HELDOUT_BY_SEED[SEEDS.index(seed)]
        template = build_experiment_model(seed)
        initial_state = {
            name: tensor.detach().clone()
            for name, tensor in template.state_dict().items()
        }
        shared_initial_fingerprint = fingerprint(template)
        del template

        baseline, baseline_training = train_seed(
            seed, heldout, steps=steps, auxiliary_weight=0.0,
            initial_state_dict=initial_state,
        )
        raw, raw_training = train_seed(
            seed, heldout, steps=steps, auxiliary_weight=AUXILIARY_WEIGHT,
            initial_state_dict=initial_state,
        )
        pcgrad, pcgrad_training = train_pcgrad(
            seed, heldout, steps=steps, initial_state_dict=initial_state,
        )
        train_pairs, heldout_pairs = split_factor_combinations(heldout)
        baseline_heldout = evaluate_pairs(baseline, heldout_pairs)
        raw_heldout = evaluate_pairs(raw, heldout_pairs)
        pcgrad_heldout = evaluate_pairs(pcgrad, heldout_pairs)
        baseline_seen = evaluate_pairs(baseline, train_pairs)
        raw_seen = evaluate_pairs(raw, train_pairs)
        pcgrad_seen = evaluate_pairs(pcgrad, train_pairs)
        rows.append({
            "seed": seed,
            "shared_initial_fingerprint": shared_initial_fingerprint,
            "initialization_identical": all(
                item["initial_parameter_fingerprint"] == shared_initial_fingerprint
                for item in (baseline_training, raw_training, pcgrad_training)
            ),
            "training_schedules_identical": (
                baseline_training["training_batch_schedule_sha256"]
                == raw_training["training_batch_schedule_sha256"]
                == pcgrad_training["training_batch_schedule_sha256"]
            ),
            "baseline": {"training": baseline_training, "heldout": baseline_heldout, "seen": baseline_seen},
            "raw_auxiliary": {"training": raw_training, "heldout": raw_heldout, "seen": raw_seen},
            "pcgrad": {"training": pcgrad_training, "heldout": pcgrad_heldout, "seen": pcgrad_seen},
            "paired_joint_accuracy_delta_pcgrad_vs_raw": (
                pcgrad_heldout["joint_accuracy"] - raw_heldout["joint_accuracy"]
            ),
            "paired_joint_accuracy_delta_pcgrad_vs_baseline": (
                pcgrad_heldout["joint_accuracy"] - baseline_heldout["joint_accuracy"]
            ),
        })

    pcgrad_metrics = [row["pcgrad"]["heldout"] for row in rows]
    raw_metrics = [row["raw_auxiliary"]["heldout"] for row in rows]
    baseline_metrics = [row["baseline"]["heldout"] for row in rows]
    deltas = [row["paired_joint_accuracy_delta_pcgrad_vs_raw"] for row in rows]
    gates = {
        "all_seed_initializations_identical": all(row["initialization_identical"] for row in rows),
        "all_seed_training_schedules_identical": all(row["training_schedules_identical"] for row in rows),
        "pcgrad_projection_exercised_all_seeds": all(
            row["pcgrad"]["training"]["pcgrad_conflict_parameter_step_count"] > 0
            for row in rows
        ),
        "pcgrad_head_updated_all_seeds": all(
            row["pcgrad"]["training"]["factorized_head_parameters_changed"] for row in rows
        ),
        "pcgrad_outputs_well_formed_all_seeds": all(
            metric["format_accuracy"] == 1.0 for metric in pcgrad_metrics
        ),
        "pcgrad_heldout_joint_min_at_least_threshold": min(
            metric["joint_accuracy"] for metric in pcgrad_metrics
        ) >= MIN_ACCURACY,
        "pcgrad_paired_mean_delta_vs_raw_positive": statistics.mean(deltas) > 0,
    }
    return {
        "schema_version": 1,
        "experiment": "paired main-only vs raw auxiliary vs PCGrad factorized composition",
        "scope": "synthetic held-out composition mechanism evidence only; not natural-language evidence",
        "treatment": {
            "auxiliary_weight": AUXILIARY_WEIGHT,
            "consistency_weight": AUXILIARY_WEIGHT * CONSISTENCY_WEIGHT,
            "pcgrad_projection": "project auxiliary gradient off main gradient when dot product is negative",
            "factorized_head_gradient": "auxiliary gradient only; not projected against a main gradient that does not exist",
        },
        "seeds": list(seeds),
        "steps_per_arm_per_seed": steps,
        "aggregate": {
            "baseline_heldout_joint_mean": statistics.mean(x["joint_accuracy"] for x in baseline_metrics),
            "raw_auxiliary_heldout_joint_mean": statistics.mean(x["joint_accuracy"] for x in raw_metrics),
            "pcgrad_heldout_joint_mean": statistics.mean(x["joint_accuracy"] for x in pcgrad_metrics),
            "pcgrad_heldout_joint_min": min(x["joint_accuracy"] for x in pcgrad_metrics),
            "pcgrad_vs_raw_paired_joint_delta_mean": statistics.mean(deltas),
            "pcgrad_vs_raw_paired_joint_delta_min": min(deltas),
        },
        "acceptance_gates": gates,
        "failed_acceptance_gates": [name for name, passed in gates.items() if not passed],
        "per_seed": rows,
    }


def main(output_path, steps):
    result = run(steps=steps)
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps({
        "aggregate": result["aggregate"],
        "failed_acceptance_gates": result["failed_acceptance_gates"],
        "output": str(path),
    }, indent=2))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="artifacts/context_factorized_pcgrad_experiment.json")
    parser.add_argument("--steps", type=int, default=1200)
    args = parser.parse_args()
    main(args.output, args.steps)
