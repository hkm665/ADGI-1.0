"""Measure main-task vs factorized auxiliary gradient interference.

This is a diagnostic only: it does not alter the training objective, optimizer,
model weights, or inference path. Synthetic held-out composition evidence only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import statistics
from pathlib import Path

import torch

from scripts.context_factorized_composition_experiment import (
    AUXILIARY_WEIGHT,
    CONSISTENCY_WEIGHT,
    build_experiment_model,
    factorized_record_targets,
    train_seed,
)
from scripts.context_heldout_composition_experiment import (
    HELDOUT_BY_SEED,
    SEEDS,
    make_training_batch,
    PROMPT,
    OUTPUT_VALUE_IDS,
)


def _group_for_parameter(name: str) -> str:
    if name.startswith("layers."):
        parts = name.split(".")
        return ".".join(parts[:2]) if len(parts) > 2 else "layers"
    if name.startswith("token_embedding"):
        return "token_embedding"
    if name.startswith("context_type_embedding") or name.startswith("context_"):
        return "context_encoding"
    if name.startswith("lcsi"):
        return "lcsi"
    if name.startswith("lm_head"):
        return "lm_head"
    return "other"


def _vector_metrics(main: torch.Tensor, auxiliary: torch.Tensor) -> dict:
    main_norm = float(torch.linalg.vector_norm(main))
    auxiliary_norm = float(torch.linalg.vector_norm(auxiliary))
    dot = float(torch.dot(main, auxiliary))
    denominator = main_norm * auxiliary_norm
    cosine = dot / denominator if denominator > 0 else None
    return {
        "main_gradient_norm": main_norm,
        "auxiliary_gradient_norm": auxiliary_norm,
        "auxiliary_to_main_norm_ratio": auxiliary_norm / main_norm if main_norm > 0 else None,
        "cosine_similarity": cosine,
        "conflicting_direction": cosine is not None and cosine < 0.0,
    }


def _losses(model, batch):
    (input_ids, labels, context_ids, context_types), _, _ = batch
    state_vectors, state_mask = model.encode_cognitive_state_records(
        context_ids.unsqueeze(-1), context_types.unsqueeze(-1),
        torch.ones_like(context_ids.unsqueeze(-1)),
    )
    model.train()
    output = model(
        input_ids, labels=labels,
        cognitive_state_vectors=state_vectors,
        cognitive_state_mask=state_mask,
        cognitive_state_mode="cross_attention",
        cognitive_state_role_ids=torch.tensor(
            [0, 0, 1, 2, 0][:input_ids.shape[1]], dtype=torch.long,
        ).unsqueeze(0).expand(input_ids.shape[0], -1),
    )
    main_loss = output["loss"]
    tp, ep, tt, et = factorized_record_targets(context_ids, context_types)
    batch_indices = torch.arange(context_ids.shape[0])
    task_logits = model.factorized_value_head(state_vectors[batch_indices, tp])
    evidence_logits = model.factorized_value_head(state_vectors[batch_indices, ep])
    factor_loss = (
        torch.nn.functional.cross_entropy(task_logits, tt)
        + torch.nn.functional.cross_entropy(evidence_logits, et)
    ) / 2

    # Match the same decoder slots and auxiliary distributions as the training experiment.
    content_logits = output["logits"][:, len(PROMPT) - 1, list(OUTPUT_VALUE_IDS)]
    channel_logits = output["logits"][:, len(PROMPT), list(OUTPUT_VALUE_IDS)]
    content_logp = torch.nn.functional.log_softmax(content_logits, -1)
    channel_logp = torch.nn.functional.log_softmax(channel_logits, -1)
    task_logp = torch.nn.functional.log_softmax(task_logits, -1)
    evidence_logp = torch.nn.functional.log_softmax(evidence_logits, -1)
    consistency = (
        torch.nn.functional.kl_div(content_logp, task_logp.exp(), reduction="batchmean")
        + torch.nn.functional.kl_div(task_logp, content_logp.exp(), reduction="batchmean")
        + torch.nn.functional.kl_div(channel_logp, evidence_logp.exp(), reduction="batchmean")
        + torch.nn.functional.kl_div(evidence_logp, channel_logp.exp(), reduction="batchmean")
    ) / 4
    # Include the exact training coefficients so norm ratios describe the gradient actually added to the optimizer step.
    auxiliary_loss = AUXILIARY_WEIGHT * factor_loss + AUXILIARY_WEIGHT * CONSISTENCY_WEIGHT * consistency
    return main_loss, factor_loss, consistency, auxiliary_loss


def gradient_report(model, batch, stage: str) -> dict:
    named = [
        (name, parameter) for name, parameter in model.named_parameters()
        if parameter.requires_grad and not name.startswith("factorized_value_head.")
    ]
    parameters = [parameter for _, parameter in named]
    main_loss, factor_loss, consistency_loss, auxiliary_loss = _losses(model, batch)

    main_grads = torch.autograd.grad(main_loss, parameters, retain_graph=True, allow_unused=True)
    factor_grads = torch.autograd.grad(factor_loss, parameters, retain_graph=True, allow_unused=True)
    consistency_grads = torch.autograd.grad(consistency_loss, parameters, retain_graph=True, allow_unused=True)
    auxiliary_grads = torch.autograd.grad(auxiliary_loss, parameters, allow_unused=True)

    def flatten(grads):
        return torch.cat([
            (torch.zeros_like(parameter) if grad is None else grad).detach().reshape(-1)
            for parameter, grad in zip(parameters, grads)
        ])

    main_vector = flatten(main_grads)
    auxiliary_vector = flatten(auxiliary_grads)
    grouped = {}
    per_parameter = []
    for (name, parameter), main_grad, aux_grad in zip(named, main_grads, auxiliary_grads):
        if main_grad is None or aux_grad is None:
            continue
        group = _group_for_parameter(name)
        slot = grouped.setdefault(group, {"main": [], "auxiliary": [], "negative_dot_parameter_tensors": 0, "overlap_parameter_tensors": 0})
        slot["main"].append(main_grad.detach().reshape(-1))
        slot["auxiliary"].append(aux_grad.detach().reshape(-1))
        tensor_dot = float(torch.sum(main_grad.detach() * aux_grad.detach()))
        slot["overlap_parameter_tensors"] += 1
        slot["negative_dot_parameter_tensors"] += int(tensor_dot < 0.0)
        per_parameter.append({"name": name, "dot": tensor_dot})

    group_metrics = {}
    for group, values in grouped.items():
        metric = _vector_metrics(torch.cat(values["main"]), torch.cat(values["auxiliary"]))
        metric["negative_dot_parameter_tensor_fraction"] = (
            values["negative_dot_parameter_tensors"] / values["overlap_parameter_tensors"]
        )
        metric["overlap_parameter_tensor_count"] = values["overlap_parameter_tensors"]
        group_metrics[group] = metric

    return {
        "stage": stage,
        "losses": {
            "main": float(main_loss.detach()),
            "factor": float(factor_loss.detach()),
            "consistency": float(consistency_loss.detach()),
            "auxiliary_combined": float(auxiliary_loss.detach()),
        },
        "combined_auxiliary_vs_main": _vector_metrics(main_vector, auxiliary_vector),
        "factor_vs_main": _vector_metrics(flatten(main_grads), flatten(factor_grads)),
        "consistency_vs_main": _vector_metrics(flatten(main_grads), flatten(consistency_grads)),
        "per_parameter_group": group_metrics,
        "shared_trainable_parameter_count": len(named),
        "shared_parameter_numel": int(sum(parameter.numel() for parameter in parameters)),
    }


def run(*, steps=1200, seeds=SEEDS):
    if steps <= 0 or not seeds:
        raise ValueError("steps and seeds must be positive/non-empty")
    torch.set_num_threads(1)
    rows = []
    for seed in seeds:
        heldout = HELDOUT_BY_SEED[SEEDS.index(seed)]
        template = build_experiment_model(seed)
        initial_state = {name: value.detach().clone() for name, value in template.state_dict().items()}
        del template
        generator = torch.Generator().manual_seed(seed + 1)
        fixed_batch = make_training_batch(heldout, generator)
        initial_model = build_experiment_model(seed)
        initial_model.load_state_dict(initial_state, strict=True)
        initial_report = gradient_report(initial_model, fixed_batch, "initialization")
        del initial_model

        trained_model, training = train_seed(
            seed, heldout, steps=steps, auxiliary_weight=AUXILIARY_WEIGHT,
            initial_state_dict=initial_state,
        )
        trained_report = gradient_report(trained_model, fixed_batch, "after_auxiliary_training")
        rows.append({
            "seed": seed,
            "heldout_matching": [list(pair) for pair in heldout],
            "steps": steps,
            "training_schedule_sha256": training["training_batch_schedule_sha256"],
            "initial_gradient_diagnostic": initial_report,
            "trained_gradient_diagnostic": trained_report,
            "factorized_training_last_step_losses": training["last_step_losses"],
        })

    final_cosines = [
        row["trained_gradient_diagnostic"]["combined_auxiliary_vs_main"]["cosine_similarity"]
        for row in rows
    ]
    final_ratios = [
        row["trained_gradient_diagnostic"]["combined_auxiliary_vs_main"]["auxiliary_to_main_norm_ratio"]
        for row in rows
    ]
    aggregate = {
        "trained_gradient_cosine_mean": statistics.mean(x for x in final_cosines if x is not None),
        "trained_gradient_cosine_min": min(x for x in final_cosines if x is not None),
        "trained_auxiliary_to_main_norm_ratio_mean": statistics.mean(x for x in final_ratios if x is not None),
        "trained_auxiliary_to_main_norm_ratio_max": max(x for x in final_ratios if x is not None),
        "seeds_with_negative_combined_gradient_cosine": sum(x is not None and x < 0 for x in final_cosines),
    }
    return {
        "schema_version": 1,
        "experiment": "factorized auxiliary vs main-task gradient interference diagnostic",
        "scope": "synthetic held-out composition mechanism diagnostic only; not natural-language evidence",
        "treatment": {
            "auxiliary_weight": AUXILIARY_WEIGHT,
            "consistency_weight": AUXILIARY_WEIGHT * CONSISTENCY_WEIGHT,
            "training_objective_changed": False,
            "inference_path_changed": False,
            "gradient_protection_applied": False,
        },
        "seeds": list(seeds),
        "steps_per_seed": steps,
        "aggregate": aggregate,
        "per_seed": rows,
        "provenance": {
            "torch_version": str(torch.__version__),
            "python_version": os.sys.version,
            "github_run_id": os.environ.get("GITHUB_RUN_ID"),
            "github_sha": os.environ.get("GITHUB_SHA"),
            "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        },
    }


def main(output_path, steps):
    result = run(steps=steps)
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps({"aggregate": result["aggregate"], "output": str(path)}, indent=2))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="artifacts/context_factorized_gradient_conflict.json")
    parser.add_argument("--steps", type=int, default=1200)
    args = parser.parse_args()
    main(args.output, args.steps)
