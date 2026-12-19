"""Three-arm factorized-objective gradient and clipping diagnostic.

This is a research-only diagnostic. It does not change the production training
path or the existing factorized-composition acceptance criteria.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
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
)
from scripts.context_heldout_composition_experiment import (
    SEEDS, HELDOUT_BY_SEED, STEPS, MIN_ACCURACY, PROMPT,
    VALUE_CONTEXT_IDS, OUTPUT_VALUE_IDS, make_training_batch, split_factor_combinations,
)
from scripts.context_lcsi_heldout_composition_experiment import ROLE_SCHEDULE


ARMS = ("language_only", "factor_ce_only", "consistency_only")


def _norm(grads):
    terms = [g.detach().float().pow(2).sum() for g in grads if g is not None]
    return math.sqrt(float(torch.stack(terms).sum())) if terms else 0.0


def _cosine(left, right):
    pairs = [(a.detach().float().reshape(-1), b.detach().float().reshape(-1))
             for a, b in zip(left, right) if a is not None and b is not None]
    if not pairs:
        return None
    a = torch.cat([x for x, _ in pairs])
    b = torch.cat([y for _, y in pairs])
    denom = torch.linalg.vector_norm(a) * torch.linalg.vector_norm(b)
    if float(denom) == 0.0:
        return None
    return float(torch.dot(a, b) / denom)


def _shared_parameters(model):
    # Exclude the experiment-only value head; retain the shared Transformer,
    # LCSI record encoder/cross-attention and token/readout parameters.
    return [(name, p) for name, p in model.named_parameters()
            if not name.startswith("factorized_value_head.") and p.requires_grad]


def _gradients(loss, params, *, retain_graph=True):
    return torch.autograd.grad(loss, [p for _, p in params],
                               retain_graph=retain_graph, allow_unused=True)


def _losses(model, x, labels, context_ids, context_types):
    # Set module mode before record encoding so any encoder-side dropout or
    # training-mode behavior is included consistently in the forward pass.
    model.train()
    ids = context_ids.unsqueeze(-1)
    types = context_types.unsqueeze(-1)
    mask = torch.ones_like(ids, dtype=torch.long)
    vectors, state_mask = model.encode_cognitive_state_records(ids, types, mask)
    out = model(
        x, labels=labels, cognitive_state_vectors=vectors,
        cognitive_state_mask=state_mask, cognitive_state_mode="cross_attention",
        cognitive_state_role_ids=torch.tensor(
            [ROLE_SCHEDULE] * x.shape[0], dtype=torch.long, device=x.device
        ),
    )
    main = out["loss"]
    tp, ep, tt, et = factorized_record_targets(context_ids, context_types)
    bi = torch.arange(context_ids.shape[0], device=context_ids.device)
    task_logits = model.factorized_value_head(vectors[bi, tp])
    evidence_logits = model.factorized_value_head(vectors[bi, ep])
    factor = (F.cross_entropy(task_logits, tt) +
              F.cross_entropy(evidence_logits, et)) / 2

    content_logits = out["logits"][:, len(PROMPT) - 1, list(OUTPUT_VALUE_IDS)]
    channel_logits = out["logits"][:, len(PROMPT), list(OUTPUT_VALUE_IDS)]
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
    return main, factor, consistency


def _group_name(parameter_name):
    if parameter_name.startswith("layers."):
        return "transformer_layer_" + parameter_name.split(".", 2)[1]
    if parameter_name.startswith(("token_embedding.", "context_type_embedding.")):
        return "token_and_context_embeddings"
    if parameter_name.startswith("cognitive_state_"):
        return "lcsi_record_and_cross_attention"
    if parameter_name.startswith(("lm_head.", "final_norm.")):
        return "language_readout"
    return "other_shared"


def _group_gradient_metrics(named_params, main_grads, aux_grads):
    grouped = {}
    for (name, _), main_grad, aux_grad in zip(named_params, main_grads, aux_grads):
        key = _group_name(name)
        entry = grouped.setdefault(key, {"main": [], "aux": []})
        entry["main"].append(main_grad)
        entry["aux"].append(aux_grad)
    return {
        key: {
            "main_gradient_norm": _norm(values["main"]),
            "auxiliary_gradient_norm": _norm(values["aux"]),
            "main_auxiliary_gradient_cosine": _cosine(values["main"], values["aux"]),
        }
        for key, values in grouped.items()
    }


def _group_parameter_norms(named_params):
    grouped = {}
    for name, parameter in named_params:
        grouped.setdefault(_group_name(name), []).append(parameter.grad)
    return {key: _norm(grads) for key, grads in grouped.items()}


def train_arm(seed, heldout, arm, *, steps=STEPS, initial_state=None):
    if arm not in ARMS or steps < 2:
        raise ValueError("arm must be one of the registered arms and steps >= 2")
    torch.manual_seed(seed)
    model = build_experiment_model(seed)
    if initial_state is not None:
        model.load_state_dict(initial_state, strict=True)
    initial_fingerprint = fingerprint(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=0.0)
    generator = torch.Generator().manual_seed(seed + 1)
    shared = _shared_parameters(model)
    shared_params = [p for _, p in shared]
    snapshots = {}
    snapshot_steps = sorted(set((1, max(1, steps // 2), steps)))
    schedule = hashlib.sha256()
    train_pairs, heldout_pairs = split_factor_combinations(heldout)

    for step in range(1, steps + 1):
        (x, labels, context_ids, context_types), rows, perms = make_training_batch(heldout, generator)
        for tensor in (x, labels, context_ids, context_types):
            schedule.update(str((tuple(tensor.shape), str(tensor.dtype))).encode())
            schedule.update(tensor.detach().cpu().contiguous().numpy().tobytes())
        schedule.update(json.dumps({"rows": rows, "permutations": perms},
                                   sort_keys=True).encode())
        optimizer.zero_grad(set_to_none=True)
        main, factor, consistency = _losses(model, x, labels, context_ids, context_types)
        aux = (factor if arm == "factor_ce_only" else
               CONSISTENCY_WEIGHT * consistency if arm == "consistency_only" else
               factor.new_zeros(()))
        optimized_aux = AUXILIARY_WEIGHT * aux if arm != "language_only" else factor.new_zeros(())
        total = main + optimized_aux

        if step in snapshot_steps:
            g_main = _gradients(main, shared)
            g_aux = (_gradients(optimized_aux, shared) if arm != "language_only"
                     else tuple(None for _ in shared))
            factor_head_params = [(name, parameter) for name, parameter in model.named_parameters()
                                  if name.startswith("factorized_value_head.")]
            factor_head_grads = (_gradients(optimized_aux, factor_head_params)
                                 if arm != "language_only" else tuple(None for _ in factor_head_params))
            snapshots[str(step)] = {
                "main_loss": float(main.detach()),
                "factor_ce_loss": float(factor.detach()),
                "consistency_kl_loss": float(consistency.detach()),
                "raw_auxiliary_loss": float(aux.detach()),
                "optimized_auxiliary_loss": float(optimized_aux.detach()),
                "factorized_value_head_aux_gradient_norm": _norm(factor_head_grads),
                "total_loss": float(total.detach()),
                "shared_main_gradient_norm": _norm(g_main),
                "shared_aux_gradient_norm": _norm(g_aux),
                "shared_main_aux_gradient_cosine": _cosine(g_main, g_aux),
                "shared_gradient_groups": _group_gradient_metrics(shared, g_main, g_aux),
            }

        total.backward()
        pre_clip = _norm([p.grad for p in shared_params])
        pre_clip_groups = _group_parameter_norms(shared)
        all_pre_clip = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        post_clip = _norm([p.grad for p in shared_params])
        post_clip_groups = _group_parameter_norms(shared)
        optimizer.step()
        if step in snapshot_steps:
            snapshots[str(step)].update({
                "global_preclip_total_gradient_norm": float(all_pre_clip),
                "shared_gradient_norm_before_global_clip": pre_clip,
                "shared_gradient_norm_after_global_clip": post_clip,
                "shared_gradient_clip_scale": post_clip / pre_clip if pre_clip else 1.0,
                "shared_gradient_groups_before_global_clip": pre_clip_groups,
                "shared_gradient_groups_after_global_clip": post_clip_groups,
            })

    model.eval()
    heldout = evaluate_pairs(model, split_factor_combinations(heldout)[1])
    seen = evaluate_pairs(model, train_pairs)
    return {
        "seed": seed, "arm": arm, "steps": steps,
        "initial_parameter_fingerprint": initial_fingerprint,
        "training_schedule_sha256": schedule.hexdigest(),
        "snapshots": snapshots, "heldout": heldout, "seen": seen,
    }


def run(output_path, steps=STEPS):
    rows = []
    for seed, heldout in zip(SEEDS, HELDOUT_BY_SEED):
        template = build_experiment_model(seed)
        state = {name: value.detach().clone() for name, value in template.state_dict().items()}
        del template
        arms = [train_arm(seed, heldout, arm, steps=steps, initial_state=state) for arm in ARMS]
        rows.append({"seed": seed, "arms": {row["arm"]: row for row in arms},
                     "same_initialization": len({row["initial_parameter_fingerprint"] for row in arms}) == 1,
                     "same_training_batches": len({row["training_schedule_sha256"] for row in arms}) == 1})
    aggregates = {}
    for arm in ARMS:
        scores = [row["arms"][arm]["heldout"] for row in rows]
        aggregates[arm] = {
            "content_mean": statistics.mean(s["content_accuracy"] for s in scores),
            "content_min": min(s["content_accuracy"] for s in scores),
            "channel_mean": statistics.mean(s["channel_accuracy"] for s in scores),
            "channel_min": min(s["channel_accuracy"] for s in scores),
            "joint_mean": statistics.mean(s["joint_accuracy"] for s in scores),
            "joint_min": min(s["joint_accuracy"] for s in scores),
            "seen_joint_min": min(row["arms"][arm]["seen"]["joint_accuracy"] for row in rows),
            "paired_joint_delta_by_seed_vs_language_only": [
                row["arms"][arm]["heldout"]["joint_accuracy"]
                - row["arms"]["language_only"]["heldout"]["joint_accuracy"] for row in rows
            ],
        }
    gates = {
        "same_initialization_all_seeds": all(row["same_initialization"] for row in rows),
        "same_training_batches_all_seeds": all(row["same_training_batches"] for row in rows),
        "all_arms_holdout_joint_min_at_least_0_95": all(
            aggregates[arm]["joint_min"] >= MIN_ACCURACY for arm in ARMS
        ),
    }
    result = {
        "schema": "adgi-factorized-objective-three-arm-gradient-diagnostic-v1",
        "scope": "synthetic mechanism diagnostic only; not natural-language capability evidence",
        "seeds": list(SEEDS), "steps_per_arm_per_seed": steps,
        "arms": list(ARMS), "auxiliary_weight": AUXILIARY_WEIGHT,
        "consistency_weight_multiplier": CONSISTENCY_WEIGHT,
        "global_gradient_clip_norm": 1.0,
        "per_seed": rows, "aggregate": aggregates,
        "acceptance_gates": gates,
        "failed_acceptance_gates": [key for key, value in gates.items() if not value],
    }
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps({"output": str(path), "aggregates": aggregates,
                      "failed_acceptance_gates": result["failed_acceptance_gates"]}, indent=2))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="artifacts/factorized_objective_three_arm_gradient_diagnostic.json")
    parser.add_argument("--steps", type=int, default=STEPS)
    args = parser.parse_args()
    result = run(args.output, args.steps)
    raise SystemExit(1 if result["failed_acceptance_gates"] else 0)
