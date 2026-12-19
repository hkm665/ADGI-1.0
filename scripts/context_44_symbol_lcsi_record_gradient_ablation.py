"""Synthetic LCSI record-encoder comparison using the real Native cross-attention path.

Compares the existing typed-record masked-mean encoder against a shared
Transformer record encoder. Both arms use actual LCSI cross-attention in the
query Transformer and the same pointer-copy evaluation contract.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import random
import statistics
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from adgi.native_transformer import NativeTransformerConfig, build_model
from adgi.native_training import configure_native_lcsi_trainability
from scripts.context_44_symbol_pointer_factorial import (
    ALL_KEYS, TRAIN_KEYS, HELDOUT_KEYS, EXCLUDED_PAIRS, VOCAB_SIZE, DIMENSION,
    build_seed_data, _prompt_ids, build_schedule, _sha, _tensor_digest,
    _derangement, _inventory_audit,
)

SEEDS = (210011, 220003, 230017, 240019, 250007)
STEPS = 600
MEMORY_CHANNEL_ID = 3
ENCODER_MODES = ("legacy_lcsi_record_encoder", "shared_transformer_record_encoder", "shared_transformer_record_encoder_stopgrad")


def _all_true_boolean_gates(checks: dict, required: tuple[str, ...]) -> bool:
    """Require named semantic gates to be actual True booleans.

    Numeric diagnostics (e.g. a zero score delta) must never be folded into
    gate aggregation through Python truthiness.
    """
    return all(
        isinstance(checks.get(name), bool) and checks[name]
        for name in required
    )


def _module_digest(module) -> str:
    rows = []
    for name, value in list(module.named_parameters()) + list(module.named_buffers()):
        rows.append((name, _tensor_digest(value)))
    return _sha(rows)


def _parameter_delta_norm(initial: dict[str, torch.Tensor], model, predicate) -> float:
    total = 0.0
    for name, parameter in model.named_parameters():
        if predicate(name):
            delta = parameter.detach().cpu() - initial[name].cpu()
            total += float(delta.square().sum().item())
    return math.sqrt(total)


def _build_model(seed: int):
    torch.manual_seed(seed)
    model = build_model(NativeTransformerConfig(
        vocab_size=VOCAB_SIZE,
        d_model=DIMENSION,
        n_layers=1,
        n_heads=4,
        n_kv_heads=2,
        d_ff=64,
        max_seq_len=8,
        dropout=0.0,
        context_types=6,
        tie_embeddings=False,
        enable_lcsi=True,
        enable_lcsi_role_conditioning=False,
        enable_lcsi_role_output_readout=False,
    ))
    trainability = configure_native_lcsi_trainability(model)
    # The query Transformer is trainable in both arms. In the new arm the same
    # physical block also encodes memory-record addresses before LCSI reading.
    for parameter in model.layers.parameters():
        parameter.requires_grad_(True)
    # This experiment fixes the reader mode to real cross-attention; pooled
    # reader parameters are not part of this comparison.
    for layer in model.layers:
        for parameter in layer.cognitive_state_proj.parameters():
            parameter.requires_grad_(False)
        layer.cognitive_state_gate.requires_grad_(False)
    base_parameter_names = set(trainability.get("base_parameter_names", ()))
    trainability["base_trainable_parameter_names"] = sorted(
        name for name, parameter in model.named_parameters()
        if name in base_parameter_names and parameter.requires_grad
    )
    trainability["base_trainable"] = sum(
        parameter.numel() for name, parameter in model.named_parameters()
        if name in base_parameter_names and parameter.requires_grad
    )
    trainability["trainable_parameters"] = sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )
    trainability["frozen_parameters"] = sum(
        parameter.numel() for parameter in model.parameters() if not parameter.requires_grad
    )
    trainability["shared_transformer_layer_parameters"] = sum(
        parameter.numel() for parameter in model.layers.parameters() if parameter.requires_grad
    )
    return model, trainability


class SharedPointerReader(nn.Module):
    def __init__(self, dimension: int):
        super().__init__()
        self.shared_projection = nn.Linear(dimension, dimension, bias=False)
        nn.init.eye_(self.shared_projection.weight)
        self.log_temperature = nn.Parameter(torch.tensor(2.0))

    def cosine_scores(self, query, records):
        q = F.normalize(self.shared_projection(query), dim=-1)
        k = F.normalize(self.shared_projection(records), dim=-1)
        return q @ k.T

    def forward(self, query, records):
        return self.cosine_scores(query, records) * self.log_temperature.exp().clamp(max=40.0)


def _record_inputs(keys, data):
    ids = _prompt_ids(keys, "record", data["record_maps"]).unsqueeze(0)
    types = torch.full_like(ids, MEMORY_CHANNEL_ID)
    mask = torch.ones_like(ids, dtype=torch.bool)
    return ids, types, mask




SCORE_INVARIANCE_ATOL = 1e-5
SCORE_INVARIANCE_RTOL = 1e-6


def _canonical_score_matrix(scores, record_keys):
    """Align score columns by record key, independent of candidate row order."""
    canonical_indices = sorted(
        range(len(record_keys)), key=lambda index: record_keys[index]
    )
    return scores[:, canonical_indices]


def _compare_canonical_score_matrices(left, right):
    """Compare semantic scores with a tight FP tolerance, not byte identity.

    Cross-attention reductions can differ by a few ULPs when candidate rows are
    permuted. Hashes remain useful provenance, but must not be used as an exact
    floating-point invariance gate.
    """
    if left.shape != right.shape:
        return {
            "passed": False,
            "max_abs_delta": None,
            "atol": SCORE_INVARIANCE_ATOL,
            "rtol": SCORE_INVARIANCE_RTOL,
        }
    delta = (left - right).abs()
    max_abs_delta = float(delta.max().item()) if delta.numel() else 0.0
    return {
        "passed": bool(torch.allclose(
            left, right, atol=SCORE_INVARIANCE_ATOL, rtol=SCORE_INVARIANCE_RTOL
        )),
        "max_abs_delta": max_abs_delta,
        "atol": SCORE_INVARIANCE_ATOL,
        "rtol": SCORE_INVARIANCE_RTOL,
    }


def _encode_record_vectors(model, input_ids, type_ids, attention_mask, encoder_mode):
    if encoder_mode == "legacy_lcsi_record_encoder":
        return model.encode_cognitive_state_records(input_ids, type_ids, attention_mask)
    if encoder_mode not in (
        "shared_transformer_record_encoder",
        "shared_transformer_record_encoder_stopgrad",
    ):
        raise ValueError(f"unknown LCSI record encoder mode: {encoder_mode}")

    batch, records, tokens = input_ids.shape
    flat_ids = input_ids.reshape(batch * records, tokens)
    flat_types = type_ids.reshape(batch * records, tokens)
    flat_mask = attention_mask.reshape(batch * records, tokens).bool()
    hidden = model.token_embedding(flat_ids) + model.context_type_embedding(flat_types)
    encoded = model.forward_layer_range(
        hidden,
        layer_start=0,
        layer_end=model.config.n_layers,
        attention_mask=flat_mask,
    )["hidden_states"]
    # Retain the existing LCSI private record residual in both arms. The
    # experimental change is the shared Transformer contextualization before
    # the same masked record pooling operation.
    encoded = encoded + model.cognitive_state_record_mlp(
        model.cognitive_state_record_norm(encoded)
    )
    weights = flat_mask.to(encoded.dtype).unsqueeze(-1)
    denominator = weights.sum(dim=1).clamp_min(1.0)
    vectors = (encoded * weights).sum(dim=1) / denominator
    if encoder_mode == "shared_transformer_record_encoder_stopgrad":
        # Same physical Transformer layer and same forward representation as
        # the joint arm, but block gradients originating from the memory-record
        # encoder branch. Query-side Transformer/cross-attention gradients remain.
        vectors = vectors.detach()
    record_mask = flat_mask.any(dim=1)
    return (
        vectors.reshape(batch, records, model.config.d_model),
        record_mask.reshape(batch, records),
    )


def _query_states(model, query_ids, record_vectors, record_mask):
    query_mask = torch.ones_like(query_ids, dtype=torch.bool)
    expanded_vectors = record_vectors.expand(query_ids.shape[0], -1, -1)
    expanded_mask = record_mask.expand(query_ids.shape[0], -1)
    result = model.forward_layer_range(
        model.token_embedding(query_ids),
        layer_start=0,
        layer_end=model.config.n_layers,
        attention_mask=query_mask,
        cognitive_state_vectors=expanded_vectors,
        cognitive_state_mask=expanded_mask,
        cognitive_state_mode="cross_attention",
    )
    return result["hidden_states"][:, -1, :]


@torch.no_grad()
def _evaluate(model, reader, query_keys, record_keys, record_rhs_ids,
              gold_rhs_map, data, encoder_mode):
    record_ids, type_ids, token_mask = _record_inputs(record_keys, data)
    record_vectors, record_mask = _encode_record_vectors(
        model, record_ids, type_ids, token_mask, encoder_mode
    )
    query_ids = _prompt_ids(query_keys, "query", data["query_maps"])
    query_states = _query_states(model, query_ids, record_vectors, record_mask)
    scores = reader(query_states, record_vectors[0])
    rhs_tensor = torch.tensor(record_rhs_ids, dtype=torch.long)
    key_to_index = {key: index for index, key in enumerate(record_keys)}
    rows = []
    for query_index, query_key in enumerate(query_keys):
        weights = torch.softmax(scores[query_index], dim=-1)
        pointer_index = _stable_argmax_by_key(scores[query_index], record_keys)
        pointer_key = record_keys[pointer_index]
        pointer_rhs = int(rhs_tensor[pointer_index].item())
        gold_index = key_to_index[query_key]
        gold_score = float(scores[query_index, gold_index].item())
        non_gold = scores[query_index].clone()
        non_gold[gold_index] = float("-inf")
        global_margin = gold_score - float(non_gold.max().item())
        same_lhs_indices = [
            index for index, key in enumerate(record_keys)
            if key[:2] == query_key[:2] and key != query_key
        ]
        same_lhs_margin = gold_score - max(
            float(scores[query_index, index].item()) for index in same_lhs_indices
        )
        gold_rhs = int(gold_rhs_map[query_key])
        soft_copy_top1 = _stable_soft_copy_top1(
            weights, record_keys, record_rhs_ids
        )
        rows.append({
            "query_key": list(query_key),
            "pointer_top1_record_index": pointer_index,
            "pointer_top1_key": list(pointer_key),
            "pointer_top1_rhs_id": pointer_rhs,
            "gold_rhs_id": gold_rhs,
            "address_top1_correct": pointer_key == query_key,
            "copy_value_correct": pointer_rhs == gold_rhs,
            "end_to_end_correct": pointer_key == query_key and pointer_rhs == gold_rhs,
            "global_margin": global_margin,
            "same_lhs_slot_margin": same_lhs_margin,
            "soft_copy_distribution_sum": float(weights.sum().item()),
            "pointer_gold_record_mass": float(weights[gold_index].item()),
            "soft_copy_gold_mass": float(sum(float(weights[index].item()) for index, rhs_id in enumerate(record_rhs_ids) if int(rhs_id) == gold_rhs)),
            "soft_copy_top1_rhs_id": int(soft_copy_top1),
            "pointer_copy_top1_id_consistent": pointer_rhs == int(soft_copy_top1),
        })
    canonical_scores = _canonical_score_matrix(
        scores, record_keys
    ).round(decimals=6)
    summary = {
        "address_top1_accuracy": statistics.mean(row["address_top1_correct"] for row in rows),
        "copy_value_accuracy": statistics.mean(row["copy_value_correct"] for row in rows),
        "end_to_end_accuracy": statistics.mean(row["end_to_end_correct"] for row in rows),
        "positive_global_margin_count": sum(row["global_margin"] > 0 for row in rows),
        "global_margin_denominator": len(rows),
        "minimum_global_margin": min(row["global_margin"] for row in rows),
        "positive_same_lhs_margin_count": sum(row["same_lhs_slot_margin"] > 0 for row in rows),
        "same_lhs_margin_denominator": len(rows),
        "minimum_same_lhs_slot_margin": min(row["same_lhs_slot_margin"] for row in rows),
        "canonical_address_scores_sha256": _tensor_digest(canonical_scores),
        "address_score_matrix_sha256": _tensor_digest(scores),
        "soft_copy_distribution_sum_min": min(row["soft_copy_distribution_sum"] for row in rows),
        "soft_copy_distribution_sum_max": max(row["soft_copy_distribution_sum"] for row in rows),
        "failed_address_query_keys": [row["query_key"] for row in rows if not row["address_top1_correct"]],
        "failed_copy_query_keys": [row["query_key"] for row in rows if not row["copy_value_correct"]],
        "nonpositive_global_margin_query_keys": [
            row["query_key"] for row in rows if row["global_margin"] <= 0
        ],
    }
    return {"summary": summary, "rows": rows, "scores": scores}


def _serialize_evaluation(result):
    return {"summary": result["summary"], "rows": result["rows"]}


def _train_one(seed, encoder_mode, schedule, schedule_hashes, *, label_shuffle=False):
    data = build_seed_data(seed)
    torch.manual_seed(seed)
    model, trainability = _build_model(seed)
    reader = SharedPointerReader(model.config.d_model)
    initial_model_sha = _module_digest(model)
    initial_reader_sha = _module_digest(reader)
    initial_parameters = {
        name: parameter.detach().clone()
        for name, parameter in model.named_parameters()
    }
    initial_cross_gates = [
        float(layer.cognitive_state_cross_gate.detach().item())
        for layer in model.layers
    ]
    rng = random.Random(seed + 991_003)
    label_map = list(range(len(TRAIN_KEYS)))
    if label_shuffle:
        label_map = list(_derangement(label_map, rng).values())

    query_ids = _prompt_ids(TRAIN_KEYS, "query", data["query_maps"])
    record_ids, record_types, record_mask = _record_inputs(TRAIN_KEYS, data)
    train_set = set(TRAIN_KEYS)
    optimizer_parameters = [
        parameter
        for parameter in list(model.parameters()) + list(reader.parameters())
        if parameter.requires_grad
    ]
    optimizer = torch.optim.AdamW(
        optimizer_parameters, lr=0.004, weight_decay=0.0
    )
    losses = []
    audit_hashes = []
    for step_index, (query_order, candidate_order) in enumerate(schedule):
        query_keys = [TRAIN_KEYS[index] for index in query_order]
        record_keys = [TRAIN_KEYS[index] for index in candidate_order]
        target_keys = [
            TRAIN_KEYS[label_map[index] if label_shuffle else index]
            for index in query_order
        ]
        if not (
            set(query_keys) <= train_set
            and set(record_keys) <= train_set
            and set(target_keys) <= train_set
        ):
            raise AssertionError("held-out key entered an LCSI optimizer step")
        audit_hashes.append(_sha({
            "step": step_index,
            "queries": [list(key) for key in query_keys],
            "records": [list(key) for key in record_keys],
            "targets": [list(key) for key in target_keys],
        }))
        query_index = torch.tensor(query_order, dtype=torch.long)
        candidate_index = torch.tensor(candidate_order, dtype=torch.long)
        candidate_ids = record_ids[:, candidate_index, :]
        candidate_types = record_types[:, candidate_index, :]
        candidate_mask = record_mask[:, candidate_index, :]
        query_batch = query_ids[query_index]
        inverse_candidate = {
            original: position for position, original in enumerate(candidate_order)
        }
        targets = torch.tensor([
            inverse_candidate[label_map[index] if label_shuffle else index]
            for index in query_order
        ], dtype=torch.long)

        model.train()
        reader.train()
        optimizer.zero_grad(set_to_none=True)
        record_vectors, valid_records = _encode_record_vectors(
            model, candidate_ids, candidate_types, candidate_mask, encoder_mode
        )
        query_vectors = _query_states(
            model, query_batch, record_vectors, valid_records
        )
        scores = reader(query_vectors, record_vectors[0])
        loss = F.cross_entropy(scores, targets)
        if not torch.isfinite(loss):
            raise RuntimeError("non-finite LCSI pointer retrieval loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(optimizer_parameters, 1.0)
        optimizer.step()
        losses.append(float(loss.detach().item()))

    model.eval()
    reader.eval()
    cross_delta = _parameter_delta_norm(
        initial_parameters, model,
        lambda name: "cognitive_state_cross_" in name and not name.endswith("gate"),
    )
    record_delta = _parameter_delta_norm(
        initial_parameters, model,
        lambda name: name.startswith("cognitive_state_record_"),
    )
    transformer_delta = _parameter_delta_norm(
        initial_parameters, model,
        lambda name: name.startswith("layers.") and "cognitive_state_" not in name,
    )
    final_cross_gates = [
        float(layer.cognitive_state_cross_gate.detach().item())
        for layer in model.layers
    ]
    training = {
        "seed": seed,
        "encoder_mode": encoder_mode,
        "label_shuffle": label_shuffle,
        "steps": len(schedule),
        "initial_model_sha256": initial_model_sha,
        "initial_reader_sha256": initial_reader_sha,
        "schedule_step_sha256": list(schedule_hashes),
        "per_step_train_only_audit_sha256": audit_hashes,
        "per_step_train_only_audit_pass_count": len(audit_hashes),
        "per_step_train_only_audit_all_pass": len(audit_hashes) == len(schedule),
        "label_mapping_sha256": _sha(label_map),
        "label_mapping_is_derangement": (
            all(index != label_map[index] for index in range(len(label_map)))
            if label_shuffle else None
        ),
        "loss_first_20": statistics.mean(losses[:min(20, len(losses))]),
        "loss_last_20": statistics.mean(losses[-min(20, len(losses)):]),
        "trainable_parameter_count": sum(parameter.numel() for parameter in optimizer_parameters),
        "trainability_policy": trainability,
        "cross_attention_gate_before": initial_cross_gates,
        "cross_attention_gate_after": final_cross_gates,
        "cross_attention_gate_opens": any(abs(value) > 1e-6 for value in final_cross_gates),
        "cross_attention_projection_delta_l2": cross_delta,
        "record_encoder_delta_l2": record_delta,
        "transformer_block_delta_l2": transformer_delta,
    }
    return (model, reader, data), training


def _stable_soft_copy_top1(weights, record_keys, record_rhs_ids):
    """Select soft-copy top-1 with the same canonical record-key tie rule.

    RHS IDs are unique in the frozen pointer-copy protocol. Sorting dictionary
    insertion by semantic record key makes Python's stable max resolve equal
    probabilities consistently with pointer top-1.
    """
    if len(weights) != len(record_keys) or len(weights) != len(record_rhs_ids):
        raise ValueError("weights, record_keys and record_rhs_ids must align")
    soft_copy = {
        int(record_rhs_ids[index]): float(weights[index].item())
        for index in sorted(range(len(record_rhs_ids)), key=lambda i: record_keys[i])
    }
    return max(soft_copy, key=soft_copy.get)


def _stable_argmax_by_key(scores, candidate_keys):
    """Choose the lexicographically smallest key among exact score ties.

    This makes pointer selection independent of the physical candidate-row
    order while preserving ordinary argmax whenever the maximum is unique.
    """
    if scores.ndim != 1 or len(scores) != len(candidate_keys) or not candidate_keys:
        raise ValueError("scores and candidate_keys must be non-empty aligned vectors")
    maximum = scores.max()
    tied = [
        index for index, value in enumerate(scores)
        if bool(value == maximum)
    ]
    return min(tied, key=lambda index: tuple(candidate_keys[index]))


def _same_lhs_hits(scores, query_keys, record_keys):
    hits = 0
    for query_index, query_key in enumerate(query_keys):
        candidates = [
            index for index, key in enumerate(record_keys)
            if key[:2] == query_key[:2]
        ]
        local_keys = [record_keys[index] for index in candidates]
        local = _stable_argmax_by_key(scores[query_index, candidates], local_keys)
        if record_keys[candidates[local]] == query_key:
            hits += 1
    return hits


def _controls(model, reader, data, encoder_mode, base_eval, record_keys, record_rhs_ids, seed):
    rng = random.Random(seed + 2_331_991)
    row_order = list(range(len(record_keys)))
    rng.shuffle(row_order)
    row_eval = _evaluate(
        model, reader, HELDOUT_KEYS,
        [record_keys[index] for index in row_order],
        [record_rhs_ids[index] for index in row_order],
        data["rhs_map"], data, encoder_mode,
    )
    base_canonical_scores = _canonical_score_matrix(
        base_eval["scores"], record_keys
    )
    row_canonical_scores = _canonical_score_matrix(
        row_eval["scores"], [record_keys[index] for index in row_order]
    )
    row_score_comparison = _compare_canonical_score_matrices(
        base_canonical_scores, row_canonical_scores
    )
    candidate_row_permutation = {
        "canonical_address_scores_invariant": row_score_comparison["passed"],
        "canonical_address_scores_max_abs_delta": row_score_comparison["max_abs_delta"],
        "canonical_address_scores_atol": row_score_comparison["atol"],
        "canonical_address_scores_rtol": row_score_comparison["rtol"],
        "predicted_keys_invariant": [
            row["pointer_top1_key"] for row in row_eval["rows"]
        ] == [row["pointer_top1_key"] for row in base_eval["rows"]],
        "predicted_values_invariant": [
            row["pointer_top1_rhs_id"] for row in row_eval["rows"]
        ] == [row["pointer_top1_rhs_id"] for row in base_eval["rows"]],
    }
    candidate_row_permutation["passed"] = _all_true_boolean_gates(
        candidate_row_permutation,
        (
            "canonical_address_scores_invariant",
            "predicted_keys_invariant",
            "predicted_values_invariant",
        ),
    )

    key_order = list(_derangement(list(range(len(record_keys))), rng).values())
    key_eval = _evaluate(
        model, reader, HELDOUT_KEYS,
        [record_keys[index] for index in key_order],
        record_rhs_ids,
        data["rhs_map"], data, encoder_mode,
    )
    key_canonical_scores = _canonical_score_matrix(
        key_eval["scores"], [record_keys[index] for index in key_order]
    )
    key_score_comparison = _compare_canonical_score_matrices(
        base_canonical_scores, key_canonical_scores
    )
    record_key_permutation = {
        "canonical_address_scores_invariant": key_score_comparison["passed"],
        "canonical_address_scores_max_abs_delta": key_score_comparison["max_abs_delta"],
        "canonical_address_scores_atol": key_score_comparison["atol"],
        "canonical_address_scores_rtol": key_score_comparison["rtol"],
        "address_top1_accuracy_unchanged": (
            key_eval["summary"]["address_top1_accuracy"]
            == base_eval["summary"]["address_top1_accuracy"]
        ),
        "copy_accuracy_after_key_permutation": key_eval["summary"]["copy_value_accuracy"],
    }
    record_key_permutation["preserves_address_retrieval"] = (
        record_key_permutation["canonical_address_scores_invariant"]
        and record_key_permutation["address_top1_accuracy_unchanged"]
    )
    record_key_permutation["breaks_copy_binding"] = (
        record_key_permutation["copy_accuracy_after_key_permutation"] <= 2 / 36
    )
    record_key_permutation["passed"] = (
        record_key_permutation["preserves_address_retrieval"]
        and record_key_permutation["breaks_copy_binding"]
    )

    value_map = _derangement(record_rhs_ids, rng)
    deranged_rhs = [value_map[value] for value in record_rhs_ids]
    value_eval = _evaluate(
        model, reader, HELDOUT_KEYS, record_keys, deranged_rhs,
        data["rhs_map"], data, encoder_mode,
    )
    value_derangement = {
        "canonical_address_scores_invariant": (
            value_eval["summary"]["canonical_address_scores_sha256"]
            == base_eval["summary"]["canonical_address_scores_sha256"]
        ),
        "global_margins_invariant": all(
            abs(left["global_margin"] - right["global_margin"]) <= 1e-7
            for left, right in zip(base_eval["rows"], value_eval["rows"])
        ),
        "same_lhs_margins_invariant": all(
            abs(left["same_lhs_slot_margin"] - right["same_lhs_slot_margin"]) <= 1e-7
            for left, right in zip(base_eval["rows"], value_eval["rows"])
        ),
        "copy_accuracy_after_value_derangement": value_eval["summary"]["copy_value_accuracy"],
    }
    value_derangement["passed"] = all(
        value_derangement[key]
        for key in (
            "canonical_address_scores_invariant",
            "global_margins_invariant",
            "same_lhs_margins_invariant",
        )
    )
    return {
        "candidate_row_permutation": candidate_row_permutation,
        "record_key_permutation": record_key_permutation,
        "record_value_derangement": value_derangement,
    }


def run(steps: int = STEPS, seeds=SEEDS, include_negative_control: bool = True) -> dict:
    if isinstance(steps, bool) or not isinstance(steps, int) or steps <= 0:
        raise ValueError("steps must be a positive integer")
    torch.set_num_threads(1)
    per_seed = []
    gate_rows = []
    for seed in seeds:
        data = build_seed_data(seed)
        inventory = _inventory_audit(data)
        schedule, schedule_hashes = build_schedule(seed, steps)
        arm_rows = []
        trained = {}
        for encoder_mode in ENCODER_MODES:
            (model, reader, _), training = _train_one(
                seed, encoder_mode, schedule, schedule_hashes
            )
            heldout = _evaluate(
                model, reader, HELDOUT_KEYS, ALL_KEYS,
                [data["rhs_map"][key] for key in ALL_KEYS],
                data["rhs_map"], data, encoder_mode,
            )
            seen = _evaluate(
                model, reader, TRAIN_KEYS, TRAIN_KEYS,
                [data["rhs_map"][key] for key in TRAIN_KEYS],
                data["rhs_map"], data, encoder_mode,
            )
            controls = _controls(
                model, reader, data, encoder_mode, heldout,
                list(ALL_KEYS), [data["rhs_map"][key] for key in ALL_KEYS], seed,
            )
            performance_metrics = {
                "heldout_address_accuracy_36_of_36": heldout["summary"]["address_top1_accuracy"] == 1.0,
                "heldout_copy_accuracy_36_of_36": heldout["summary"]["copy_value_accuracy"] == 1.0,
                "heldout_global_margin_positive_36_of_36": (
                    heldout["summary"]["positive_global_margin_count"] == 36
                    and heldout["summary"]["minimum_global_margin"] > 0
                ),
                "same_lhs_slot_margin_positive_36_of_36": (
                    heldout["summary"]["positive_same_lhs_margin_count"] == 36
                    and heldout["summary"]["minimum_same_lhs_slot_margin"] > 0
                ),
            }
            integrity_gates = {
                "candidate_row_permutation_invariant": controls["candidate_row_permutation"]["passed"],
                "record_key_permutation_control_passes": controls["record_key_permutation"]["passed"],
                "record_value_derangement_control_passes": controls["record_value_derangement"]["passed"],
                "per_step_train_only_audit": training["per_step_train_only_audit_all_pass"],
                "lcsi_cross_attention_gate_opens": training["cross_attention_gate_opens"],
                "lcsi_cross_attention_projection_updates": training["cross_attention_projection_delta_l2"] > 0,
                "lcsi_record_encoder_updates": (
                    training["record_encoder_delta_l2"] == 0
                    if encoder_mode == "shared_transformer_record_encoder_stopgrad"
                    else training["record_encoder_delta_l2"] > 0
                ),
                "shared_transformer_block_updates": training["transformer_block_delta_l2"] > 0,
            }
            arm_rows.append({
                "encoder_mode": encoder_mode,
                "training": training,
                "heldout": _serialize_evaluation(heldout),
                "seen": _serialize_evaluation(seen),
                "controls": controls,
                "performance_metrics": performance_metrics,
                "integrity_gates": integrity_gates,
                "failed_integrity_gates": [key for key, value in integrity_gates.items() if not value],
            })
            trained[encoder_mode] = (model, reader)
        negative = None
        if include_negative_control:
            (negative_model, negative_reader, _), negative_training = _train_one(
                seed, "shared_transformer_record_encoder", schedule,
                schedule_hashes, label_shuffle=True,
            )
            negative_eval = _evaluate(
                negative_model, negative_reader, HELDOUT_KEYS, ALL_KEYS,
                [data["rhs_map"][key] for key in ALL_KEYS],
                data["rhs_map"], data, "shared_transformer_record_encoder",
            )
            global_hits = sum(row["address_top1_correct"] for row in negative_eval["rows"])
            same_lhs_hits = _same_lhs_hits(
                negative_eval["scores"], HELDOUT_KEYS, ALL_KEYS
            )
            negative = {
                "training": negative_training,
                "evaluation": _serialize_evaluation(negative_eval),
                "global_132_way": {
                    "hits": global_hits, "queries": 36, "chance": 1 / 132,
                    "negative_control_pass": global_hits <= 2,
                },
                "same_lhs_3_way": {
                    "hits": same_lhs_hits, "queries": 36, "chance": 1 / 3,
                    "negative_control_pass": same_lhs_hits <= 19,
                },
            }
        rhs_rows = [[list(key), data["rhs_map"][key]] for key in ALL_KEYS]
        per_seed.append({
            "seed": seed,
            "inventory_audit": inventory,
            "split": {
                "excluded_pairs": [list(key) for key in EXCLUDED_PAIRS],
                "train_keys": [list(key) for key in TRAIN_KEYS],
                "heldout_keys": [list(key) for key in HELDOUT_KEYS],
                "rhs_mapping": rhs_rows,
                "query_factor_maps": data["query_maps"],
                "record_factor_maps": data["record_maps"],
                "rhs_mapping_sha256": data["rhs_mapping_sha256"],
                "query_factor_mapping_sha256": data["query_factor_mapping_sha256"],
                "record_factor_mapping_sha256": data["record_factor_mapping_sha256"],
            },
            "training_schedule": [
                {
                    "step": index,
                    "query_order": query_order,
                    "candidate_order": candidate_order,
                }
                for index, (query_order, candidate_order) in enumerate(schedule)
            ],
            "schedule_step_sha256": schedule_hashes,
            "arms": arm_rows,
            "label_shuffle_negative_control": negative,
        })
        gate_rows.append({
            "inventory": all(inventory.values()),
            "all_arms_share_initial_model": len({
                row["training"]["initial_model_sha256"] for row in arm_rows
            }) == 1,
            "all_arms_share_initial_reader": len({
                row["training"]["initial_reader_sha256"] for row in arm_rows
            }) == 1,
            "all_arms_share_schedule": len({
                _sha(row["training"]["schedule_step_sha256"]) for row in arm_rows
            }) == 1,
            "all_arm_gates": all(
                all(row["integrity_gates"].values()) for row in arm_rows
            ),
            "negative_control": (
                negative is None or (
                    negative["global_132_way"]["negative_control_pass"]
                    and negative["same_lhs_3_way"]["negative_control_pass"]
                )
            ),
        })
    performance_rows = []
    for seed_row in per_seed:
        by_mode = {row["encoder_mode"]: row for row in seed_row["arms"]}
        summaries = {
            mode: by_mode[mode]["heldout"]["summary"] for mode in ENCODER_MODES
        }
        baseline = summaries["legacy_lcsi_record_encoder"]
        row = {"seed": seed_row["seed"]}
        for mode, summary in summaries.items():
            row[f"{mode}_address_accuracy"] = summary["address_top1_accuracy"]
            row[f"{mode}_global_positive_count"] = summary["positive_global_margin_count"]
            row[f"{mode}_minimum_global_margin"] = summary["minimum_global_margin"]
            row[f"{mode}_record_encoder_delta_l2"] = by_mode[mode]["training"]["record_encoder_delta_l2"]
            row[f"{mode}_transformer_block_delta_l2"] = by_mode[mode]["training"]["transformer_block_delta_l2"]
            if mode != "legacy_lcsi_record_encoder":
                row[f"{mode}_vs_legacy_address_accuracy_delta"] = (
                    summary["address_top1_accuracy"] - baseline["address_top1_accuracy"]
                )
                row[f"{mode}_vs_legacy_global_positive_count_delta"] = (
                    summary["positive_global_margin_count"] - baseline["positive_global_margin_count"]
                )
                row[f"{mode}_vs_legacy_minimum_global_margin_delta"] = (
                    summary["minimum_global_margin"] - baseline["minimum_global_margin"]
                )
        joint = summaries["shared_transformer_record_encoder"]
        stop = summaries["shared_transformer_record_encoder_stopgrad"]
        row["joint_vs_stopgrad_address_accuracy_delta"] = (
            joint["address_top1_accuracy"] - stop["address_top1_accuracy"]
        )
        row["joint_vs_stopgrad_global_positive_count_delta"] = (
            joint["positive_global_margin_count"] - stop["positive_global_margin_count"]
        )
        row["joint_vs_stopgrad_minimum_global_margin_delta"] = (
            joint["minimum_global_margin"] - stop["minimum_global_margin"]
        )
        performance_rows.append(row)
    joint_wins = sum(
        row["joint_vs_stopgrad_global_positive_count_delta"] > 0
        for row in performance_rows
    )
    stop_wins = sum(
        row["joint_vs_stopgrad_global_positive_count_delta"] < 0
        for row in performance_rows
    )
    gradient_ties = sum(
        row["joint_vs_stopgrad_global_positive_count_delta"] == 0
        for row in performance_rows
    )
    performance_summary = {
        "interpretation": (
            "exploratory paired gradient-path ablation; no confirmatory p-value claimed"
        ),
        "joint_record_gradient_wins_vs_stopgrad": joint_wins,
        "stopgrad_wins_vs_joint_record_gradient": stop_wins,
        "ties": gradient_ties,
        "mean_joint_vs_stopgrad_address_accuracy_delta": statistics.mean(
            row["joint_vs_stopgrad_address_accuracy_delta"] for row in performance_rows
        ),
        "mean_joint_vs_stopgrad_minimum_global_margin_delta": statistics.mean(
            row["joint_vs_stopgrad_minimum_global_margin_delta"] for row in performance_rows
        ),
        "per_seed": performance_rows,
    }
    gates = {
        "all_seed_inventory_audits": all(row["inventory"] for row in gate_rows),
        "all_arms_share_paired_initial_model_reader_and_schedule": all(
            row["all_arms_share_initial_model"]
            and row["all_arms_share_initial_reader"]
            and row["all_arms_share_schedule"]
            for row in gate_rows
        ),
        "all_lcsi_cross_attention_and_record_encoder_gates_pass": all(
            row["all_arm_gates"] for row in gate_rows
        ),
        "label_shuffle_negative_control_passes_every_seed": all(
            row["negative_control"] for row in gate_rows
        ),
        "frozen_44_symbol_split_is_exact": (
            len(ALL_KEYS) == 132 and len(TRAIN_KEYS) == 96 and len(HELDOUT_KEYS) == 36
        ),
    }
    return {
        "schema_version": 1,
        "experiment": "actual_lcsi_cross_attention_record_encoder_gradient_path_ablation",
        "claim_scope": (
            "synthetic 44-symbol / 3-slot memory-record pointer-copy gradient-path ablation using "
            "ADGINativeTransformer.encode_cognitive_state_records and actual per-layer "
            "cognitive_state_mode=cross_attention; not live CMR serving or natural-language generalization"
        ),
        "model_config": {
            "vocab_size": VOCAB_SIZE, "d_model": DIMENSION, "n_layers": 1,
            "n_heads": 4, "n_kv_heads": 2, "d_ff": 64,
            "enable_lcsi": True, "cognitive_state_mode": "cross_attention",
            "memory_channel_id": MEMORY_CHANNEL_ID,
        },
        "protocol": {
            "train_records": 96, "heldout_records": 36, "all_candidates": 132,
            "slots_per_symbol": 3, "rhs_values_globally_unique": True,
            "training_steps_per_arm": steps,
            "record_encoder_arms": list(ENCODER_MODES),
            "gradient_path_control": "joint vs stop-gradient record branch; same initialization, query path, reader and schedule",
            "legacy_arm": (
                "Native encode_cognitive_state_records: shared token/type embeddings, "
                "masked mean and learned residual record MLP"
            ),
            "shared_transformer_arm": (
                "joint arm: same token/type embeddings and residual record MLP, with the same physical "
                "Transformer layer encoding query and record tokens before masked mean pooling"
            ),
            "shared_transformer_stopgrad_arm": (
                "identical forward path to shared_transformer_arm, but detach pooled record vectors "
                "to block gradients from the memory-record branch; query-side gradients remain"
            ),
            "cross_attention": (
                "both arms pass typed record vectors/masks through forward_layer_range "
                "with cognitive_state_mode=cross_attention"
            ),
            "record_rhs_not_in_address_prompts": True,
            "negative_control": "shared Transformer record encoder trained on a train-key derangement",
        },
        "steps_per_seed": steps,
        "seeds": list(seeds),
        "per_seed": per_seed,
        "performance_summary": performance_summary,
        "acceptance_gates": gates,
        "failed_acceptance_gates": [key for key, value in gates.items() if not value],
        "provenance": {
            "python": platform.python_version(),
            "torch": str(torch.__version__),
            "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=STEPS)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, action="append", default=None)
    parser.add_argument("--skip-negative-control", action="store_true")
    args = parser.parse_args()
    seeds = tuple(args.seed) if args.seed else SEEDS
    result = run(
        args.steps, seeds=seeds,
        include_negative_control=not args.skip_negative_control,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({
        "failed_acceptance_gates": result["failed_acceptance_gates"],
        "acceptance_gates": result["acceptance_gates"],
        "performance_summary": result["performance_summary"],
    }, sort_keys=True))
    raise SystemExit(1 if result["failed_acceptance_gates"] else 0)


if __name__ == "__main__":
    main()
