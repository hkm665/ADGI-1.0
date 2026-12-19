"""Integrate typed LCSI records into the real Transformer cross-attention path.

Compares the legacy LCSI record encoder with a shared Transformer record-address
encoder, with cross-attention active or bypassed. The frozen 44-symbol / 3-slot
pointer-copy protocol and sidecar-only RHS contract are retained.
"""


from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import random
import statistics
import sys
from pathlib import Path
from typing import Iterable

import torch
from torch import nn
from torch.nn import functional as F

from adgi.native_transformer import NativeTransformerConfig, build_model

FACTOR_A_COUNT = 6
FACTOR_B_COUNT = 8
SLOT_COUNT = 3
EXCLUDED_PAIRS = ((0, 0), (1, 1), (2, 2), (3, 3))
HELDOUT_PAIRS = (
    (0, 4), (0, 5), (1, 5), (1, 6), (2, 6), (2, 7),
    (3, 0), (3, 7), (4, 0), (4, 1), (5, 1), (5, 2),
)
ALL_PAIRS = tuple(
    (a, b) for a in range(FACTOR_A_COUNT) for b in range(FACTOR_B_COUNT)
    if (a, b) not in set(EXCLUDED_PAIRS)
)
TRAIN_PAIRS = tuple(pair for pair in ALL_PAIRS if pair not in set(HELDOUT_PAIRS))
ALL_KEYS = tuple((a, b, slot) for a, b in ALL_PAIRS for slot in range(SLOT_COUNT))
TRAIN_KEYS = tuple((a, b, slot) for a, b in TRAIN_PAIRS for slot in range(SLOT_COUNT))
HELDOUT_KEYS = tuple((a, b, slot) for a, b in HELDOUT_PAIRS for slot in range(SLOT_COUNT))
SEEDS = (110017, 120011, 130003, 140009, 150001)
RECORD_ENCODERS = ("legacy_lcsi", "shared_transformer")
CROSS_ATTENTION_MODES = ("bypass", "active")
PROJECTIONS = ("fixed_identity", "shared_learnable", "independent_orthogonal")
ARMS = tuple(
    f"{encoder}__{mode}__{projection}"
    for encoder in RECORD_ENCODERS
    for mode in CROSS_ATTENTION_MODES
    for projection in PROJECTIONS
)
PRIMARY_ARM = "shared_transformer__active__fixed_identity"
NEGATIVE_CONTROL_ARMS = (
    "shared_transformer__active__fixed_identity",
    "legacy_lcsi__active__fixed_identity",
)
BOS_ID, QUERY_ROLE_ID, SEP_ID, RECORD_ROLE_ID = 1, 2, 3, 4
QUERY_A_BASE, QUERY_B_BASE, QUERY_SLOT_BASE = 16, 24, 32
RECORD_A_BASE, RECORD_B_BASE, RECORD_SLOT_BASE = 40, 48, 56
RHS_BASE = 128
VOCAB_SIZE = 260
DIMENSION = 32
TRAIN_STEPS = 600
PERMUTATION_SCORE_TOLERANCE = 1e-6


def _sha256(value) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _permutation(rng: random.Random, count: int) -> dict[int, int]:
    values = list(range(count))
    rng.shuffle(values)
    return {semantic: encoded for semantic, encoded in enumerate(values)}


def _derangement(rng: random.Random, values: Iterable[int]) -> dict[int, int]:
    keys = list(values)
    if len(keys) < 2:
        raise ValueError("a derangement requires at least two values")
    for _ in range(1000):
        shuffled = keys[:]
        rng.shuffle(shuffled)
        mapping = dict(zip(keys, shuffled))
        if all(mapping[key] != key for key in keys):
            return mapping
    raise RuntimeError("could not construct a derangement")


def build_seed_data(seed: int) -> dict:
    rng = random.Random(seed + 810_701)
    query_maps = {
        "a": _permutation(rng, FACTOR_A_COUNT),
        "b": _permutation(rng, FACTOR_B_COUNT),
        "slot": _permutation(rng, SLOT_COUNT),
    }
    record_maps = {
        "a": _permutation(rng, FACTOR_A_COUNT),
        "b": _permutation(rng, FACTOR_B_COUNT),
        "slot": _permutation(rng, SLOT_COUNT),
    }
    rhs_values = list(range(RHS_BASE, RHS_BASE + len(ALL_KEYS)))
    rng.shuffle(rhs_values)
    rhs_map = dict(zip(ALL_KEYS, rhs_values))
    return {
        "seed": seed,
        "query_maps": query_maps,
        "record_maps": record_maps,
        "rhs_map": rhs_map,
        "rhs_derangement": _derangement(random.Random(seed + 991_117), rhs_values),
        "train_keys": TRAIN_KEYS,
        "heldout_keys": HELDOUT_KEYS,
        "all_keys": ALL_KEYS,
        "rhs_mapping_sha256": _sha256([[list(key), rhs_map[key]] for key in ALL_KEYS]),
        "query_factor_mapping_sha256": _sha256(query_maps),
        "record_factor_mapping_sha256": _sha256(record_maps),
        "train_keys_sha256": _sha256([list(key) for key in TRAIN_KEYS]),
        "heldout_keys_sha256": _sha256([list(key) for key in HELDOUT_KEYS]),
    }


def _prompt_ids(keys, side: str, maps: dict) -> torch.Tensor:
    if side == "query":
        a_base, b_base, slot_base, role = (
            QUERY_A_BASE, QUERY_B_BASE, QUERY_SLOT_BASE, QUERY_ROLE_ID,
        )
        side_maps = maps["query_maps"]
    elif side == "record":
        a_base, b_base, slot_base, role = (
            RECORD_A_BASE, RECORD_B_BASE, RECORD_SLOT_BASE, RECORD_ROLE_ID,
        )
        side_maps = maps["record_maps"]
    else:
        raise ValueError("side must be query or record")
    rows = []
    for a, b, slot in keys:
        rows.append([
            BOS_ID, role,
            a_base + side_maps["a"][a],
            b_base + side_maps["b"][b],
            slot_base + side_maps["slot"][slot],
            SEP_ID,
        ])
    return torch.tensor(rows, dtype=torch.long)


def _record_vectors(model, keys, data: dict, record_encoder: str):
    prompts = _prompt_ids(keys, "record", data)
    if record_encoder == "legacy_lcsi":
        record_ids = prompts.unsqueeze(0)
        record_types = torch.arange(
            prompts.shape[1], device=prompts.device, dtype=torch.long,
        ).view(1, 1, -1).expand_as(record_ids)
        record_mask = torch.ones_like(record_ids)
        vectors, valid = model.encode_cognitive_state_records(
            record_ids, record_types, record_mask,
        )
        if not valid.all().item():
            raise AssertionError("all synthetic LCSI address records must be valid")
        return vectors[0], valid[0].bool()
    if record_encoder == "shared_transformer":
        embeddings = model.token_embedding(prompts)
        vectors = model.forward_layer_range(
            embeddings, layer_start=0, layer_end=1,
        )["hidden_states"][:, 5]
        return vectors, torch.ones(len(keys), dtype=torch.bool, device=vectors.device)
    raise ValueError(f"unknown record encoder: {record_encoder}")


def _query_states(model, query_keys, data: dict, record_keys, record_vectors, record_mask,
                  cross_attention_mode: str) -> torch.Tensor:
    if cross_attention_mode not in CROSS_ATTENTION_MODES:
        raise ValueError(f"unknown cross-attention mode: {cross_attention_mode}")
    prompts = _prompt_ids(query_keys, "query", data)
    embeddings = model.token_embedding(prompts)
    kwargs = {}
    if cross_attention_mode == "active":
        if len(record_keys) != record_vectors.shape[0]:
            raise ValueError("record_keys must align with record_vectors")
        # Attention is a set operation mathematically, but floating-point
        # reductions can depend on row order. Canonicalize by stable semantic
        # record key before the actual LCSI cross-attention call.
        canonical_order = sorted(range(len(record_keys)), key=lambda index: record_keys[index])
        attention_vectors = record_vectors[canonical_order]
        attention_mask = record_mask[canonical_order]
        kwargs = {
            "cognitive_state_vectors": attention_vectors.unsqueeze(0).expand(
                len(query_keys), -1, -1,
            ),
            "cognitive_state_mask": attention_mask.unsqueeze(0).expand(
                len(query_keys), -1,
            ),
            "cognitive_state_mode": "cross_attention",
        }
    return model.forward_layer_range(
        embeddings, layer_start=0, layer_end=1, **kwargs,
    )["hidden_states"][:, 5]


class FactorAddressReader(nn.Module):
    def __init__(self, dimension: int, projection: str, seed: int):
        super().__init__()
        self.projection = projection
        self.shared = None
        self.query_projection = None
        self.record_projection = None
        if projection == "fixed_identity":
            pass
        elif projection == "shared_learnable":
            self.shared = nn.Linear(dimension, dimension, bias=False)
            nn.init.eye_(self.shared.weight)
        elif projection == "independent_orthogonal":
            self.query_projection = nn.Linear(dimension, dimension, bias=False)
            self.record_projection = nn.Linear(dimension, dimension, bias=False)
            generator = torch.Generator().manual_seed(seed + 91_007)
            q = torch.randn(dimension, dimension, generator=generator)
            k = torch.randn(dimension, dimension, generator=generator)
            with torch.no_grad():
                self.query_projection.weight.copy_(torch.linalg.qr(q).Q)
                self.record_projection.weight.copy_(torch.linalg.qr(k).Q)
        else:
            raise ValueError(f"unknown projection mode: {projection}")
        self.log_temperature = nn.Parameter(torch.tensor(2.0))

    def cosine_scores(self, query: torch.Tensor, records: torch.Tensor) -> torch.Tensor:
        if self.projection == "fixed_identity":
            q, k = query, records
        elif self.projection == "shared_learnable":
            q, k = self.shared(query), self.shared(records)
        else:
            q = self.query_projection(query)
            k = self.record_projection(records)
        return F.normalize(q, dim=-1) @ F.normalize(k, dim=-1).T

    def forward(self, query: torch.Tensor, records: torch.Tensor) -> torch.Tensor:
        return self.cosine_scores(query, records) * self.log_temperature.exp().clamp(max=40.0)


def build_model_for_seed(seed: int):
    torch.manual_seed(seed)
    config = NativeTransformerConfig(
        vocab_size=VOCAB_SIZE, d_model=DIMENSION, n_layers=1,
        n_heads=4, n_kv_heads=2, d_ff=64, max_seq_len=8,
        dropout=0.0, tie_embeddings=False, context_types=6, enable_lcsi=True,
    )
    return build_model(config)


def build_schedule(seed: int, steps: int = TRAIN_STEPS) -> tuple[list[dict], str]:
    if isinstance(steps, bool) or not isinstance(steps, int) or steps <= 0:
        raise ValueError("steps must be a positive integer")
    rng = random.Random(seed + 701_009)
    n = len(TRAIN_KEYS)
    schedule, digest = [], hashlib.sha256()
    for _ in range(steps):
        query_order = list(range(n))
        candidate_order = list(range(n))
        rng.shuffle(query_order)
        rng.shuffle(candidate_order)
        item = {"query_order": query_order, "candidate_order": candidate_order}
        digest.update(json.dumps(item, sort_keys=True, separators=(",", ":")).encode() + b"\n")
        schedule.append(item)
    return schedule, digest.hexdigest()


def _train_one(seed: int, data: dict, schedule: list[dict], arm: str, *, shuffle_labels: bool = False):
    if arm not in ARMS:
        raise ValueError(f"unknown arm: {arm}")
    record_encoder, cross_attention_mode, projection = arm.split("__")
    torch.manual_seed(seed)
    model = build_model_for_seed(seed)
    reader = FactorAddressReader(DIMENSION, projection, seed)
    initial_model = {name: value.detach().clone() for name, value in model.named_parameters()}
    initial_reader = {name: value.detach().clone() for name, value in reader.named_parameters()}
    initial_model_sha256 = _sha256({name: value.tolist() for name, value in initial_model.items()})
    initial_cross = {
        name: value.detach().clone()
        for name, value in model.named_parameters()
        if "cognitive_state_cross_" in name
    }
    cross_gradient_nonzero_steps = {name: 0 for name in initial_cross}
    cross_gradient_norm_sums = {name: 0.0 for name in initial_cross}
    initial_lcsi_encoder = {
        name: value.detach().clone()
        for name, value in model.named_parameters()
        if name.startswith("cognitive_state_record_mlp.")
        or name.startswith("context_type_embedding.")
    }
    train_keys = list(TRAIN_KEYS)
    n = len(train_keys)
    label_map = list(range(n))
    if shuffle_labels:
        label_map = list(_derangement(random.Random(seed + 991_003), label_map).values())
    trainable = [p for p in list(model.parameters()) + list(reader.parameters()) if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=0.004, weight_decay=0.0)
    losses = []
    audit_digest = hashlib.sha256()
    train_set = set(TRAIN_KEYS)
    heldout_set = set(HELDOUT_KEYS)
    for step_index, item in enumerate(schedule):
        query_order = item["query_order"]
        candidate_order = item["candidate_order"]
        query_keys = [train_keys[index] for index in query_order]
        candidate_keys = [train_keys[index] for index in candidate_order]
        target_keys = [train_keys[label_map[index]] for index in query_order]
        # Rebuild all namespaces at every optimizer step. No held-out pair may
        # enter a query, candidate, or target, even under label derangement.
        expected_targets = [train_keys[label_map[index]] for index in query_order]
        if target_keys != expected_targets:
            raise AssertionError(f"target mapping changed at optimizer step {step_index}")
        if not set(query_keys) <= train_set or not set(candidate_keys) <= train_set or not set(target_keys) <= train_set:
            raise AssertionError(f"non-train key entered optimizer step {step_index}")
        if any(key in heldout_set for key in query_keys + candidate_keys + target_keys):
            raise AssertionError(f"held-out key leaked into optimizer step {step_index}")
        audit_digest.update(json.dumps({
            "step": step_index,
            "query_keys": [list(key) for key in query_keys],
            "candidate_keys": [list(key) for key in candidate_keys],
            "target_keys": [list(key) for key in target_keys],
            "label_map": label_map,
        }, sort_keys=True, separators=(",", ":")).encode() + b"\n")
        model.train()
        reader.train()
        optimizer.zero_grad(set_to_none=True)
        record_states, record_mask = _record_vectors(model, candidate_keys, data, record_encoder)
        query_states = _query_states(
            model, query_keys, data, candidate_keys, record_states, record_mask, cross_attention_mode,
        )
        scores = reader(query_states, record_states)
        candidate_index = {key: position for position, key in enumerate(candidate_keys)}
        targets = torch.tensor([candidate_index[key] for key in target_keys], dtype=torch.long)
        loss = F.cross_entropy(scores, targets)
        if not torch.isfinite(loss).item():
            raise RuntimeError(f"non-finite loss in {arm} seed={seed} step={step_index}")
        loss.backward()
        for name, parameter in model.named_parameters():
            if name in cross_gradient_nonzero_steps and parameter.grad is not None:
                gradient_norm = float(parameter.grad.detach().norm().item())
                cross_gradient_norm_sums[name] += gradient_norm
                if gradient_norm > 0.0:
                    cross_gradient_nonzero_steps[name] += 1
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        optimizer.step()
        losses.append(float(loss.detach().item()))
    model.eval()
    reader.eval()
    changed_model = sum(
        not torch.equal(value, dict(model.named_parameters())[name].detach())
        for name, value in initial_model.items()
    )
    changed_reader = sum(
        not torch.equal(value, dict(reader.named_parameters())[name].detach())
        for name, value in initial_reader.items()
    )
    final_model = dict(model.named_parameters())
    cross_changes = {
        name: not torch.equal(value, final_model[name].detach())
        for name, value in initial_cross.items()
    }
    lcsi_encoder_changes = {
        name: not torch.equal(value, final_model[name].detach())
        for name, value in initial_lcsi_encoder.items()
    }
    cross_changed_count = sum(cross_changes.values())
    lcsi_changed_count = sum(lcsi_encoder_changes.values())
    cross_gate_name = next(name for name in cross_changes if name.endswith("cognitive_state_cross_gate"))
    cross_gate_value = float(final_model[cross_gate_name].detach().item())
    cross_gradient_metrics = {
        name: {
            "nonzero_steps": cross_gradient_nonzero_steps[name],
            "mean_nonzero_gradient_norm": (
                cross_gradient_norm_sums[name] / cross_gradient_nonzero_steps[name]
                if cross_gradient_nonzero_steps[name] else 0.0
            ),
        }
        for name in cross_gradient_nonzero_steps
    }
    cross_gradient_contract = (
        all(item["nonzero_steps"] > 0 for item in cross_gradient_metrics.values())
        if cross_attention_mode == "active"
        else all(item["nonzero_steps"] == 0 for item in cross_gradient_metrics.values())
    )
    cross_contract = (
        cross_changed_count == len(cross_changes) and cross_gradient_contract
        if cross_attention_mode == "active"
        else cross_changed_count == 0 and cross_gradient_contract
    )
    return (model, reader), {
        "seed": seed,
        "arm": arm,
        "steps": len(schedule),
        "shuffle_labels": shuffle_labels,
        "label_map_is_identity": label_map == list(range(n)),
        "label_map_is_derangement": all(index != target for index, target in enumerate(label_map)),
        "label_map_sha256": _sha256(label_map),
        "initial_model_parameter_sha256": initial_model_sha256,
        "training_schedule_sha256": _sha256(schedule),
        "record_encoder": record_encoder,
        "cross_attention_mode": cross_attention_mode,
        "cross_attention_parameter_changes": cross_changes,
        "cross_attention_gradient_metrics": cross_gradient_metrics,
        "cross_attention_gradient_contract_passed": cross_gradient_contract,
        "cross_attention_changed_parameter_count": cross_changed_count,
        "cross_attention_gate_value": cross_gate_value,
        "cross_attention_contract_passed": cross_contract,
        "changed_lcsi_record_encoder_parameter_count": lcsi_changed_count,
        "changed_lcsi_record_encoder_parameters": lcsi_encoder_changes,
        "training_query_count": n,
        "training_candidate_count": n,
        "per_optimizer_step_train_only_audit": True,
        "per_optimizer_step_audit_sha256": audit_digest.hexdigest(),
        "training_schedule_sha256": _sha256(schedule),
        "loss_first_20_mean": statistics.mean(losses[:min(20, len(losses))]),
        "loss_last_20_mean": statistics.mean(losses[-min(20, len(losses)):]),
        "changed_model_parameter_count": changed_model,
        "changed_reader_parameter_count": changed_reader,
    }


@torch.no_grad()
def _score_matrix(model, reader, data: dict, query_keys, candidate_keys, arm: str) -> torch.Tensor:
    record_encoder, cross_attention_mode, _projection = arm.split("__")
    record_states, record_mask = _record_vectors(model, candidate_keys, data, record_encoder)
    query_states = _query_states(
        model, query_keys, data, candidate_keys, record_states, record_mask, cross_attention_mode,
    )
    return reader.cosine_scores(query_states, record_states)


def _stable_argmax(scores: torch.Tensor, candidate_keys) -> int:
    """Argmax with canonical-key tie-breaking, independent of row order."""
    if scores.ndim != 1 or scores.numel() != len(candidate_keys):
        raise ValueError("scores and candidate_keys must be aligned one-dimensional inputs")
    values = [float(value) for value in scores.detach().tolist()]
    maximum = max(values)
    tied = [index for index, value in enumerate(values) if value == maximum]
    return min(tied, key=lambda index: candidate_keys[index])


@torch.no_grad()
def _evaluate(model, reader, data: dict, query_keys, candidate_keys, arm: str,
              *, candidate_order: list[int] | None = None, rhs_map: dict | None = None,
              candidate_rhs_ids: list[int] | None = None) -> dict:
    if candidate_order is None:
        candidate_order = list(range(len(candidate_keys)))
    if sorted(candidate_order) != list(range(len(candidate_keys))):
        raise ValueError("candidate_order must be a permutation of the candidate inventory")
    ordered_candidates = [candidate_keys[index] for index in candidate_order]
    value_map = data["rhs_map"] if rhs_map is None else rhs_map
    cosine_scores = _score_matrix(model, reader, data, query_keys, ordered_candidates, arm)
    logits = cosine_scores * reader.log_temperature.exp().clamp(max=40.0)
    weights = torch.softmax(logits, dim=-1)
    candidate_index = {key: index for index, key in enumerate(ordered_candidates)}
    global_index = {key: index for index, key in enumerate(ALL_KEYS)}
    if candidate_rhs_ids is None:
        rhs_ids = [value_map[key] for key in ordered_candidates]
    else:
        if len(candidate_rhs_ids) != len(candidate_keys):
            raise ValueError("candidate_rhs_ids must align with the unpermuted candidate inventory")
        rhs_ids = [candidate_rhs_ids[index] for index in candidate_order]
    rows = []
    global_margins, slot_margins = [], []
    for row_index, query_key in enumerate(query_keys):
        target_index = candidate_index[query_key]
        target_score = float(cosine_scores[row_index, target_index].item())
        off_diagonal = cosine_scores[row_index].clone()
        off_diagonal[target_index] = float("-inf")
        global_margin = target_score - float(off_diagonal.max().item())
        same_lhs_indices = [
            index for index, key in enumerate(ordered_candidates)
            if key[:2] == query_key[:2]
        ]
        same_lhs_other = [index for index in same_lhs_indices if index != target_index]
        same_lhs_margin = target_score - max(float(cosine_scores[row_index, index].item()) for index in same_lhs_other)
        same_lhs_local_index = _stable_argmax(
            cosine_scores[row_index, same_lhs_indices],
            [ordered_candidates[index] for index in same_lhs_indices],
        )
        same_lhs_slot_prediction = same_lhs_indices[same_lhs_local_index]
        same_lhs_slot_correct = ordered_candidates[same_lhs_slot_prediction] == query_key
        prediction_index = _stable_argmax(cosine_scores[row_index], ordered_candidates)
        predicted_key = ordered_candidates[prediction_index]
        predicted_rhs = rhs_ids[prediction_index]
        target_rhs = value_map[query_key]
        pointer_distribution = weights[row_index]
        soft_copy_index = _stable_argmax(pointer_distribution, ordered_candidates)
        row = {
            "query_key": list(query_key),
            "pointer_top1_record_index": global_index[predicted_key],
            "pointer_top1_record_key": list(predicted_key),
            "pointer_top1_rhs_id": int(predicted_rhs),
            "soft_copy_top1_rhs_id": int(rhs_ids[soft_copy_index]),
            "target_record_index": global_index[query_key],
            "target_rhs_id": int(target_rhs),
            "address_top1_correct": predicted_key == query_key,
            "copy_value_top1_correct": predicted_rhs == target_rhs,
            "same_lhs_slot_top1_correct": same_lhs_slot_correct,
            "global_margin": global_margin,
            "same_lhs_slot_margin": same_lhs_margin,
            "soft_copy_distribution_sum": float(pointer_distribution.sum().item()),
            "soft_copy_gold_mass": float(pointer_distribution[target_index].item()),
            "pointer_gold_record_mass": float(pointer_distribution[target_index].item()),
        }
        rows.append(row)
        global_margins.append(global_margin)
        slot_margins.append(same_lhs_margin)
    return {
        "query_count": len(query_keys),
        "candidate_count": len(candidate_keys),
        "address_top1_accuracy": statistics.mean(row["address_top1_correct"] for row in rows),
        "copy_value_top1_accuracy": statistics.mean(row["copy_value_top1_correct"] for row in rows),
        "same_lhs_slot_top1_accuracy": statistics.mean(row["same_lhs_slot_top1_correct"] for row in rows),
        "positive_global_margin_rate": statistics.mean(value > 0.0 for value in global_margins),
        "minimum_global_margin": min(global_margins),
        "mean_global_margin": statistics.mean(global_margins),
        "positive_same_lhs_slot_margin_rate": statistics.mean(value > 0.0 for value in slot_margins),
        "minimum_same_lhs_slot_margin": min(slot_margins),
        "mean_same_lhs_slot_margin": statistics.mean(slot_margins),
        "soft_copy_distribution_sum_min": min(row["soft_copy_distribution_sum"] for row in rows),
        "soft_copy_distribution_sum_max": max(row["soft_copy_distribution_sum"] for row in rows),
        "soft_copy_gold_mass_matches_pointer_gold_mass": all(
            abs(row["soft_copy_gold_mass"] - row["pointer_gold_record_mass"]) <= 1e-8
            for row in rows
        ),
        "rows": rows,
        "score_matrix": cosine_scores.tolist(),
        "candidate_order": [global_index[key] for key in ordered_candidates],
    }


def _binomial_upper_tail(k: int, n: int, p: float) -> float:
    return sum(math.comb(n, i) * (p ** i) * ((1.0 - p) ** (n - i)) for i in range(k, n + 1))


def _evaluate_controls(model, reader, data: dict, arm: str, unseen: dict) -> dict:
    base_scores = torch.tensor(unseen["score_matrix"], dtype=torch.float64)
    rng = random.Random(data["seed"] + 440_017)
    order = list(range(len(ALL_KEYS)))
    rng.shuffle(order)
    reordered = _evaluate(model, reader, data, HELDOUT_KEYS, ALL_KEYS, arm, candidate_order=order)
    order_tensor = torch.tensor(reordered["candidate_order"], dtype=torch.long)
    inverse = torch.argsort(order_tensor)
    reordered_scores = torch.tensor(reordered["score_matrix"], dtype=torch.float64)[:, inverse]
    score_delta = float((base_scores - reordered_scores).abs().max().item())
    base_predictions = [tuple(row["pointer_top1_record_key"]) for row in unseen["rows"]]
    reordered_predictions = [tuple(row["pointer_top1_record_key"]) for row in reordered["rows"]]

    deranged_rhs = {
        key: data["rhs_derangement"][data["rhs_map"][key]] for key in ALL_KEYS
    }
    deranged_rhs_rows = [deranged_rhs[key] for key in ALL_KEYS]
    value_reordered = _evaluate(
        model, reader, data, HELDOUT_KEYS, ALL_KEYS, arm,
        candidate_rhs_ids=deranged_rhs_rows,
    )
    value_scores = torch.tensor(value_reordered["score_matrix"], dtype=torch.float64)
    expected_deranged_rhs = [deranged_rhs[tuple(row["pointer_top1_record_key"])] for row in unseen["rows"]]
    actual_deranged_rhs = [row["pointer_top1_rhs_id"] for row in value_reordered["rows"]]
    original_predicted_rhs = [row["pointer_top1_rhs_id"] for row in unseen["rows"]]

    key_mapping = _derangement(random.Random(data["seed"] + 661_223), ALL_KEYS)
    permuted_addresses = [key_mapping[key] for key in ALL_KEYS]
    original_rhs_rows = [data["rhs_map"][key] for key in ALL_KEYS]
    key_reordered = _evaluate(
        model, reader, data, HELDOUT_KEYS, permuted_addresses, arm,
        candidate_rhs_ids=original_rhs_rows,
    )
    key_scores = torch.tensor(key_reordered["score_matrix"], dtype=torch.float64)
    global_index = {key: index for index, key in enumerate(ALL_KEYS)}
    key_global_order = torch.tensor([global_index[key] for key in permuted_addresses], dtype=torch.long)
    key_inverse = torch.argsort(key_global_order)
    key_score_delta = float((base_scores - key_scores[:, key_inverse]).abs().max().item())
    key_address_predictions = [tuple(row["pointer_top1_record_key"]) for row in key_reordered["rows"]]
    key_copy_hits = sum(bool(row["copy_value_top1_correct"]) for row in key_reordered["rows"])
    key_control_pass = (
        key_score_delta <= PERMUTATION_SCORE_TOLERANCE
        and base_predictions == key_address_predictions
        and key_copy_hits <= 2
    )
    return {
        "candidate_row_permutation": {
            "max_abs_address_score_delta_after_unpermute": score_delta,
            "predicted_record_keys_unchanged": base_predictions == reordered_predictions,
            "passed": score_delta <= 1e-7 and base_predictions == reordered_predictions,
        },
        "record_value_derangement": {
            "max_abs_address_score_delta": float((base_scores - value_scores).abs().max().item()),
            "copy_reads_deranged_sidecar": actual_deranged_rhs == expected_deranged_rhs,
            "all_selected_values_changed": all(a != b for a, b in zip(original_predicted_rhs, actual_deranged_rhs)),
            "copy_accuracy_against_original_gold": value_reordered["copy_value_top1_accuracy"],
            "end_to_end_accuracy_against_original_gold": statistics.mean(
                row["address_top1_correct"] and row["copy_value_top1_correct"]
                for row in value_reordered["rows"]
            ),
            "passed": (
                torch.equal(base_scores, value_scores)
                and actual_deranged_rhs == expected_deranged_rhs
                and all(a != b for a, b in zip(original_predicted_rhs, actual_deranged_rhs))
            ),
        },
        "record_key_permutation": {
            "is_derangement": all(key_mapping[key] != key for key in ALL_KEYS),
            "max_abs_address_score_delta_after_unpermute": key_score_delta,
            "address_predictions_unchanged": base_predictions == key_address_predictions,
            "copy_value_hits_after_key_permutation": key_copy_hits,
            "passed": key_control_pass,
        },
    }


def _protocol_audit(data: dict) -> dict:
    train_set, heldout_set, all_set = set(TRAIN_KEYS), set(HELDOUT_KEYS), set(ALL_KEYS)
    query_prompts = _prompt_ids(ALL_KEYS, "query", data)
    record_prompts = _prompt_ids(ALL_KEYS, "record", data)
    query_tokens = set(query_prompts.reshape(-1).tolist())
    record_tokens = set(record_prompts.reshape(-1).tolist())
    query_factor_tokens = query_tokens - {BOS_ID, QUERY_ROLE_ID, SEP_ID}
    record_factor_tokens = record_tokens - {BOS_ID, RECORD_ROLE_ID, SEP_ID}
    rhs_tokens = set(data["rhs_map"].values())
    train_rhs = {data["rhs_map"][key] for key in TRAIN_KEYS}
    heldout_rhs = {data["rhs_map"][key] for key in HELDOUT_KEYS}
    pair_a_train = {a for a, _ in TRAIN_PAIRS}
    pair_b_train = {b for _, b in TRAIN_PAIRS}
    same_lhs_unique_rhs = all(
        len({data["rhs_map"][(a, b, slot)] for slot in range(SLOT_COUNT)}) == SLOT_COUNT
        for a, b in ALL_PAIRS
    )
    return {
        "excluded_pairs_exact": tuple(EXCLUDED_PAIRS) == ((0, 0), (1, 1), (2, 2), (3, 3)),
        "pair_split_exact_cover": train_set.isdisjoint(heldout_set) and train_set | heldout_set == all_set,
        "train_pair_count_32": len(TRAIN_PAIRS) == 32,
        "heldout_pair_count_12": len(HELDOUT_PAIRS) == 12,
        "train_record_count_96": len(TRAIN_KEYS) == 96,
        "heldout_record_count_36": len(HELDOUT_KEYS) == 36,
        "candidate_record_count_132": len(ALL_KEYS) == 132,
        "all_a_values_seen_in_train": pair_a_train == set(range(FACTOR_A_COUNT)),
        "all_b_values_seen_in_train": pair_b_train == set(range(FACTOR_B_COUNT)),
        "each_a_has_train_and_heldout": all(
            any(a0 == a for a0, _ in TRAIN_PAIRS) and any(a0 == a for a0, _ in HELDOUT_PAIRS)
            for a in range(FACTOR_A_COUNT)
        ),
        "query_record_factor_namespaces_disjoint": query_factor_tokens.isdisjoint(record_factor_tokens),
        "rhs_values_unique_132": len(rhs_tokens) == 132,
        "heldout_rhs_values_disjoint_from_train_sidecar": train_rhs.isdisjoint(heldout_rhs) and len(heldout_rhs) == 36,
        "rhs_values_absent_from_address_prompts": rhs_tokens.isdisjoint(query_tokens | record_tokens),
        "same_lhs_three_distinct_rhs_values": same_lhs_unique_rhs,
        "copy_mapping_is_bijective": len(set(data["rhs_map"].values())) == len(ALL_KEYS),
        "all_candidate_keys_cover_train_and_heldout": all_set == train_set | heldout_set,
    }


def run(steps: int = TRAIN_STEPS, *, seeds: Iterable[int] = SEEDS, arms: Iterable[str] = ARMS,
        include_negative_control: bool = True) -> dict:
    if isinstance(steps, bool) or not isinstance(steps, int) or steps <= 0:
        raise ValueError("steps must be a positive integer")
    seeds, arms = tuple(seeds), tuple(arms)
    if not seeds or not arms or any(arm not in ARMS for arm in arms):
        raise ValueError("seeds and valid arms must be non-empty")
    torch.set_num_threads(1)
    per_seed = []
    schedule_audits = []
    label_shuffle_rows = []
    for seed in seeds:
        data = build_seed_data(seed)
        schedule, schedule_sha = build_schedule(seed, steps)
        protocol_audit = _protocol_audit(data)
        schedule_audits.append({"seed": seed, **protocol_audit, "schedule_sha256": schedule_sha})
        arm_rows = []
        for arm in arms:
            (model, reader), training = _train_one(seed, data, schedule, arm)
            seen = _evaluate(model, reader, data, TRAIN_KEYS, ALL_KEYS, arm)
            unseen = _evaluate(model, reader, data, HELDOUT_KEYS, ALL_KEYS, arm)
            controls = _evaluate_controls(model, reader, data, arm, unseen)
            # Keep full score matrices transiently for invariance controls; the
            # artifact stores per-query margins and copy mass, not all 132 weights.
            seen.pop("score_matrix", None)
            seen.pop("candidate_order", None)
            unseen.pop("score_matrix", None)
            unseen.pop("candidate_order", None)
            arm_rows.append({
                "arm": arm,
                "training": training,
                "seen": seen,
                "unseen": unseen,
                "controls": controls,
            })
        if include_negative_control:
            for negative_arm in NEGATIVE_CONTROL_ARMS:
                if negative_arm not in arms:
                    continue
                (negative_model, negative_reader), negative_training = _train_one(
                    seed, data, schedule, negative_arm, shuffle_labels=True,
                )
                negative_unseen = _evaluate(
                    negative_model, negative_reader, data, HELDOUT_KEYS, ALL_KEYS, negative_arm,
                )
                hits = sum(bool(row["address_top1_correct"]) for row in negative_unseen["rows"])
                slot_hits = sum(bool(row["same_lhs_slot_top1_correct"]) for row in negative_unseen["rows"])
                negative_unseen.pop("score_matrix", None)
                negative_unseen.pop("candidate_order", None)
                label_shuffle_rows.append({
                    "seed": seed,
                    "arm": negative_arm,
                    "training": negative_training,
                    "unseen": negative_unseen,
                    "global_hits": hits,
                    "global_chance": 1.0 / len(ALL_KEYS),
                    "global_chance_upper_tail_p": _binomial_upper_tail(hits, len(HELDOUT_KEYS), 1.0 / len(ALL_KEYS)),
                    "same_lhs_slot_hits": slot_hits,
                    "same_lhs_slot_chance": 1.0 / SLOT_COUNT,
                    "same_lhs_slot_chance_upper_tail_p": _binomial_upper_tail(slot_hits, len(HELDOUT_KEYS), 1.0 / SLOT_COUNT),
                    "global_negative_control_pass": hits <= 2,
                    "same_lhs_negative_control_pass": slot_hits <= 19,
                })
        per_seed.append({
            "seed": seed,
            "data_identity": {
                "query_factor_mapping_sha256": data["query_factor_mapping_sha256"],
                "record_factor_mapping_sha256": data["record_factor_mapping_sha256"],
                "rhs_mapping_sha256": data["rhs_mapping_sha256"],
                "train_keys_sha256": data["train_keys_sha256"],
                "heldout_keys_sha256": data["heldout_keys_sha256"],
            },
            "arms": arm_rows,
        })
    # Fixed-identity and shared-learnable are the preregistered positive
    # controls. Independent-orthogonal remains a diagnostic projection arm.
    matched_control_arms = tuple(
        f"shared_transformer__bypass__{projection}"
        for projection in ("fixed_identity", "shared_learnable")
    )
    matched_control_all_seed = (
        set(matched_control_arms) <= set(arms)
        and all(
            all(
                next(row for row in seed_row["arms"] if row["arm"] == arm)["unseen"]["address_top1_accuracy"] == 1.0
                and next(row for row in seed_row["arms"] if row["arm"] == arm)["unseen"]["minimum_global_margin"] > 0.0
                and next(row for row in seed_row["arms"] if row["arm"] == arm)["unseen"]["minimum_same_lhs_slot_margin"] > 0.0
                for arm in matched_control_arms
            )
            for seed_row in per_seed
        )
    )
    paired_cross_attention_contrast = []
    for seed_row in per_seed:
        arm_index = {row["arm"]: row for row in seed_row["arms"]}
        seed_contrast = {"seed": seed_row["seed"], "pairs": []}
        for record_encoder in RECORD_ENCODERS:
            for projection in PROJECTIONS:
                bypass_arm = f"{record_encoder}__bypass__{projection}"
                active_arm = f"{record_encoder}__active__{projection}"
                if bypass_arm not in arm_index or active_arm not in arm_index:
                    continue
                bypass_row = arm_index[bypass_arm]
                active_row = arm_index[active_arm]
                bypass_result = bypass_row["unseen"]
                active_result = active_row["unseen"]
                bypass_pass = (
                    bypass_result["address_top1_accuracy"] == 1.0
                    and bypass_result["minimum_global_margin"] > 0.0
                    and bypass_result["minimum_same_lhs_slot_margin"] > 0.0
                )
                active_pass = (
                    active_result["address_top1_accuracy"] == 1.0
                    and active_result["minimum_global_margin"] > 0.0
                    and active_result["minimum_same_lhs_slot_margin"] > 0.0
                )
                seed_contrast["pairs"].append({
                    "record_encoder": record_encoder,
                    "projection": projection,
                    "bypass_pass": bypass_pass,
                    "active_pass": active_pass,
                    "active_only": active_pass and not bypass_pass,
                    "bypass_only": bypass_pass and not active_pass,
                    "bypass_accuracy": bypass_result["address_top1_accuracy"],
                    "active_accuracy": active_result["address_top1_accuracy"],
                    "bypass_minimum_global_margin": bypass_result["minimum_global_margin"],
                    "active_minimum_global_margin": active_result["minimum_global_margin"],
                    "active_cross_attention_gate": active_row["training"]["cross_attention_gate_value"],
                    "active_cross_attention_parameters_changed": active_row["training"]["cross_attention_parameter_changes"],
                })
        seed_contrast["bypass_pass_count"] = sum(row["bypass_pass"] for row in seed_contrast["pairs"])
        seed_contrast["active_pass_count"] = sum(row["active_pass"] for row in seed_contrast["pairs"])
        seed_contrast["active_only_count"] = sum(row["active_only"] for row in seed_contrast["pairs"])
        seed_contrast["bypass_only_count"] = sum(row["bypass_only"] for row in seed_contrast["pairs"])
        paired_cross_attention_contrast.append(seed_contrast)
    paired_model_init = all(
        len({row["training"]["initial_model_parameter_sha256"] for row in seed_row["arms"]}) == 1
        for seed_row in per_seed
    )
    paired_schedule = all(
        len({row["training"]["training_schedule_sha256"] for row in seed_row["arms"]}) == 1
        for seed_row in per_seed
    )
    gates = {
        "all_arms_share_paired_model_initialization_per_seed": paired_model_init,
        "all_arms_share_paired_training_schedule_per_seed": paired_schedule,
        "address_copy_top1_equivalence_all_arms_all_seeds": all(
            row["unseen"]["address_top1_accuracy"] == row["unseen"]["copy_value_top1_accuracy"]
            for seed_row in per_seed for row in seed_row["arms"]
        ),
        "protocol_audit_all_seeds": all(all(value for key, value in row.items() if key not in ("seed", "schedule_sha256")) for row in schedule_audits),
        "per_step_train_only_audit_all_arms_all_seeds": all(
            row["training"]["per_optimizer_step_train_only_audit"]
            for seed_row in per_seed for row in seed_row["arms"]
        ),
        "candidate_row_permutation_positive_control_all_arms_all_seeds": all(
            row["controls"]["candidate_row_permutation"]["passed"]
            for seed_row in per_seed for row in seed_row["arms"]
        ),
        "record_value_derangement_address_invariance_all_arms_all_seeds": all(
            row["controls"]["record_value_derangement"]["passed"]
            for seed_row in per_seed for row in seed_row["arms"]
        ),
        "record_key_permutation_preserves_address_and_breaks_copy_all_arms_all_seeds": all(
            row["controls"]["record_key_permutation"]["passed"]
            for seed_row in per_seed for row in seed_row["arms"]
        ),
        "shared_transformer_bypass_positive_controls_all_seeds": matched_control_all_seed,
        "active_cross_attention_qkvo_and_gate_update_all_arms_all_seeds": all(
            row["training"]["cross_attention_mode"] == "active"
            and row["training"]["cross_attention_contract_passed"]
            and row["training"]["cross_attention_changed_parameter_count"] == 5
            for seed_row in per_seed for row in seed_row["arms"]
            if row["training"]["cross_attention_mode"] == "active"
        ),
        "bypass_cross_attention_parameters_unchanged_all_arms_all_seeds": all(
            row["training"]["cross_attention_mode"] == "bypass"
            and row["training"]["cross_attention_contract_passed"]
            and row["training"]["cross_attention_changed_parameter_count"] == 0
            for seed_row in per_seed for row in seed_row["arms"]
            if row["training"]["cross_attention_mode"] == "bypass"
        ),
        "legacy_lcsi_record_encoder_updates_all_arms_all_seeds": all(
            row["training"]["changed_lcsi_record_encoder_parameter_count"] > 0
            for seed_row in per_seed for row in seed_row["arms"]
            if row["training"]["record_encoder"] == "legacy_lcsi"
        ),
        "shared_transformer_encoder_does_not_update_legacy_lcsi_mlp": all(
            row["training"]["changed_lcsi_record_encoder_parameter_count"] == 0
            for seed_row in per_seed for row in seed_row["arms"]
            if row["training"]["record_encoder"] == "shared_transformer"
        ),
        "soft_copy_bijection_mass_invariant_all_arms_all_seeds": all(
            row["unseen"]["soft_copy_gold_mass_matches_pointer_gold_mass"]
            and row["unseen"]["soft_copy_distribution_sum_min"] >= 0.99999
            and row["unseen"]["soft_copy_distribution_sum_max"] <= 1.00001
            for seed_row in per_seed for row in seed_row["arms"]
        ),
        "label_shuffle_global_negative_control_all_seeds": all(row["global_negative_control_pass"] for row in label_shuffle_rows),
        "label_shuffle_same_lhs_negative_control_all_seeds": all(row["same_lhs_negative_control_pass"] for row in label_shuffle_rows),
    }
    return {
        "schema_version": "adgi-44-symbol-pointer-copy-factorial-v1",
        "experiment": "44-symbol-3-slot-pointer-copy-real-lcsi-cross-attention-integration",
        "scope": "synthetic mechanism evidence only; invokes ADGINativeTransformer.encode_cognitive_state_records and the real TransformerBlock cross-attention path; not natural-language generalization or canonical 48-layer capability evidence",
        "seeds": list(seeds),
        "steps_per_arm_per_seed": steps,
        "model": {"profile": "mechanism_only", "n_layers": 1, "d_model": DIMENSION, "n_heads": 4, "n_kv_heads": 2, "d_ff": 64, "enable_lcsi": True, "context_types": 6, "cross_attention_gate_initial_value": 0.0},
        "protocol": {
            "factor_a_values": FACTOR_A_COUNT,
            "factor_b_values": FACTOR_B_COUNT,
            "excluded_pairs": [list(pair) for pair in EXCLUDED_PAIRS],
            "train_pairs": [list(pair) for pair in TRAIN_PAIRS],
            "heldout_pairs": [list(pair) for pair in HELDOUT_PAIRS],
            "slots_per_symbol": SLOT_COUNT,
            "train_records": len(TRAIN_KEYS),
            "heldout_records": len(HELDOUT_KEYS),
            "candidate_records": len(ALL_KEYS),
            "rhs_values_unique_and_sidecar_only": True,
            "lm_vocabulary_logits_used": False,
            "copy_address_accuracy_equivalence": "address_top1 and copy_value_top1 are algebraically equivalent under unique RHS; not independent capability gates",
            "record_encoders": list(RECORD_ENCODERS),
            "cross_attention_modes": list(CROSS_ATTENTION_MODES),
            "projection_modes": list(PROJECTIONS),
            "arms": list(arms),
            "legacy_lcsi_encoder_contract": "model.encode_cognitive_state_records(input_ids,type_ids,attention_mask) with positional field types 0..5; RHS values are not passed into the encoder",
            "shared_transformer_encoder_contract": "record address prompts use the same Transformer layer range as query prompts",
            "cross_attention_contract": "active arms pass encoded record vectors/masks to model.forward_layer_range(cognitive_state_mode='cross_attention'); active gate and Q/K/V/O projections must receive nonzero gradients and update; bypass modules must remain bitwise unchanged",
            "cross_attention_memory_ordering": "record vectors are sorted by canonical semantic record key before attention; pointer reader retains original candidate order",
            "cross_attention_modules": ["cognitive_state_cross_gate", "cognitive_state_cross_q.weight", "cognitive_state_cross_k.weight", "cognitive_state_cross_v.weight", "cognitive_state_cross_o.weight"],
            "matched_control_arms": list(matched_control_arms),
            "negative_control_arms": list(NEGATIVE_CONTROL_ARMS),
            "permutation_score_tolerance": PERMUTATION_SCORE_TOLERANCE,
            "permutation_score_tolerance_rationale": "float32 scaled-dot-product attention can vary slightly under record-row permutation; canonical semantic key ordering is applied before attention and scores are compared after restoring candidate order",
            "negative_control_familywise_alpha": 0.05,
            "negative_control_bonferroni_tests": len(SEEDS) * len(NEGATIVE_CONTROL_ARMS),
            "negative_control_thresholds": {
                "132_way_chance": "at most 2/36 hits per seed-by-arm (>=3 rejects chance at one-sided alpha 0.005)",
                "same_lhs_3_way_chance": "at most 19/36 hits per seed-by-arm (>=20 rejects chance at one-sided alpha 0.005)",
                "bonferroni_note": "10 planned seed-by-arm tests (5 seeds x 2 negative-control arms), Bonferroni alpha 0.005 per test; >=3/36 global or >=20/36 same-LHS hits rejects chance",
            },
        },
        "environment": {
            "python": sys.version,
            "torch": torch.__version__,
            "platform": platform.platform(),
            "device": "cpu",
            "torch_num_threads": torch.get_num_threads(),
        },
        "provenance": {
            "github_ref": os.environ.get("GITHUB_REF"),
            "github_sha": os.environ.get("GITHUB_SHA"),
            "github_run_id": os.environ.get("GITHUB_RUN_ID"),
        },
        "paired_cross_attention_contrast_per_seed": paired_cross_attention_contrast,
        "schedule_audit_per_seed": schedule_audits,
        "per_seed": per_seed,
        "label_shuffle_negative_control": label_shuffle_rows,
        "acceptance_gates": gates,
        "failed_acceptance_gates": [name for name, passed in gates.items() if not passed],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=TRAIN_STEPS)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.steps)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"failed_acceptance_gates": result["failed_acceptance_gates"]}, sort_keys=True))
    raise SystemExit(1 if result["failed_acceptance_gates"] else 0)


if __name__ == "__main__":
    main()
