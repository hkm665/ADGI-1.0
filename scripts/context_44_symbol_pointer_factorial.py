"""Frozen 44-symbol / 3-slot pointer-copy and Q/K factorial experiment.

Synthetic mechanism evidence only; this is not a natural-language generalization claim.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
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

SEEDS = (10007, 20011, 30013, 40009, 50021, 60013, 70001, 80021, 90001, 100003)
STEPS = 600
MIN_ACCURACY = 1.0
DIMENSION = 32
VOCAB_SIZE = 320
BOS_ID, QUERY_ROLE_ID, SEP_ID, RECORD_ROLE_ID = 1, 2, 3, 4
QUERY_A_BASE, QUERY_B_BASE, QUERY_SLOT_BASE = 16, 24, 34
RECORD_A_BASE, RECORD_B_BASE, RECORD_SLOT_BASE = 40, 48, 58
RHS_VALUE_IDS = tuple(range(128, 128 + len(ALL_KEYS)))
PRIMARY_ARM = ("ctx", "ctx", "shared_learnable")
ENCODER_PATHS = (("ctx", "ctx"), ("raw", "raw"), ("ctx", "raw"), ("raw", "ctx"))
PROJECTIONS = ("fixed_identity", "shared_learnable", "independent_learnable")
ARMS = tuple((q, k, p) for q, k in ENCODER_PATHS for p in PROJECTIONS)


def _sha(value) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _derangement(values, rng: random.Random):
    values = list(values)
    if len(values) < 2:
        raise ValueError("derangement requires at least two values")
    shuffled = values[:]
    for _ in range(1000):
        rng.shuffle(shuffled)
        if all(a != b for a, b in zip(values, shuffled)):
            return dict(zip(values, shuffled))
    raise RuntimeError("could not construct a derangement")


def _permutation(rng: random.Random, count: int):
    values = list(range(count))
    rng.shuffle(values)
    return {i: value for i, value in enumerate(values)}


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
    rhs_values = list(RHS_VALUE_IDS)
    rng.shuffle(rhs_values)
    rhs_map = dict(zip(ALL_KEYS, rhs_values))
    return {
        "seed": seed, "query_maps": query_maps, "record_maps": record_maps,
        "rhs_map": rhs_map, "train_keys": TRAIN_KEYS,
        "heldout_keys": HELDOUT_KEYS, "all_keys": ALL_KEYS,
        "rhs_mapping_sha256": _sha([[list(k), rhs_map[k]] for k in ALL_KEYS]),
        "query_factor_mapping_sha256": _sha(query_maps),
        "record_factor_mapping_sha256": _sha(record_maps),
        "train_keys_sha256": _sha([list(k) for k in TRAIN_KEYS]),
        "heldout_keys_sha256": _sha([list(k) for k in HELDOUT_KEYS]),
    }


def _prompt_ids(keys, side: str, maps: dict) -> torch.Tensor:
    if side == "query":
        a_base, b_base, slot_base, role = (
            QUERY_A_BASE, QUERY_B_BASE, QUERY_SLOT_BASE, QUERY_ROLE_ID
        )
    elif side == "record":
        a_base, b_base, slot_base, role = (
            RECORD_A_BASE, RECORD_B_BASE, RECORD_SLOT_BASE, RECORD_ROLE_ID
        )
    else:
        raise ValueError("side must be query or record")
    rows = []
    for a, b, slot in keys:
        rows.append([
            BOS_ID, role, a_base + maps["a"][a],
            b_base + maps["b"][b], slot_base + maps["slot"][slot], SEP_ID,
        ])
    return torch.tensor(rows, dtype=torch.long)


def _encode(model, keys, side: str, data: dict, path: str):
    maps = data["query_maps"] if side == "query" else data["record_maps"]
    prompts = _prompt_ids(keys, side, maps)
    if path == "raw":
        # Explicit compositional baseline: mean of the three factor embeddings.
        return model.token_embedding(prompts[:, 2:5]).mean(dim=1)
    if path == "ctx":
        return model.forward_layer_range(
            model.token_embedding(prompts), layer_start=0, layer_end=1
        )["hidden_states"][:, 5]
    raise ValueError(f"unknown encoder path: {path}")


class PointerReader(nn.Module):
    def __init__(self, dimension: int, mode: str, seed: int):
        super().__init__()
        self.mode = mode
        self.shared = None
        self.query_projection = None
        self.record_projection = None
        if mode == "fixed_identity":
            pass
        elif mode == "shared_learnable":
            self.shared = nn.Linear(dimension, dimension, bias=False)
            nn.init.eye_(self.shared.weight)
        elif mode == "independent_learnable":
            self.query_projection = nn.Linear(dimension, dimension, bias=False)
            self.record_projection = nn.Linear(dimension, dimension, bias=False)
            generator = torch.Generator().manual_seed(seed + 91_007)
            q = torch.randn(dimension, dimension, generator=generator)
            k = torch.randn(dimension, dimension, generator=generator)
            with torch.no_grad():
                self.query_projection.weight.copy_(torch.linalg.qr(q).Q)
                self.record_projection.weight.copy_(torch.linalg.qr(k).Q)
        else:
            raise ValueError(f"unknown projection: {mode}")
        self.log_temperature = nn.Parameter(torch.tensor(2.0))

    def cosine_scores(self, query, records):
        if self.mode == "fixed_identity":
            q, k = query, records
        elif self.mode == "shared_learnable":
            q, k = self.shared(query), self.shared(records)
        else:
            q, k = self.query_projection(query), self.record_projection(records)
        return F.normalize(q, dim=-1) @ F.normalize(k, dim=-1).T

    def forward(self, query, records):
        return self.cosine_scores(query, records) * self.log_temperature.exp().clamp(max=40.0)


def build_model_for_seed(seed: int):
    torch.manual_seed(seed)
    return build_model(NativeTransformerConfig(
        vocab_size=VOCAB_SIZE, d_model=DIMENSION, n_layers=1,
        n_heads=4, n_kv_heads=2, d_ff=64, max_seq_len=8,
        dropout=0.0, context_types=6, tie_embeddings=False,
        enable_lcsi=True, enable_lcsi_role_conditioning=False,
        enable_lcsi_role_output_readout=False,
    ))


def _tensor_digest(tensor):
    raw = tensor.detach().to(device="cpu").contiguous().reshape(-1).view(torch.uint8).clone()
    payload = bytes(raw.untyped_storage())
    if len(payload) != raw.numel():
        raise RuntimeError("tensor byte payload length does not match uint8 view")
    return hashlib.sha256(payload).hexdigest()


def _module_digest(module):
    rows = []
    for name, value in list(module.named_parameters()) + list(module.named_buffers()):
        rows.append((name, _tensor_digest(value)))
    return _sha(rows)


def build_schedule(seed: int, steps: int):
    rng = random.Random(seed + 701_009)
    n = len(TRAIN_KEYS)
    rows, hashes = [], []
    for step in range(steps):
        query_order = list(range(n))
        candidate_order = list(range(n))
        rng.shuffle(query_order)
        rng.shuffle(candidate_order)
        payload = {
            "step": step, "query_order": query_order,
            "candidate_order": candidate_order,
            "train_keys_sha256": _sha([list(k) for k in TRAIN_KEYS]),
        }
        hashes.append(_sha(payload))
        rows.append((query_order, candidate_order))
    return rows, hashes


def train_one(seed: int, arm, schedule, step_hashes, *, label_shuffle=False):
    q_path, k_path, projection = arm
    data = build_seed_data(seed)
    torch.manual_seed(seed)
    model = build_model_for_seed(seed)
    reader = PointerReader(model.config.d_model, projection, seed)
    model_sha = _module_digest(model)
    reader_sha = _module_digest(reader)
    rng = random.Random(seed + 991_003)
    label_map = list(range(len(TRAIN_KEYS)))
    if label_shuffle:
        label_map = list(_derangement(label_map, rng).values())
    train_set = set(TRAIN_KEYS)
    optimizer = torch.optim.AdamW(
        [p for p in list(model.parameters()) + list(reader.parameters()) if p.requires_grad],
        lr=0.004, weight_decay=0.0,
    )
    losses = []
    step_audit_hashes = []
    for step_index, (query_order, candidate_order) in enumerate(schedule):
        # The complete optimizer-step schedule is checked before any forward pass.
        query_keys = [TRAIN_KEYS[i] for i in query_order]
        record_keys = [TRAIN_KEYS[i] for i in candidate_order]
        target_keys = [
            TRAIN_KEYS[label_map[i] if label_shuffle else i] for i in query_order
        ]
        if not (set(query_keys) <= train_set and set(record_keys) <= train_set
                and set(target_keys) <= train_set):
            raise AssertionError("held-out key entered an optimizer step")
        step_audit_hashes.append(_sha({
            "step": step_index, "queries": [list(k) for k in query_keys],
            "records": [list(k) for k in record_keys],
            "targets": [list(k) for k in target_keys],
        }))
        model.train()
        reader.train()
        optimizer.zero_grad(set_to_none=True)
        q_states = _encode(model, TRAIN_KEYS, "query", data, q_path)
        k_states = _encode(model, TRAIN_KEYS, "record", data, k_path)
        inverse_candidate = {original: position for position, original in enumerate(candidate_order)}
        targets = torch.tensor([
            inverse_candidate[label_map[i] if label_shuffle else i]
            for i in query_order
        ], dtype=torch.long)
        scores = reader(q_states[query_order], k_states[candidate_order])
        loss = F.cross_entropy(scores, targets)
        if not torch.isfinite(loss):
            raise RuntimeError("non-finite pointer retrieval loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            [p for p in list(model.parameters()) + list(reader.parameters()) if p.requires_grad],
            1.0,
        )
        optimizer.step()
        losses.append(float(loss.detach()))
    model.eval()
    reader.eval()
    return (model, reader, data), {
        "seed": seed, "arm": list(arm), "label_shuffle": label_shuffle,
        "steps": len(schedule), "initial_model_sha256": model_sha,
        "initial_reader_sha256": reader_sha,
        "schedule_step_sha256": list(step_hashes),
        "per_step_train_only_audit_sha256": step_audit_hashes,
        "per_step_train_only_audit_pass_count": len(step_audit_hashes),
        "per_step_train_only_audit_all_pass": len(step_audit_hashes) == len(schedule),
        "label_mapping_sha256": _sha(label_map),
        "label_mapping_is_derangement": (
            all(i != label_map[i] for i in range(len(label_map))) if label_shuffle else None
        ),
        "loss_first_20": statistics.mean(losses[:min(20, len(losses))]),
        "loss_last_20": statistics.mean(losses[-min(20, len(losses)):]),
    }


@torch.no_grad()
def evaluate(model, reader, query_keys, record_address_keys, record_rhs_ids,
             gold_rhs_map, data, arm):
    q_path, k_path, _ = arm
    q_states = _encode(model, query_keys, "query", data, q_path)
    r_states = _encode(model, record_address_keys, "record", data, k_path)
    scores = reader.cosine_scores(q_states, r_states)
    rhs_tensor = torch.tensor(record_rhs_ids, dtype=torch.long)
    rows = []
    key_to_index = {key: i for i, key in enumerate(record_address_keys)}
    for qi, query_key in enumerate(query_keys):
        weights = torch.softmax(scores[qi], dim=-1)
        pointer_index = int(weights.argmax().item())
        pointer_key = record_address_keys[pointer_index]
        pointer_rhs = int(rhs_tensor[pointer_index].item())
        gold_index = key_to_index[query_key]
        gold_score = float(scores[qi, gold_index].item())
        non_gold = scores[qi].clone()
        non_gold[gold_index] = float("-inf")
        global_margin = gold_score - float(non_gold.max().item())
        same_lhs_indices = [
            i for i, key in enumerate(record_address_keys)
            if key[:2] == query_key[:2] and key != query_key
        ]
        same_lhs_max = max(float(scores[qi, i].item()) for i in same_lhs_indices)
        same_lhs_margin = gold_score - same_lhs_max
        gold_rhs = int(gold_rhs_map[query_key])
        soft_copy = {int(record_rhs_ids[i]): float(weights[i].item())
                     for i in range(len(record_rhs_ids))}
        soft_copy_top1 = max(soft_copy, key=soft_copy.get)
        soft_copy_gold_mass = soft_copy.get(gold_rhs, 0.0)
        rows.append({
            "query_key": list(query_key),
            "pointer_top1_record_index": pointer_index,
            "pointer_top1_key": list(pointer_key),
            "pointer_top1_rhs_id": pointer_rhs,
            "soft_copy_distribution_sum": float(weights.sum().item()),
            "pointer_gold_record_mass": float(weights[gold_index].item()),
            "soft_copy_gold_mass": float(soft_copy_gold_mass),
            "soft_copy_gold_mass_equals_pointer_gold_record_mass": (
                abs(float(soft_copy_gold_mass) - float(weights[gold_index].item())) <= 1e-7
            ),
            "soft_copy_top1_rhs_id": int(soft_copy_top1),
            "pointer_copy_top1_id_consistent": pointer_rhs == int(soft_copy_top1),
            "gold_rhs_id": gold_rhs,
            "address_top1_correct": pointer_key == query_key,
            "copy_value_correct": pointer_rhs == gold_rhs,
            "end_to_end_correct": pointer_key == query_key and pointer_rhs == gold_rhs,
            "global_margin": global_margin,
            "same_lhs_slot_margin": same_lhs_margin,
        })
    canonical_indices = sorted(
        range(len(record_address_keys)), key=lambda i: record_address_keys[i]
    )
    canonical_scores = scores[:, canonical_indices].round(decimals=6)
    return {
        "canonical_address_scores_sha256": _tensor_digest(canonical_scores),
        "address_top1_accuracy": statistics.mean(r["address_top1_correct"] for r in rows),
        "copy_value_accuracy": statistics.mean(r["copy_value_correct"] for r in rows),
        "end_to_end_accuracy": statistics.mean(r["end_to_end_correct"] for r in rows),
        "positive_global_margin_count": sum(r["global_margin"] > 0 for r in rows),
        "global_margin_denominator": len(rows),
        "minimum_global_margin": min(r["global_margin"] for r in rows),
        "positive_same_lhs_margin_count": sum(r["same_lhs_slot_margin"] > 0 for r in rows),
        "same_lhs_margin_denominator": len(rows),
        "minimum_same_lhs_slot_margin": min(r["same_lhs_slot_margin"] for r in rows),
        "address_score_matrix_sha256": _tensor_digest(scores),
        "soft_copy_distribution_sum_min": min(r["soft_copy_distribution_sum"] for r in rows),
        "soft_copy_distribution_sum_max": max(r["soft_copy_distribution_sum"] for r in rows),
        "failed_address_query_keys": [
            r["query_key"] for r in rows if not r["address_top1_correct"]
        ],
        "failed_copy_query_keys": [
            r["query_key"] for r in rows if not r["copy_value_correct"]
        ],
        "nonpositive_global_margin_query_keys": [
            r["query_key"] for r in rows if r["global_margin"] <= 0
        ],
        "nonpositive_same_lhs_margin_query_keys": [
            r["query_key"] for r in rows if r["same_lhs_slot_margin"] <= 0
        ],
        "rows": rows,
    }


def _one_sided_binomial_tail(hits: int, trials: int, probability: float) -> float:
    return sum(math.comb(trials, k) * probability**k * (1-probability)**(trials-k)
               for k in range(hits, trials + 1))


def _paired_symmetry_comparison(arm_rows: list[dict]) -> dict:
    """Pair matched and asymmetric K paths within seed/query-encoder/projection."""
    pass_by_arm = {
        tuple(row["arm"]): bool(
            row["acceptance_gates"]["heldout_global_margin_positive_36_of_36"]
        )
        for row in arm_rows
    }
    if set(pass_by_arm) != set(ARMS):
        raise AssertionError("paired symmetry comparison requires all twelve arms")
    comparisons = []
    for query_encoder in ("ctx", "raw"):
        asymmetric_record_encoder = "raw" if query_encoder == "ctx" else "ctx"
        for projection in PROJECTIONS:
            matched_arm = (query_encoder, query_encoder, projection)
            asymmetric_arm = (query_encoder, asymmetric_record_encoder, projection)
            matched_pass = pass_by_arm[matched_arm]
            asymmetric_pass = pass_by_arm[asymmetric_arm]
            if matched_pass and not asymmetric_pass:
                outcome = "matched_win"
            elif asymmetric_pass and not matched_pass:
                outcome = "asymmetric_win"
            else:
                outcome = "tie"
            comparisons.append({
                "query_encoder": query_encoder,
                "projection": projection,
                "matched_arm": list(matched_arm),
                "asymmetric_arm": list(asymmetric_arm),
                "matched_pass": matched_pass,
                "asymmetric_pass": asymmetric_pass,
                "outcome": outcome,
            })
    matched_wins = sum(row["outcome"] == "matched_win" for row in comparisons)
    asymmetric_wins = sum(row["outcome"] == "asymmetric_win" for row in comparisons)
    ties = sum(row["outcome"] == "tie" for row in comparisons)
    if matched_wins >= 4 and asymmetric_wins == 0:
        seed_direction = "matched"
    elif asymmetric_wins >= 4 and matched_wins == 0:
        seed_direction = "asymmetric"
    else:
        seed_direction = "tie"
    return {
        "comparisons": comparisons,
        "matched_win_count": matched_wins,
        "asymmetric_win_count": asymmetric_wins,
        "tie_count": ties,
        "seed_direction": seed_direction,
        "positive_seed_rule": "at least 4 of 6 matched wins and zero asymmetric wins",
        "negative_seed_rule": "at least 4 of 6 asymmetric wins and zero matched wins",
    }


def _symmetry_summary(per_seed_rows: list[dict]) -> dict:
    directions = [
        row["symmetry_comparison"]["seed_direction"] for row in per_seed_rows
    ]
    positive = sum(value == "matched" for value in directions)
    negative = sum(value == "asymmetric" for value in directions)
    tied = sum(value == "tie" for value in directions)
    non_tied = positive + negative
    p_value = (
        _one_sided_binomial_tail(positive, non_tied, 0.5)
        if non_tied else 1.0
    )
    passed = positive >= 7 and negative == 0 and p_value <= 0.01
    return {
        "unit": "independent seed; six within-seed matched-vs-asymmetric arm pairs are summarized before inference",
        "positive_seed_count": positive,
        "negative_seed_count": negative,
        "tie_seed_count": tied,
        "non_tied_seed_count": non_tied,
        "one_sided_exact_sign_test_p": p_value,
        "required_positive_seeds": 7,
        "required_negative_seeds": 0,
        "per_seed_minimum_matched_wins": 4,
        "alpha": 0.01,
        "confirmatory_gate_pass": passed,
        "per_seed": [
            {
                "seed": row["seed"],
                "matched_win_count": row["symmetry_comparison"]["matched_win_count"],
                "asymmetric_win_count": row["symmetry_comparison"]["asymmetric_win_count"],
                "tie_count": row["symmetry_comparison"]["tie_count"],
                "seed_direction": row["symmetry_comparison"]["seed_direction"],
            }
            for row in per_seed_rows
        ],
    }


def _summary_control(result):
    rows = result["rows"]
    return {
        "hits": sum(row["address_top1_correct"] for row in rows),
        "copy_value_hits": sum(row["copy_value_correct"] for row in rows),
        "same_lhs_slot_hits": sum(
            row["pointer_top1_key"][:2] == row["query_key"][:2]
            and row["pointer_top1_key"][2] == row["query_key"][2]
            for row in rows
        ),
        "queries": len(rows),
    }


def _candidate_order_check(model, reader, data, arm, seed):
    base_rhs = [data["rhs_map"][k] for k in ALL_KEYS]
    base = evaluate(model, reader, HELDOUT_KEYS, ALL_KEYS, base_rhs, data["rhs_map"], data, arm)
    order = list(range(len(ALL_KEYS)))
    random.Random(seed + 440_017).shuffle(order)
    reordered_keys = [ALL_KEYS[i] for i in order]
    reordered_rhs = [base_rhs[i] for i in order]
    reordered = evaluate(
        model, reader, HELDOUT_KEYS, reordered_keys, reordered_rhs,
        data["rhs_map"], data, arm,
    )
    left = {tuple(r["query_key"]): (tuple(r["pointer_top1_key"]), r["pointer_top1_rhs_id"])
            for r in base["rows"]}
    right = {tuple(r["query_key"]): (tuple(r["pointer_top1_key"]), r["pointer_top1_rhs_id"])
             for r in reordered["rows"]}
    return {
        "candidate_row_permutation_invariant": (
            left == right
            and base["canonical_address_scores_sha256"] ==
                reordered["canonical_address_scores_sha256"]
        ),
        "base": base, "reordered": reordered,
        "candidate_order_indices": order,
        "candidate_order_keys": [list(ALL_KEYS[i]) for i in order],
        "permutation_sha256": _sha(order),
    }


def _controls(model, reader, data, arm, seed):
    original_rhs = [data["rhs_map"][k] for k in ALL_KEYS]
    baseline = evaluate(
        model, reader, HELDOUT_KEYS, ALL_KEYS, original_rhs,
        data["rhs_map"], data, arm,
    )

    rng = random.Random(seed + 551_119)
    rhs_derangement = _derangement(original_rhs, rng)
    deranged_rhs = [rhs_derangement[value] for value in original_rhs]
    value_deranged = evaluate(
        model, reader, HELDOUT_KEYS, ALL_KEYS, deranged_rhs,
        data["rhs_map"], data, arm,
    )

    key_derangement = _derangement(ALL_KEYS, random.Random(seed + 661_223))
    permuted_addresses = [key_derangement[k] for k in ALL_KEYS]
    key_permuted = evaluate(
        model, reader, HELDOUT_KEYS, permuted_addresses, original_rhs,
        data["rhs_map"], data, arm,
    )
    key_address_invariance = (
        baseline["address_top1_accuracy"] == key_permuted["address_top1_accuracy"]
        and all(
            abs(a["global_margin"] - b["global_margin"]) <= 1e-7
            and abs(a["same_lhs_slot_margin"] - b["same_lhs_slot_margin"]) <= 1e-7
            for a, b in zip(baseline["rows"], key_permuted["rows"])
        )
    )
    score_invariance = (
        baseline["address_score_matrix_sha256"] == value_deranged["address_score_matrix_sha256"]
        and all(
            abs(a["global_margin"] - b["global_margin"]) <= 1e-7
            and abs(a["same_lhs_slot_margin"] - b["same_lhs_slot_margin"]) <= 1e-7
            for a, b in zip(baseline["rows"], value_deranged["rows"])
        )
    )
    return {
        "record_value_derangement": {
            "is_derangement": all(a != b for a, b in zip(original_rhs, deranged_rhs)),
            "mapping_sha256": _sha([[list(k), rhs_derangement[data["rhs_map"][k]]]
                                    for k in ALL_KEYS]),
            "address_margin_invariant": score_invariance,
            "base": baseline, "deranged": value_deranged,
        },
        "record_key_permutation": {
            "is_derangement": all(a != b for a, b in zip(ALL_KEYS, permuted_addresses)),
            "mapping_sha256": _sha([[list(old), list(new)]
                                    for old, new in zip(ALL_KEYS, permuted_addresses)]),
            "address_margin_invariant": key_address_invariance,
            "evaluation": key_permuted,
            "summary": _summary_control(key_permuted),
        },
    }


def _inventory_audit(data):
    pair_set = set(ALL_PAIRS)
    train_set, heldout_set = set(TRAIN_PAIRS), set(HELDOUT_PAIRS)
    q_prompt = _prompt_ids(TRAIN_KEYS, "query", data["query_maps"])
    r_prompt = _prompt_ids(TRAIN_KEYS, "record", data["record_maps"])
    q_tokens = set(q_prompt.reshape(-1).tolist())
    r_tokens = set(r_prompt.reshape(-1).tolist())
    q_factor = q_tokens - {BOS_ID, QUERY_ROLE_ID, SEP_ID}
    r_factor = r_tokens - {BOS_ID, RECORD_ROLE_ID, SEP_ID}
    return {
        "excluded_pairs_exact": len(EXCLUDED_PAIRS) == 4 and
            set(EXCLUDED_PAIRS).isdisjoint(pair_set),
        "pair_inventory_exact_cover": len(pair_set) == 44 and
            pair_set == train_set | heldout_set and not train_set & heldout_set,
        "train_heldout_pair_counts": len(train_set) == 32 and len(heldout_set) == 12,
        "all_a_values_seen_in_train": all(any(a == x for x, _ in TRAIN_PAIRS)
                                          for a in range(FACTOR_A_COUNT)),
        "all_b_values_seen_in_train": all(any(b == x for _, x in TRAIN_PAIRS)
                                          for b in range(FACTOR_B_COUNT)),
        "train_heldout_record_counts": len(TRAIN_KEYS) == 96 and len(HELDOUT_KEYS) == 36,
        "candidate_count": len(ALL_KEYS) == 132,
        "query_record_factor_slot_namespaces_disjoint": q_factor.isdisjoint(r_factor),
        "rhs_values_bijective": len(set(data["rhs_map"].values())) == 132,
        "all_rhs_absent_from_address_prompts": set(data["rhs_map"].values()).isdisjoint(q_tokens | r_tokens),
        "copy_mapping_is_bijective": len(set(data["rhs_map"].values())) == len(ALL_KEYS),
    }


def run(steps: int = STEPS, seeds=SEEDS, include_negative_control: bool = True) -> dict:
    if isinstance(steps, bool) or not isinstance(steps, int) or steps <= 0:
        raise ValueError("steps must be a positive integer")
    torch.set_num_threads(1)
    per_seed = []
    gate_rows = []
    for seed in seeds:
        data = build_seed_data(seed)
        audit = _inventory_audit(data)
        schedule, step_hashes = build_schedule(seed, steps)
        arm_rows = []
        trained = {}
        for arm in ARMS:
            (model, reader, _), training = train_one(seed, arm, schedule, step_hashes)
            evaluation = _candidate_order_check(model, reader, data, arm, seed)
            controls = _controls(model, reader, data, arm, seed)
            trained[arm] = (model, reader)
            base = evaluation["base"]
            value_deranged = controls["record_value_derangement"]["deranged"]
            key_control = controls["record_key_permutation"]["evaluation"]
            gates = {
                "heldout_address_accuracy_36_of_36": base["address_top1_accuracy"] == 1.0,
                "heldout_copy_accuracy_36_of_36": base["copy_value_accuracy"] == 1.0,
                "heldout_global_margin_positive_36_of_36": (
                    base["positive_global_margin_count"] == 36
                    and base["minimum_global_margin"] > 0
                ),
                "same_lhs_slot_margin_positive_36_of_36": (
                    base["positive_same_lhs_margin_count"] == 36
                    and base["minimum_same_lhs_slot_margin"] > 0
                ),
                "candidate_row_permutation_invariant": evaluation["candidate_row_permutation_invariant"],
                "per_step_train_only_audit": training["per_step_train_only_audit_all_pass"],
                "soft_copy_gold_mass_matches_pointer_gold_mass": all(
                    row["soft_copy_gold_mass_equals_pointer_gold_record_mass"]
                    for row in base["rows"]
                ),
                "pointer_and_soft_copy_top1_are_same_bijective_value": all(
                    row["pointer_copy_top1_id_consistent"] for row in base["rows"]
                ),
                "value_derangement_preserves_address_margins": (
                    controls["record_value_derangement"]["address_margin_invariant"]
                    and all(abs(a["global_margin"] - b["global_margin"]) <= 1e-7
                            for a, b in zip(base["rows"], value_deranged["rows"]))
                ),
                "record_key_permutation_preserves_address_retrieval": (
                    controls["record_key_permutation"]["address_margin_invariant"]
                    and key_control["address_top1_accuracy"] == base["address_top1_accuracy"]
                ),
                "record_key_permutation_breaks_copy_binding": (
                    sum(r["copy_value_correct"] for r in key_control["rows"]) <= 2
                ),
            }
            arm_rows.append({
                "arm": list(arm), "training": training,
                "candidate_order": evaluation,
                "controls": controls, "acceptance_gates": gates,
                "failed_acceptance_gates": [k for k, v in gates.items() if not v],
            })
        symmetry_comparison = _paired_symmetry_comparison(arm_rows)
        negative = None
        if include_negative_control:
            arm = PRIMARY_ARM
            (model, reader, _), training = train_one(
                seed, arm, schedule, step_hashes, label_shuffle=True,
            )
            negative_eval = evaluate(
                model, reader, HELDOUT_KEYS, ALL_KEYS,
                [data["rhs_map"][k] for k in ALL_KEYS],
                data["rhs_map"], data, arm,
            )
            rows = negative_eval["rows"]
            global_hits = sum(r["address_top1_correct"] for r in rows)
            same_lhs_hits = 0
            for row in rows:
                q = tuple(row["query_key"])
                same_candidates = [i for i, key in enumerate(ALL_KEYS) if key[:2] == q[:2]]
                q_state = _encode(model, [q], "query", data, arm[0])
                r_state = _encode(model, [ALL_KEYS[i] for i in same_candidates], "record", data, arm[1])
                local = reader.cosine_scores(q_state, r_state).argmax(-1).item()
                if ALL_KEYS[same_candidates[local]] == q:
                    same_lhs_hits += 1
            global_p = _one_sided_binomial_tail(global_hits, 36, 1/132)
            same_p = _one_sided_binomial_tail(same_lhs_hits, 36, 1/3)
            negative = {
                "training": training, "evaluation": negative_eval,
                "global_132_way": {
                    "hits": global_hits, "queries": 36, "chance": 1/132,
                    "one_sided_exact_p": global_p, "bonferroni_alpha_per_test": 0.0025,
                    "negative_control_pass": global_hits <= 3,
                },
                "same_lhs_3_way": {
                    "hits": same_lhs_hits, "queries": 36, "chance": 1/3,
                    "one_sided_exact_p": same_p, "bonferroni_alpha_per_test": 0.0025,
                    "negative_control_pass": same_lhs_hits <= 20,
                },
            }
        rhs_rows = [[list(k), data["rhs_map"][k]] for k in ALL_KEYS]
        per_seed.append({
            "seed": seed, "inventory_audit": audit,
            "split": {
                "excluded_pairs": [list(x) for x in EXCLUDED_PAIRS],
                "train_pairs": [list(x) for x in TRAIN_PAIRS],
                "heldout_pairs": [list(x) for x in HELDOUT_PAIRS],
                "train_keys": [list(x) for x in TRAIN_KEYS],
                "heldout_keys": [list(x) for x in HELDOUT_KEYS],
                "rhs_mapping": rhs_rows,
                "query_factor_maps": data["query_maps"],
                "record_factor_maps": data["record_maps"],
                "rhs_mapping_sha256": data["rhs_mapping_sha256"],
                "query_factor_mapping_sha256": data["query_factor_mapping_sha256"],
                "record_factor_mapping_sha256": data["record_factor_mapping_sha256"],
            },
            "training_schedule": [
                {
                    "step": step_index,
                    "query_order": query_order,
                    "candidate_order": candidate_order,
                }
                for step_index, (query_order, candidate_order) in enumerate(schedule)
            ],
            "schedule_step_sha256": step_hashes,
            "arms": arm_rows, "symmetry_comparison": symmetry_comparison,
            "label_shuffle_negative_control": negative,
        })
        gate_rows.append({
            "inventory": all(audit.values()),
            "all_arms_share_initial_model": len({
                row["training"]["initial_model_sha256"] for row in arm_rows
            }) == 1,
            "all_arms_share_schedule": len({
                _sha(row["training"]["schedule_step_sha256"]) for row in arm_rows
            }) == 1,
            "all_control_audits": all(
                all(row["acceptance_gates"][key] for key in (
                    "same_lhs_slot_margin_positive_36_of_36",
                    "candidate_row_permutation_invariant",
                    "per_step_train_only_audit",
                    "soft_copy_gold_mass_matches_pointer_gold_mass",
                    "pointer_and_soft_copy_top1_are_same_bijective_value",
                    "value_derangement_preserves_address_margins",
                    "record_key_permutation_preserves_address_retrieval",
                    "record_key_permutation_breaks_copy_binding",
                ))
                for row in arm_rows
            ),
            "label_shuffle": (
                negative is None or (
                    negative["global_132_way"]["negative_control_pass"]
                    and negative["same_lhs_3_way"]["negative_control_pass"]
                )
            ),
        })
    symmetry_summary = _symmetry_summary(per_seed)
    gates = {
        "all_seed_inventory_audits": all(row["inventory"] for row in gate_rows),
        "all_arms_share_paired_initial_model_and_schedule": all(
            row["all_arms_share_initial_model"] and row["all_arms_share_schedule"]
            for row in gate_rows
        ),
        "all_control_audits_pass": all(row["all_control_audits"] for row in gate_rows),
        "paired_qk_symmetry_confirmatory_test_passes": symmetry_summary["confirmatory_gate_pass"],
        "label_shuffle_negative_control_passes_every_seed": all(row["label_shuffle"] for row in gate_rows),
        "frozen_split_is_exact": (
            len(ALL_PAIRS) == 44 and len(TRAIN_PAIRS) == 32
            and len(HELDOUT_PAIRS) == 12 and len(TRAIN_KEYS) == 96
            and len(HELDOUT_KEYS) == 36 and len(ALL_KEYS) == 132
        ),
    }
    return {
        "schema_version": 2,
        "experiment": "confirmatory_frozen_44_symbol_3_slot_pointer_copy_qk_symmetry",
        "claim_scope": (
            "synthetic 44-symbol factor-composition address retrieval with 3 slots, "
            "132 unique RHS values, explicit pointer-copy and Q/K encoder-path x projection factorial; "
            "not natural-language generalization"
        ),
        "protocol": {
            "factor_a_count": FACTOR_A_COUNT, "factor_b_count": FACTOR_B_COUNT,
            "excluded_pairs": [list(x) for x in EXCLUDED_PAIRS],
            "heldout_pairs": [list(x) for x in HELDOUT_PAIRS],
            "train_pair_count": len(TRAIN_PAIRS), "heldout_pair_count": len(HELDOUT_PAIRS),
            "train_record_count": len(TRAIN_KEYS), "heldout_record_count": len(HELDOUT_KEYS),
            "candidate_record_count": len(ALL_KEYS), "slot_count": SLOT_COUNT,
            "rhs_values_globally_unique": True,
            "global_chance": 1/132, "same_lhs_slot_chance": 1/3,
            "negative_control_multiplicity": {
                "familywise_alpha": 0.05,
                "tests": 20,
                "bonferroni_alpha_per_test": 0.0025,
                "global_132_way_reject_at_hits": 4,
                "global_132_way_accept_at_most_hits": 3,
                "same_lhs_3_way_reject_at_hits": 21,
                "same_lhs_3_way_accept_at_most_hits": 20,
            },
            "positive_margin_gate": "36/36 and minimum margin > 0",
            "confirmatory_seed_policy": (
                "10 new seeds disjoint from the exploratory PR227 and PR228 seed sets"
            ),
            "symmetry_comparison_gate": (
                "Within each seed, pair matched and asymmetric K paths for each query encoder "
                "and projection. A positive seed requires >=4/6 matched wins and zero asymmetric wins. "
                "At least 7/10 positive seeds and zero negative seeds are required; one-sided exact "
                "seed-level sign-test alpha <= 0.01."
            ),
            "factorial_arms": [
                {"query_encoder": q, "record_encoder": k, "projection": p}
                for q, k, p in ARMS
            ],
            "primary_negative_control_arm": list(PRIMARY_ARM),
            "copy_metrics_note": (
                "Unique RHS values make pointer-top1 and copy-top1 a bijective remapping; "
                "they are reported separately but are not independent capability evidence."
            ),
        },
        "steps_per_seed": steps, "seeds": list(seeds),
        "per_seed": per_seed, "symmetry_comparison": symmetry_summary,
        "acceptance_gates": gates,
        "failed_acceptance_gates": [k for k, v in gates.items() if not v],
        "provenance": {
            "python": platform.python_version(), "torch": str(torch.__version__),
            "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=STEPS)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.steps)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({
        "failed_acceptance_gates": result["failed_acceptance_gates"],
        "acceptance_gates": result["acceptance_gates"],
    }, sort_keys=True))
    raise SystemExit(1 if result["failed_acceptance_gates"] else 0)


if __name__ == "__main__":
    main()
