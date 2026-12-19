"""Native Transformer factor-address transfer without shared symbol IDs.

Query and record symbols are encoded from two factor tokens plus distinct role
prefixes. Opaque symbol IDs are disjoint bookkeeping labels and never enter the
model. Diagonal factor pairs are held out; all individual factor tokens occur
in training. This is a synthetic native-Transformer mechanism experiment.
"""
from __future__ import annotations

import argparse
import itertools
import json
import random
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from scripts.context_multihop_variable_binding_experiment import build_model_for_seed

FACTOR_COUNT = 4
DIMENSION = 32
HELDOUT_PAIRS = ((0, 1), (1, 2), (2, 3), (3, 0))
ALL_PAIRS = tuple(itertools.product(range(FACTOR_COUNT), repeat=2))
TRAIN_PAIRS = tuple(pair for pair in ALL_PAIRS if pair not in HELDOUT_PAIRS)
SEEDS = (1729, 2718, 31415, 42424, 65537)
BOS_ID = 1
QUERY_ROLE_ID = 2
SEP_ID = 3
RECORD_ROLE_ID = 4
FACTOR_A_BASE = 10
FACTOR_B_BASE = 20
QUERY_NAMESPACE_BASE = 50_000
RECORD_NAMESPACE_BASE = 60_000
VOCAB_SIZE = 64


def _namespace_ids(pairs):
    query_ids = [QUERY_NAMESPACE_BASE + i for i, _ in enumerate(pairs)]
    record_ids = [RECORD_NAMESPACE_BASE + i for i, _ in enumerate(pairs)]
    if set(query_ids) & set(record_ids):
        raise AssertionError("query and record namespaces must be disjoint")
    return query_ids, record_ids


def _prompt_ids(pairs, role_id):
    return torch.tensor([
        [BOS_ID, role_id, FACTOR_A_BASE + a, FACTOR_B_BASE + b, SEP_ID]
        for a, b in pairs
    ], dtype=torch.long)


def _encode(model, pairs, role_id):
    prompt = _prompt_ids(pairs, role_id)
    if int(prompt.max()) >= model.config.vocab_size:
        raise AssertionError("factor prompt token exceeds model vocabulary")
    hidden = model.forward_layer_range(
        model.token_embedding(prompt),
        layer_start=0,
        layer_end=1,
    )["hidden_states"]
    return hidden[:, -1]


class CrossRoleAddressReader(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.query_projection = nn.Linear(d_model, d_model, bias=False)
        self.record_projection = nn.Linear(d_model, d_model, bias=False)
        self.log_temperature = nn.Parameter(torch.tensor(2.5))

    def forward(self, query_state, record_states):
        query = F.normalize(self.query_projection(query_state), dim=-1)
        records = F.normalize(self.record_projection(record_states), dim=-1)
        return query @ records.T * self.log_temperature.exp().clamp(max=100)


def _target_positions(query_values, candidate_values):
    index_by_value = {
        tuple(int(value) for value in candidate): index
        for index, candidate in enumerate(candidate_values)
    }
    return torch.tensor([
        index_by_value[tuple(int(value) for value in query)]
        for query in query_values
    ], dtype=torch.long)


def _namespace_ids_excluded_from_model_inputs(query_ids, record_ids, model_input_values):
    opaque_ids = set(query_ids) | set(record_ids)
    actual_inputs = {
        int(value) for value in torch.as_tensor(model_input_values).reshape(-1).tolist()
    }
    return opaque_ids.isdisjoint(actual_inputs)


def train_one(seed: int, steps: int):
    torch.manual_seed(seed)
    random.seed(seed)
    model = build_model_for_seed(seed)
    if model.config.vocab_size != VOCAB_SIZE or model.config.d_model != DIMENSION:
        raise AssertionError("unexpected native Transformer configuration")
    torch.manual_seed(seed + 500003)
    reader = CrossRoleAddressReader(model.config.d_model)
    optimizer = torch.optim.AdamW(
        list(model.parameters()) + list(reader.parameters()),
        lr=0.004,
        weight_decay=0.0,
    )
    train_pairs = torch.tensor(TRAIN_PAIRS, dtype=torch.long)
    labels = torch.arange(len(TRAIN_PAIRS), dtype=torch.long)
    losses = []
    for _ in range(steps):
        model.train()
        reader.train()
        optimizer.zero_grad(set_to_none=True)
        query_states = _encode(model, TRAIN_PAIRS, QUERY_ROLE_ID)
        record_states = _encode(model, TRAIN_PAIRS, RECORD_ROLE_ID)
        scores = reader(query_states, record_states)
        loss = F.cross_entropy(scores, labels)
        if not torch.isfinite(loss):
            raise RuntimeError("non-finite native Transformer factor-transfer loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            list(model.parameters()) + list(reader.parameters()), 1.0,
        )
        optimizer.step()
        losses.append(float(loss.detach()))
    model.eval()
    reader.eval()
    return (model, reader), {
        "seed": seed,
        "steps": steps,
        "loss_first_20": sum(losses[:20]) / min(20, len(losses)),
        "loss_last_20": sum(losses[-20:]) / min(20, len(losses)),
    }


@torch.no_grad()
def evaluate(model, reader):
    query_states = _encode(model, HELDOUT_PAIRS, QUERY_ROLE_ID)
    record_states = _encode(model, ALL_PAIRS, RECORD_ROLE_ID)
    targets = _target_positions(HELDOUT_PAIRS, ALL_PAIRS)
    predictions = reader(query_states, record_states).argmax(dim=-1)
    accuracy = float((predictions == targets).float().mean())
    permuted_pairs = [(a, (b + 1) % FACTOR_COUNT) for a, b in ALL_PAIRS]
    permuted_states = _encode(model, permuted_pairs, RECORD_ROLE_ID)
    permuted_targets = _target_positions(HELDOUT_PAIRS, permuted_pairs)
    permuted_predictions = reader(query_states, permuted_states).argmax(dim=-1)
    permutation_equivariance = float((permuted_predictions == permuted_targets).float().mean())
    swapped_pairs = [(b, a) for a, b in HELDOUT_PAIRS]
    swapped_query_states = _encode(model, swapped_pairs, QUERY_ROLE_ID)
    swapped_targets = _target_positions(swapped_pairs, ALL_PAIRS)
    swapped_predictions = reader(swapped_query_states, record_states).argmax(dim=-1)
    swapped_accuracy = float((swapped_predictions == swapped_targets).float().mean())
    swapped_original_accuracy = float((swapped_predictions == targets).float().mean())
    return {
        "heldout_accuracy": accuracy,
        "attribute_permutation_equivariance_accuracy": permutation_equivariance,
        "factor_order_swap_accuracy": swapped_accuracy,
        "factor_order_swap_original_target_accuracy": swapped_original_accuracy,
        "heldout_predictions": predictions.tolist(),
        "heldout_targets": targets.tolist(),
        "permuted_predictions": permuted_predictions.tolist(),
        "permuted_targets": permuted_targets.tolist(),
        "factor_order_swap_predictions": swapped_predictions.tolist(),
        "factor_order_swap_targets": swapped_targets.tolist(),
    }


def run(steps: int = 600):
    if isinstance(steps, bool) or not isinstance(steps, int) or steps <= 0:
        raise ValueError("steps must be a positive integer")
    query_ids, record_ids = _namespace_ids(ALL_PAIRS)
    model_input_values = torch.cat((
        _prompt_ids(TRAIN_PAIRS, QUERY_ROLE_ID).reshape(-1),
        _prompt_ids(TRAIN_PAIRS, RECORD_ROLE_ID).reshape(-1),
    ))
    opaque_ids_excluded = _namespace_ids_excluded_from_model_inputs(query_ids, record_ids, model_input_values)
    rows = []
    for seed in SEEDS:
        (model, reader), training = train_one(seed, steps)
        rows.append({"training": training, "evaluation": evaluate(model, reader)})
    accuracy = [row["evaluation"]["heldout_accuracy"] for row in rows]
    permutation = [row["evaluation"]["attribute_permutation_equivariance_accuracy"] for row in rows]
    swapped = [row["evaluation"]["factor_order_swap_accuracy"] for row in rows]
    swapped_original = [row["evaluation"]["factor_order_swap_original_target_accuracy"] for row in rows]
    gates = {
        "disjoint_symbol_namespaces": not bool(set(query_ids) & set(record_ids)),
        "opaque_symbol_ids_excluded_from_actual_training_inputs": opaque_ids_excluded,
        "all_factor_values_seen_in_each_position_during_training": all(
            any(pair[position] == factor for pair in TRAIN_PAIRS)
            for position in range(2) for factor in range(FACTOR_COUNT)
        ),
        "strict_heldout_accuracy_all_seeds": all(value >= 0.95 for value in accuracy),
        "attribute_permutation_equivariance_all_seeds": all(value >= 0.95 for value in permutation),
        "factor_order_swap_accuracy_all_seeds": all(value >= 0.95 for value in swapped),
        "factor_order_swap_changes_identity_all_seeds": all(value < 0.50 for value in swapped_original),
    }
    return {
        "experiment": "native_transformer_identity_breaking_factor_transfer",
        "claim_scope": "synthetic native-Transformer factor-address mechanism only; not natural-language generalization",
        "train_pairs": [list(pair) for pair in TRAIN_PAIRS],
        "heldout_pairs": [list(pair) for pair in HELDOUT_PAIRS],
        "positive_control": "record-side bijective attribute relabeling with target-position remapping",
        "negative_control": "query-side factor-role swap must resolve to the swapped ordered pair",
        "query_namespace_range": [min(query_ids), max(query_ids)],
        "record_namespace_range": [min(record_ids), max(record_ids)],
        "steps": steps,
        "seeds": list(SEEDS),
        "per_seed": rows,
        "mean_heldout_accuracy": sum(accuracy) / len(accuracy),
        "minimum_heldout_accuracy": min(accuracy),
        "mean_attribute_permutation_equivariance_accuracy": sum(permutation) / len(permutation),
        "mean_factor_order_swap_accuracy": sum(swapped) / len(swapped),
        "mean_factor_order_swap_original_target_accuracy": sum(swapped_original) / len(swapped_original),
        "gates": gates,
        "passed": all(gates.values()),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.steps)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"passed": result["passed"], "gates": result["gates"]}, sort_keys=True))
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
