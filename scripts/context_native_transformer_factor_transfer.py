"""Native Transformer factor-address transfer without shared symbol IDs.

Query and record symbols are encoded from two factor tokens plus distinct role
prefixes. Opaque symbol IDs are disjoint bookkeeping labels and never enter the
model. A distributed modular subset of factor pairs is held out; every factor
value remains seen in training. This is a synthetic native-Transformer mechanism experiment.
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

FACTOR_COUNT = 6
DIMENSION = 32
ALL_PAIRS = tuple(itertools.product(range(FACTOR_COUNT), repeat=2))
# Hold out a distributed set of non-diagonal compositions while every factor
# value remains represented in the training data.
HELDOUT_PAIRS = tuple(pair for pair in ALL_PAIRS if sum(pair) % 3 == 0)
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
    factor_pairs = torch.as_tensor(pairs, dtype=torch.long)
    if factor_pairs.ndim != 2 or factor_pairs.shape[1] != 2:
        raise ValueError("native prompt input must contain two factor indices")
    if factor_pairs.numel() and (
        int(factor_pairs.min()) < 0 or int(factor_pairs.max()) >= FACTOR_COUNT
    ):
        raise ValueError("factor index outside native prompt domain; symbol IDs are not accepted")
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


def train_one(seed: int, steps: int):
    torch.manual_seed(seed)
    random.seed(seed)
    model = build_model_for_seed(seed)
    if model.config.vocab_size != VOCAB_SIZE or model.config.d_model != DIMENSION:
        raise AssertionError("unexpected native Transformer configuration")
    torch.manual_seed(seed + 500003)
    reader = CrossRoleAddressReader(model.config.d_model)
    initial_parameters = [
        parameter.detach().clone()
        for parameter in list(model.parameters()) + list(reader.parameters())
    ]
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
    with torch.no_grad():
        train_queries = _encode(model, TRAIN_PAIRS, QUERY_ROLE_ID)
        train_records = _encode(model, TRAIN_PAIRS, RECORD_ROLE_ID)
        train_accuracy = float((reader(train_queries, train_records).argmax(dim=-1) == labels).float().mean())
        final_parameters = list(model.parameters()) + list(reader.parameters())
        delta_squared = sum(
            float((parameter.detach() - initial).pow(2).sum())
            for parameter, initial in zip(final_parameters, initial_parameters)
        )
        parameter_delta_norm = delta_squared ** 0.5
    return (model, reader), {
        "seed": seed,
        "steps": steps,
        "train_accuracy": train_accuracy,
        "parameter_delta_norm": parameter_delta_norm,
        "parameters_updated": parameter_delta_norm > 0.0,
        "loss_first_20": sum(losses[:20]) / min(20, len(losses)),
        "loss_last_20": sum(losses[-20:]) / min(20, len(losses)),
    }


@torch.no_grad()
def evaluate(model, reader):
    query_states = _encode(model, HELDOUT_PAIRS, QUERY_ROLE_ID)
    record_states = _encode(model, ALL_PAIRS, RECORD_ROLE_ID)
    targets = torch.tensor([ALL_PAIRS.index(pair) for pair in HELDOUT_PAIRS])
    predictions = reader(query_states, record_states).argmax(dim=-1)
    accuracy = float((predictions == targets).float().mean())
    prediction_by_pair = dict(zip(HELDOUT_PAIRS, predictions.tolist()))
    ordered_pairs = [(a, b) for a, b in HELDOUT_PAIRS
                     if a < b and (b, a) in set(HELDOUT_PAIRS)]
    order_checks = [
        prediction_by_pair[(a, b)] == ALL_PAIRS.index((a, b)) and
        prediction_by_pair[(b, a)] == ALL_PAIRS.index((b, a))
        for a, b in ordered_pairs
    ]
    order_distinguishability = sum(order_checks) / max(len(order_checks), 1)

    # Positive protocol check: permuting candidate rows' factor-B values and
    # remapping targets should preserve content-based retrieval under reindexing.
    permuted_pairs = [(a, (b + 1) % FACTOR_COUNT) for a, b in ALL_PAIRS]
    permuted_states = _encode(model, permuted_pairs, RECORD_ROLE_ID)
    permuted_predictions = reader(query_states, permuted_states).argmax(dim=-1)
    remapped_index = {pair: index for index, pair in enumerate(permuted_pairs)}
    remapped_targets = torch.tensor([remapped_index[pair] for pair in HELDOUT_PAIRS])
    relabeling_invariance = float((permuted_predictions == remapped_targets).float().mean())
    return {
        "heldout_accuracy": accuracy,
        "ordered_pair_swap_distinguishability_accuracy": order_distinguishability,
        "ordered_pair_swap_count": len(ordered_pairs),
        "record_relabeling_invariance_accuracy": relabeling_invariance,
        "heldout_predictions": predictions.tolist(),
        "heldout_targets": targets.tolist(),
        "relabeling_predictions": permuted_predictions.tolist(),
        "relabeling_targets": remapped_targets.tolist(),
    }


def run(steps: int = 600):
    if isinstance(steps, bool) or not isinstance(steps, int) or steps <= 0:
        raise ValueError("steps must be a positive integer")
    query_ids, record_ids = _namespace_ids(ALL_PAIRS)
    rows = []
    for seed in SEEDS:
        (model, reader), training = train_one(seed, steps)
        rows.append({"training": training, "evaluation": evaluate(model, reader)})
    accuracy = [row["evaluation"]["heldout_accuracy"] for row in rows]
    invariance = [row["evaluation"]["record_relabeling_invariance_accuracy"] for row in rows]
    order_accuracy = [row["evaluation"]["ordered_pair_swap_distinguishability_accuracy"] for row in rows]
    train_accuracy = [row["training"]["train_accuracy"] for row in rows]
    query_namespace_rejected = record_namespace_rejected = False
    try:
        _prompt_ids([(query_ids[0], 0)], QUERY_ROLE_ID)
    except ValueError:
        query_namespace_rejected = True
    try:
        _prompt_ids([(record_ids[0], 0)], RECORD_ROLE_ID)
    except ValueError:
        record_namespace_rejected = True
    gates = {
        "all_seed_parameters_updated": all(row["training"]["parameters_updated"] for row in rows),
        "disjoint_symbol_namespaces": not bool(set(query_ids) & set(record_ids)),
        "runtime_prompt_guard_rejects_namespace_ids": query_namespace_rejected and record_namespace_rejected,
        "all_factor_values_seen_in_each_position_during_training": all(
            any(a == factor for a, _ in TRAIN_PAIRS) and
            any(b == factor for _, b in TRAIN_PAIRS)
            for factor in range(FACTOR_COUNT)
        ),
        "training_fit_all_seeds": all(value >= 0.95 for value in train_accuracy),
        "strict_heldout_accuracy_all_seeds": all(value >= 0.95 for value in accuracy),
        "ordered_pair_swap_distinguishability_all_seeds": all(value == 1.0 for value in order_accuracy),
        "record_relabeling_invariance_all_seeds": all(value >= 0.95 for value in invariance),
    }
    return {
        "experiment": "native_transformer_identity_breaking_factor_transfer",
        "claim_scope": "synthetic native-Transformer factor-address mechanism under an explicit additive factor split; not unconstrained compositional or natural-language generalization",
        "train_pairs": [list(pair) for pair in TRAIN_PAIRS],
        "heldout_pairs": [list(pair) for pair in HELDOUT_PAIRS],
        "query_namespace_range": [min(query_ids), max(query_ids)],
        "record_namespace_range": [min(record_ids), max(record_ids)],
        "steps": steps,
        "seeds": list(SEEDS),
        "per_seed": rows,
        "mean_heldout_accuracy": sum(accuracy) / len(accuracy),
        "minimum_heldout_accuracy": min(accuracy),
        "mean_record_relabeling_invariance_accuracy": sum(invariance) / len(invariance),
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
