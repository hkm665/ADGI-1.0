"""Higher-order identity-breaking transfer with independently encoded factors.

Four factor values form 64 three-way compositions. The four diagonal triples
are held out; all individual factor values and the other 60 compositions are
seen during training. Query and record symbols use disjoint opaque namespaces
that are not model inputs. Synthetic mechanism evidence only.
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

FACTOR_COUNT = 4
ARITY = 3
DIMENSION = 48
HELDOUT_TUPLES = tuple(tuple((i + offset) % FACTOR_COUNT for offset in range(ARITY)) for i in range(FACTOR_COUNT))
ALL_TUPLES = tuple(itertools.product(range(FACTOR_COUNT), repeat=ARITY))
TRAIN_TUPLES = tuple(value for value in ALL_TUPLES if value not in HELDOUT_TUPLES)
SEEDS = (1729, 2718, 31415, 42424, 65537)
QUERY_NAMESPACE_BASE = 30_000
RECORD_NAMESPACE_BASE = 40_000


class HigherOrderFactorAddressModel(nn.Module):
    """Additive factor encoders with independent query/key parameter sets."""

    def __init__(self, dimension: int = DIMENSION):
        super().__init__()
        self.query_factors = nn.ModuleList(
            nn.Embedding(FACTOR_COUNT, dimension) for _ in range(ARITY)
        )
        self.record_factors = nn.ModuleList(
            nn.Embedding(FACTOR_COUNT, dimension) for _ in range(ARITY)
        )
        self.query_projection = nn.Linear(dimension, dimension, bias=False)
        self.record_projection = nn.Linear(dimension, dimension, bias=False)

    def encode_query(self, tuples: torch.Tensor) -> torch.Tensor:
        value = sum(embedding(tuples[:, index])
                    for index, embedding in enumerate(self.query_factors))
        return F.normalize(self.query_projection(value), dim=-1)

    def encode_records(self, tuples: torch.Tensor) -> torch.Tensor:
        value = sum(embedding(tuples[:, index])
                    for index, embedding in enumerate(self.record_factors))
        return F.normalize(self.record_projection(value), dim=-1)

    def forward(self, query_tuples: torch.Tensor, record_tuples: torch.Tensor):
        return self.encode_query(query_tuples) @ self.encode_records(record_tuples).T


def _namespace_ids(tuples):
    query_ids = [QUERY_NAMESPACE_BASE + index for index, _ in enumerate(tuples)]
    record_ids = [RECORD_NAMESPACE_BASE + index for index, _ in enumerate(tuples)]
    if set(query_ids) & set(record_ids):
        raise AssertionError("query and record namespaces must be disjoint")
    return query_ids, record_ids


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
    model = HigherOrderFactorAddressModel()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.02, weight_decay=0.0)
    train_tuples = torch.tensor(TRAIN_TUPLES, dtype=torch.long)
    labels = torch.arange(len(TRAIN_TUPLES), dtype=torch.long)
    losses = []
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        scores = model(train_tuples, train_tuples) * 14.0
        loss = F.cross_entropy(scores, labels)
        if not torch.isfinite(loss):
            raise RuntimeError("non-finite higher-order transfer loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        losses.append(float(loss.detach()))
    model.eval()
    return model, {
        "seed": seed,
        "steps": steps,
        "loss_first_20": sum(losses[:20]) / min(20, len(losses)),
        "loss_last_20": sum(losses[-20:]) / min(20, len(losses)),
    }


@torch.no_grad()
def evaluate(model: HigherOrderFactorAddressModel):
    queries = torch.tensor(HELDOUT_TUPLES, dtype=torch.long)
    records = torch.tensor(ALL_TUPLES, dtype=torch.long)
    targets = _target_positions(HELDOUT_TUPLES, ALL_TUPLES)
    predictions = model(queries, records).argmax(dim=-1)
    accuracy = float((predictions == targets).float().mean())
    permuted_tuples = [((a + 1) % FACTOR_COUNT, b, c) for a, b, c in ALL_TUPLES]
    permuted_records = torch.tensor(permuted_tuples, dtype=torch.long)
    permuted_targets = _target_positions(HELDOUT_TUPLES, permuted_tuples)
    permuted_predictions = model(queries, permuted_records).argmax(dim=-1)
    permutation_equivariance = float((permuted_predictions == permuted_targets).float().mean())
    swapped_tuples = [(value[1], value[0], *value[2:]) for value in HELDOUT_TUPLES]
    swapped_queries = torch.tensor(swapped_tuples, dtype=torch.long)
    swapped_targets = _target_positions(swapped_tuples, ALL_TUPLES)
    swapped_predictions = model(swapped_queries, records).argmax(dim=-1)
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


def run(steps: int = 800):
    if isinstance(steps, bool) or not isinstance(steps, int) or steps <= 0:
        raise ValueError("steps must be a positive integer")
    query_ids, record_ids = _namespace_ids(ALL_TUPLES)
    model_input_values = torch.tensor(TRAIN_TUPLES, dtype=torch.long)
    opaque_ids_excluded = _namespace_ids_excluded_from_model_inputs(query_ids, record_ids, model_input_values)
    rows = []
    for seed in SEEDS:
        model, training = train_one(seed, steps)
        rows.append({"training": training, "evaluation": evaluate(model)})
    accuracy = [row["evaluation"]["heldout_accuracy"] for row in rows]
    permutation = [row["evaluation"]["attribute_permutation_equivariance_accuracy"] for row in rows]
    swapped = [row["evaluation"]["factor_order_swap_accuracy"] for row in rows]
    swapped_original = [row["evaluation"]["factor_order_swap_original_target_accuracy"] for row in rows]
    gates = {
        "disjoint_symbol_namespaces": not bool(set(query_ids) & set(record_ids)),
        "opaque_symbol_ids_excluded_from_actual_training_inputs": opaque_ids_excluded,
        "all_factor_values_seen_in_each_position_during_training": all(
            any(value[position] == factor for value in TRAIN_TUPLES)
            for position in range(ARITY) for factor in range(FACTOR_COUNT)
        ),
        "strict_heldout_accuracy_all_seeds": all(value >= 0.95 for value in accuracy),
        "attribute_permutation_equivariance_all_seeds": all(value >= 0.95 for value in permutation),
        "factor_order_swap_accuracy_all_seeds": all(value >= 0.95 for value in swapped),
        "factor_order_swap_changes_identity_all_seeds": all(value < 0.50 for value in swapped_original),
    }
    return {
        "experiment": "identity_breaking_three_factor_compositional_transfer",
        "claim_scope": "synthetic three-factor address mechanism only; not natural-language generalization",
        "factor_count": FACTOR_COUNT,
        "arity": ARITY,
        "train_tuple_count": len(TRAIN_TUPLES),
        "heldout_tuples": [list(value) for value in HELDOUT_TUPLES],
        "positive_control": "record-side bijective factor relabeling with target-position remapping",
        "negative_control": "query-side first-two-factor role swap must resolve to the swapped ordered tuple",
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
    parser.add_argument("--steps", type=int, default=800)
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
