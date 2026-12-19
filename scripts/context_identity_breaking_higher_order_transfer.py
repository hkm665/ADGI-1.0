"""Higher-order identity-breaking transfer with independently encoded factors.

Six factor values form 216 three-way compositions. A distributed modular
subset is held out; every value at every factor position remains represented
in training. Query and record symbols use disjoint opaque namespaces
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

FACTOR_COUNT = 6
ARITY = 3
DIMENSION = 48
ALL_TUPLES = tuple(itertools.product(range(FACTOR_COUNT), repeat=ARITY))
# Distributed held-out compositions; each value at each factor position is
# still represented in training, avoiding the diagonal-only shortcut.
HELDOUT_TUPLES = tuple(value for value in ALL_TUPLES if sum(value) % 3 == 0)
TRAIN_TUPLES = tuple(value for value in ALL_TUPLES if value not in HELDOUT_TUPLES)
SEEDS = (1729, 2718, 31415, 42424, 65537)
QUERY_NAMESPACE_BASE = 30_000
RECORD_NAMESPACE_BASE = 40_000


def _validate_factor_tensor(tuples: torch.Tensor) -> bool:
    if not isinstance(tuples, torch.Tensor) or tuples.ndim != 2 or tuples.shape[1] != ARITY:
        raise ValueError("factor inputs must be an [N, ARITY] tensor")
    if tuples.dtype not in (torch.int32, torch.int64):
        raise ValueError("factor inputs must use an integer dtype")
    if tuples.numel() and (int(tuples.min()) < 0 or int(tuples.max()) >= FACTOR_COUNT):
        raise ValueError("model inputs must contain factor indices only, never namespace IDs")
    return True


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
        _validate_factor_tensor(tuples)
        value = sum(embedding(tuples[:, index])
                    for index, embedding in enumerate(self.query_factors))
        return F.normalize(self.query_projection(value), dim=-1)

    def encode_records(self, tuples: torch.Tensor) -> torch.Tensor:
        _validate_factor_tensor(tuples)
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
    with torch.no_grad():
        train_accuracy = float((model(train_tuples, train_tuples).argmax(dim=-1) == labels).float().mean())
    return model, {
        "seed": seed,
        "steps": steps,
        "train_accuracy": train_accuracy,
        "loss_first_20": sum(losses[:20]) / min(20, len(losses)),
        "loss_last_20": sum(losses[-20:]) / min(20, len(losses)),
    }


@torch.no_grad()
def evaluate(model: HigherOrderFactorAddressModel):
    queries = torch.tensor(HELDOUT_TUPLES, dtype=torch.long)
    records = torch.tensor(ALL_TUPLES, dtype=torch.long)
    target_by_tuple = {value: index for index, value in enumerate(ALL_TUPLES)}
    targets = torch.tensor([target_by_tuple[value] for value in HELDOUT_TUPLES])
    predictions = model(queries, records).argmax(dim=-1)
    accuracy = float((predictions == targets).float().mean())

    permuted_records = records.clone()
    permuted_records[:, 0] = (permuted_records[:, 0] + 1) % FACTOR_COUNT
    permuted_predictions = (
        model.encode_query(queries) @ model.encode_records(permuted_records).T
    ).argmax(dim=-1)
    corruption_accuracy = float((permuted_predictions == targets).float().mean())
    permuted_tuples = [((a + 1) % FACTOR_COUNT, b, c) for a, b, c in ALL_TUPLES]
    remapped_index = {value: index for index, value in enumerate(permuted_tuples)}
    remapped_targets = torch.tensor([remapped_index[value] for value in HELDOUT_TUPLES])
    relabel_equivariance = float((permuted_predictions == remapped_targets).float().mean())
    return {
        "heldout_accuracy": accuracy,
        "record_attribute_corruption_original_identity_accuracy": corruption_accuracy,
        "record_relabeling_equivariance_accuracy": relabel_equivariance,
        "heldout_predictions": predictions.tolist(),
        "heldout_targets": targets.tolist(),
        "corrupted_predictions": permuted_predictions.tolist(),
        "corrupted_original_identity_targets": targets.tolist(),
        "relabel_equivariance_targets": remapped_targets.tolist(),
    }


def run(steps: int = 800):
    if isinstance(steps, bool) or not isinstance(steps, int) or steps <= 0:
        raise ValueError("steps must be a positive integer")
    query_ids, record_ids = _namespace_ids(ALL_TUPLES)
    rows = []
    for seed in SEEDS:
        model, training = train_one(seed, steps)
        rows.append({"training": training, "evaluation": evaluate(model)})
    accuracy = [row["evaluation"]["heldout_accuracy"] for row in rows]
    corruption = [row["evaluation"]["record_attribute_corruption_original_identity_accuracy"] for row in rows]
    equivariance = [row["evaluation"]["record_relabeling_equivariance_accuracy"] for row in rows]
    train_accuracy = [row["training"]["train_accuracy"] for row in rows]
    factor_input_contract_verified = _validate_factor_tensor(torch.tensor(TRAIN_TUPLES, dtype=torch.long))
    gates = {
        "disjoint_symbol_namespaces": not bool(set(query_ids) & set(record_ids)),
        "runtime_factor_input_contract_enforced": factor_input_contract_verified,
        "all_factor_values_seen_in_each_position_during_training": all(
            any(value[position] == factor for value in TRAIN_TUPLES)
            for position in range(ARITY) for factor in range(FACTOR_COUNT)
        ),
        "training_fit_all_seeds": all(value >= 0.95 for value in train_accuracy),
        "strict_heldout_accuracy_all_seeds": all(value >= 0.95 for value in accuracy),
        "record_relabeling_equivariance_all_seeds": all(value >= 0.95 for value in equivariance),
    }
    return {
        "experiment": "identity_breaking_three_factor_compositional_transfer",
        "claim_scope": "synthetic three-factor address mechanism only; not natural-language generalization",
        "factor_count": FACTOR_COUNT,
        "arity": ARITY,
        "train_tuple_count": len(TRAIN_TUPLES),
        "heldout_tuples": [list(value) for value in HELDOUT_TUPLES],
        "query_namespace_range": [min(query_ids), max(query_ids)],
        "record_namespace_range": [min(record_ids), max(record_ids)],
        "steps": steps,
        "seeds": list(SEEDS),
        "per_seed": rows,
        "mean_heldout_accuracy": sum(accuracy) / len(accuracy),
        "minimum_heldout_accuracy": min(accuracy),
        "mean_record_attribute_corruption_original_identity_accuracy_diagnostic_only": sum(corruption) / len(corruption),
        "mean_record_relabeling_equivariance_accuracy": sum(equivariance) / len(equivariance),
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
