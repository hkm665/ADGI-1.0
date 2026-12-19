"""Identity-breaking compositional transfer control.

Query-side and record-side symbols occupy disjoint namespaces. Neither symbol ID
is fed to the model: each side is represented only by two factor attributes.
Training sees every factor pair except a sealed diagonal set. The test asks
whether independently parameterized query/key encoders can align unseen
compositions from factor evidence rather than shared symbol IDs.

This is a synthetic mechanism experiment, not a natural-language benchmark.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

FACTOR_COUNT = 4
DIMENSION = 32
HELDOUT_PAIRS = ((0, 0), (1, 1), (2, 2), (3, 3))
ALL_PAIRS = tuple((a, b) for a in range(FACTOR_COUNT) for b in range(FACTOR_COUNT))
TRAIN_PAIRS = tuple(pair for pair in ALL_PAIRS if pair not in HELDOUT_PAIRS)
SEEDS = (1729, 2718, 31415, 42424, 65537)
QUERY_NAMESPACE_BASE = 10_000
RECORD_NAMESPACE_BASE = 20_000


class FactorAddressModel(nn.Module):
    """Two independent encoders; no parameter is indexed by symbol identity."""

    def __init__(self, dimension: int = DIMENSION):
        super().__init__()
        self.query_factor_a = nn.Embedding(FACTOR_COUNT, dimension)
        self.query_factor_b = nn.Embedding(FACTOR_COUNT, dimension)
        self.record_factor_a = nn.Embedding(FACTOR_COUNT, dimension)
        self.record_factor_b = nn.Embedding(FACTOR_COUNT, dimension)
        self.query_projection = nn.Linear(dimension, dimension, bias=False)
        self.record_projection = nn.Linear(dimension, dimension, bias=False)

    def encode_query(self, pairs: torch.Tensor) -> torch.Tensor:
        value = self.query_factor_a(pairs[:, 0]) + self.query_factor_b(pairs[:, 1])
        return F.normalize(self.query_projection(value), dim=-1)

    def encode_records(self, pairs: torch.Tensor) -> torch.Tensor:
        value = self.record_factor_a(pairs[:, 0]) + self.record_factor_b(pairs[:, 1])
        return F.normalize(self.record_projection(value), dim=-1)

    def forward(self, query_pairs: torch.Tensor, record_pairs: torch.Tensor) -> torch.Tensor:
        return self.encode_query(query_pairs) @ self.encode_records(record_pairs).T


def _namespace_ids(pairs):
    """Return disjoint opaque symbol IDs; IDs are deliberately never model inputs."""
    query_ids = [QUERY_NAMESPACE_BASE + a * FACTOR_COUNT + b for a, b in pairs]
    record_ids = [RECORD_NAMESPACE_BASE + a * FACTOR_COUNT + b for a, b in pairs]
    if set(query_ids) & set(record_ids):
        raise AssertionError("query and record namespaces must be disjoint")
    return query_ids, record_ids


def train_one(seed: int, steps: int):
    torch.manual_seed(seed)
    random.seed(seed)
    model = FactorAddressModel()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.025, weight_decay=0.0)
    train_pairs = torch.tensor(TRAIN_PAIRS, dtype=torch.long)
    labels = torch.arange(len(TRAIN_PAIRS), dtype=torch.long)
    losses = []
    for _ in range(steps):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        scores = model(train_pairs, train_pairs) * 12.0
        loss = F.cross_entropy(scores, labels)
        if not torch.isfinite(loss):
            raise RuntimeError("non-finite identity-breaking training loss")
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
def evaluate(model: FactorAddressModel):
    queries = torch.tensor(HELDOUT_PAIRS, dtype=torch.long)
    records = torch.tensor(ALL_PAIRS, dtype=torch.long)
    target_by_pair = {pair: index for index, pair in enumerate(ALL_PAIRS)}
    targets = torch.tensor([target_by_pair[pair] for pair in HELDOUT_PAIRS])
    scores = model(queries, records) * 12.0
    predictions = scores.argmax(dim=-1)
    accuracy = float((predictions == targets).float().mean())

    # Negative control: permute one record-side factor's labels while leaving
    # query evidence and the learned model untouched.
    permuted_records = records.clone()
    permuted_records[:, 1] = (permuted_records[:, 1] + 1) % FACTOR_COUNT
    permuted_scores = model.encode_query(queries) @ model.encode_records(permuted_records).T
    permuted_predictions = permuted_scores.argmax(dim=-1)
    permuted_accuracy = float((permuted_predictions == targets).float().mean())

    return {
        "heldout_accuracy": accuracy,
        "attribute_permutation_accuracy": permuted_accuracy,
        "heldout_predictions": predictions.tolist(),
        "heldout_targets": targets.tolist(),
    }


def run(steps: int = 600):
    if isinstance(steps, bool) or not isinstance(steps, int) or steps <= 0:
        raise ValueError("steps must be a positive integer")
    query_ids, record_ids = _namespace_ids(ALL_PAIRS)
    rows = []
    for seed in SEEDS:
        model, training = train_one(seed, steps)
        rows.append({"training": training, "evaluation": evaluate(model)})
    per_seed = [row["evaluation"]["heldout_accuracy"] for row in rows]
    negative = [row["evaluation"]["attribute_permutation_accuracy"] for row in rows]
    gates = {
        "disjoint_symbol_namespaces": not bool(set(query_ids) & set(record_ids)),
        "symbol_ids_not_model_inputs": True,
        "all_factor_values_seen_during_training": all(
            any(a == factor or b == factor for a, b in TRAIN_PAIRS)
            for factor in range(FACTOR_COUNT)
        ),
        "strict_heldout_accuracy_all_seeds": all(value >= 0.95 for value in per_seed),
        "attribute_permutation_breaks_transfer_all_seeds": all(value < 0.50 for value in negative),
    }
    return {
        "experiment": "identity_breaking_factor_compositional_transfer",
        "claim_scope": "synthetic factor-address mechanism only; not natural-language generalization",
        "factor_count": FACTOR_COUNT,
        "train_pairs": [list(pair) for pair in TRAIN_PAIRS],
        "heldout_pairs": [list(pair) for pair in HELDOUT_PAIRS],
        "query_namespace_range": [min(query_ids), max(query_ids)],
        "record_namespace_range": [min(record_ids), max(record_ids)],
        "steps": steps,
        "seeds": list(SEEDS),
        "per_seed": rows,
        "mean_heldout_accuracy": sum(per_seed) / len(per_seed),
        "minimum_heldout_accuracy": min(per_seed),
        "mean_attribute_permutation_accuracy": sum(negative) / len(negative),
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
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\\n", encoding="utf-8")
    print(json.dumps({"passed": result["passed"], "gates": result["gates"]}, sort_keys=True))
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
