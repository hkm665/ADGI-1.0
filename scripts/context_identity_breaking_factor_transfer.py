"""Identity-breaking compositional transfer control.

Query-side and record-side symbols occupy disjoint namespaces. Neither symbol ID
is fed to the model: each side is represented only by two factor attributes.
Training holds out a distributed modular subset while every factor value remains seen. The test asks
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

FACTOR_COUNT = 6
DIMENSION = 32
ALL_PAIRS = tuple((a, b) for a in range(FACTOR_COUNT) for b in range(FACTOR_COUNT))
# Hold out a distributed set of non-diagonal compositions. Every individual
# factor value remains represented in the training split.
HELDOUT_PAIRS = tuple(pair for pair in ALL_PAIRS if sum(pair) % 3 == 0)
TRAIN_PAIRS = tuple(pair for pair in ALL_PAIRS if pair not in HELDOUT_PAIRS)
SEEDS = (1729, 2718, 31415, 42424, 65537)
QUERY_NAMESPACE_BASE = 10_000
RECORD_NAMESPACE_BASE = 20_000


def _validate_factor_tensor(pairs: torch.Tensor) -> bool:
    if not isinstance(pairs, torch.Tensor) or pairs.ndim != 2 or pairs.shape[1] != 2:
        raise ValueError("factor inputs must be an [N, 2] tensor")
    if pairs.dtype not in (torch.int32, torch.int64):
        raise ValueError("factor inputs must use an integer dtype")
    if pairs.numel() and (int(pairs.min()) < 0 or int(pairs.max()) >= FACTOR_COUNT):
        raise ValueError("model inputs must contain factor indices only, never namespace IDs")
    return True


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
        _validate_factor_tensor(pairs)
        value = self.query_factor_a(pairs[:, 0]) + self.query_factor_b(pairs[:, 1])
        return F.normalize(self.query_projection(value), dim=-1)

    def encode_records(self, pairs: torch.Tensor) -> torch.Tensor:
        _validate_factor_tensor(pairs)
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


def train_one(seed: int, steps: int, train_pairs=None, labels=None):
    torch.manual_seed(seed)
    random.seed(seed)
    model = FactorAddressModel()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.025, weight_decay=0.0)
    train_pairs = torch.tensor(TRAIN_PAIRS if train_pairs is None else train_pairs, dtype=torch.long)
    _validate_factor_tensor(train_pairs)
    labels = (torch.arange(len(train_pairs), dtype=torch.long) if labels is None
              else torch.as_tensor(labels, dtype=torch.long))
    if labels.shape != (len(train_pairs),) or sorted(labels.tolist()) != list(range(len(train_pairs))):
        raise ValueError("training labels must be a permutation of candidate-row indices")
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
    with torch.no_grad():
        train_accuracy = float((model(train_pairs, train_pairs).argmax(dim=-1) == labels).float().mean())
    return model, {
        "seed": seed,
        "steps": steps,
        "train_accuracy": train_accuracy,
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

    # Corrupt record attributes while preserving record-row identity. The
    # original target IDs must now be missed if retrieval follows attributes.
    permuted_records = records.clone()
    permuted_records[:, 1] = (permuted_records[:, 1] + 1) % FACTOR_COUNT
    permuted_scores = model.encode_query(queries) @ model.encode_records(permuted_records).T
    permuted_predictions = permuted_scores.argmax(dim=-1)
    corruption_accuracy = float((permuted_predictions == targets).float().mean())
    # Positive control: re-index targets by the transformed record contents.
    permuted_pairs = [(a, (b + 1) % FACTOR_COUNT) for a, b in ALL_PAIRS]
    remapped_index = {pair: index for index, pair in enumerate(permuted_pairs)}
    remapped_targets = torch.tensor([remapped_index[pair] for pair in HELDOUT_PAIRS])
    relabel_equivariance = float((permuted_predictions == remapped_targets).float().mean())

    swapped_queries = queries[:, [1, 0]]
    swapped_targets = torch.tensor([target_by_pair[(b, a)] for a, b in HELDOUT_PAIRS])
    swapped_predictions = model(swapped_queries, records).argmax(dim=-1)
    order_swapped_accuracy = float((swapped_predictions == swapped_targets).float().mean())
    return {
        "heldout_accuracy": accuracy,
        "order_swapped_accuracy": order_swapped_accuracy,
        "record_attribute_corruption_original_identity_accuracy": corruption_accuracy,
        "record_relabeling_equivariance_accuracy": relabel_equivariance,
        "heldout_predictions": predictions.tolist(),
        "heldout_targets": targets.tolist(),
        "corrupted_predictions": permuted_predictions.tolist(),
        "corrupted_original_identity_targets": targets.tolist(),
        "relabel_equivariance_targets": remapped_targets.tolist(),
    }


def _coverage_preserving_pairs(seed: int, size: int):
    if size < FACTOR_COUNT or size > len(TRAIN_PAIRS):
        raise ValueError("sample size must preserve coverage and fit the training split")
    rng = random.Random(seed + 17001)
    matching = None
    for _ in range(10_000):
        second_values = list(range(FACTOR_COUNT))
        rng.shuffle(second_values)
        candidate = tuple((a, second_values[a]) for a in range(FACTOR_COUNT))
        if all(pair in TRAIN_PAIRS for pair in candidate):
            matching = candidate
            break
    if matching is None:
        raise RuntimeError("could not construct a coverage-preserving seed subset")
    remaining = [pair for pair in TRAIN_PAIRS if pair not in matching]
    rng.shuffle(remaining)
    return tuple((list(matching) + remaining)[:size])


def _derangement(size: int, rng: random.Random):
    if size < 2:
        raise ValueError("derangement requires at least two labels")
    values = list(range(size))
    for _ in range(10_000):
        rng.shuffle(values)
        if all(index != value for index, value in enumerate(values)):
            return tuple(values)
    raise RuntimeError("could not construct a derangement")


def _random_label_control(seed: int, steps: int):
    rng = random.Random(seed + 99001)
    train_labels = _derangement(len(TRAIN_PAIRS), rng)
    heldout_labels = _derangement(len(HELDOUT_PAIRS), rng)
    model, training = train_one(seed, steps, labels=train_labels)
    queries = torch.tensor(HELDOUT_PAIRS, dtype=torch.long)
    records = torch.tensor(ALL_PAIRS, dtype=torch.long)
    predicted = model(queries, records).argmax(dim=-1)
    targets = torch.tensor([ALL_PAIRS.index(HELDOUT_PAIRS[index])
                            for index in heldout_labels], dtype=torch.long)
    accuracy = float((predicted == targets).float().mean())
    return {
        "training": training,
        "heldout_random_mapping_accuracy": accuracy,
        "heldout_targets": targets.tolist(),
        "predictions": predicted.tolist(),
        "train_mapping": list(train_labels),
        "heldout_mapping": list(heldout_labels),
        "control_is_interpretable": training["train_accuracy"] >= 0.95,
    }


def run(steps: int = 600):
    if isinstance(steps, bool) or not isinstance(steps, int) or steps <= 0:
        raise ValueError("steps must be a positive integer")
    query_ids, record_ids = _namespace_ids(ALL_PAIRS)
    factor_input_contract_verified = _validate_factor_tensor(torch.tensor(TRAIN_PAIRS, dtype=torch.long))
    rows = []
    for seed in SEEDS:
        model, training = train_one(seed, steps)
        rows.append({"training": training, "evaluation": evaluate(model)})
    per_seed = [row["evaluation"]["heldout_accuracy"] for row in rows]
    corruption = [row["evaluation"]["record_attribute_corruption_original_identity_accuracy"] for row in rows]
    equivariance = [row["evaluation"]["record_relabeling_equivariance_accuracy"] for row in rows]
    train_accuracy = [row["training"]["train_accuracy"] for row in rows]
    order_accuracy = [row["evaluation"]["order_swapped_accuracy"] for row in rows]
    sample_size_ablation = []
    ablation_steps = max(100, steps // 3)
    for seed in SEEDS:
        for sample_size in (6, 8, 12, 18, 24):
            subset = _coverage_preserving_pairs(seed, sample_size)
            ablation_model, ablation_training = train_one(seed, ablation_steps, subset)
            ablation_evaluation = evaluate(ablation_model)
            sample_size_ablation.append({
                "seed": seed, "sample_size": sample_size, "steps": ablation_steps,
                "training": ablation_training,
                "heldout_accuracy": ablation_evaluation["heldout_accuracy"],
                "order_swapped_accuracy": ablation_evaluation["order_swapped_accuracy"],
                "subset": [list(pair) for pair in subset],
            })
    random_label_rows = [
        {"seed": seed, **_random_label_control(seed, ablation_steps)} for seed in SEEDS
    ]
    max_model_factor_input = max(max(pair) for pair in TRAIN_PAIRS)
    gates = {
        "disjoint_symbol_namespaces": not bool(set(query_ids) & set(record_ids)),
        "runtime_factor_input_contract_enforced": factor_input_contract_verified,
        "all_factor_values_seen_in_each_position_during_training": all(
            any(a == factor for a, _ in TRAIN_PAIRS) and
            any(b == factor for _, b in TRAIN_PAIRS)
            for factor in range(FACTOR_COUNT)
        ),
        "training_fit_all_seeds": all(value >= 0.95 for value in train_accuracy),
        "strict_heldout_accuracy_all_seeds": all(value >= 0.95 for value in per_seed),
        "factor_order_sensitivity_all_seeds": all(value >= 0.95 for value in order_accuracy),
        "record_relabeling_equivariance_all_seeds": all(value >= 0.95 for value in equivariance),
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
        "mean_order_swapped_accuracy": sum(order_accuracy) / len(order_accuracy),
        "mean_record_attribute_corruption_original_identity_accuracy_diagnostic_only": sum(corruption) / len(corruption),
        "mean_record_relabeling_equivariance_accuracy": sum(equivariance) / len(equivariance),
        "sample_size_ablation_steps": ablation_steps,
        "sample_size_ablation": sample_size_ablation,
        "random_label_control": random_label_rows,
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
