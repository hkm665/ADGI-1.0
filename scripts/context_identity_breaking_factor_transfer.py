"""Controlled identity-breaking factor-address transfer experiment.

Query and record symbols use disjoint bookkeeping namespaces. The model accepts
only factor-index pairs and rejects namespace IDs at its actual encoder inputs.
A modular subset of pair compositions is held out. The additive factor model
is an explicit inductive bias: success means deterministic extrapolation for
this hypothesis class and split, not unconstrained compositional generalization
or natural-language understanding.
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
HELDOUT_PAIRS = tuple(pair for pair in ALL_PAIRS if sum(pair) % 3 == 0)
TRAIN_PAIRS = tuple(pair for pair in ALL_PAIRS if pair not in HELDOUT_PAIRS)
# Six observations cover every factor value once in each position, but provide
# very little information about cross-factor composition.
LOW_SAMPLE_PAIRS = ((0, 1), (1, 0), (2, 2), (3, 4), (4, 3), (5, 5))
SAMPLE_SIZES = (6, 8, 12, 16, 24)
SEEDS = (1729, 2718, 31415, 42424, 65537)
QUERY_NAMESPACE_BASE = 10_000
RECORD_NAMESPACE_BASE = 20_000


class FactorAddressModel(nn.Module):
    """Two independent additive encoders; no parameter is indexed by symbol ID."""

    def __init__(self, dimension: int = DIMENSION):
        super().__init__()
        self.query_factor_a = nn.Embedding(FACTOR_COUNT, dimension)
        self.query_factor_b = nn.Embedding(FACTOR_COUNT, dimension)
        self.record_factor_a = nn.Embedding(FACTOR_COUNT, dimension)
        self.record_factor_b = nn.Embedding(FACTOR_COUNT, dimension)
        self.query_projection = nn.Linear(dimension, dimension, bias=False)
        self.record_projection = nn.Linear(dimension, dimension, bias=False)

    @staticmethod
    def _validate_factor_pairs(pairs: torch.Tensor) -> None:
        if pairs.ndim != 2 or pairs.shape[1] != 2:
            raise ValueError("model inputs must be two-column factor pairs")
        if pairs.numel() and (int(pairs.min()) < 0 or int(pairs.max()) >= FACTOR_COUNT):
            raise ValueError("factor index outside the model input domain; symbol IDs are not accepted")

    def encode_query(self, pairs: torch.Tensor) -> torch.Tensor:
        self._validate_factor_pairs(pairs)
        value = self.query_factor_a(pairs[:, 0]) + self.query_factor_b(pairs[:, 1])
        return F.normalize(self.query_projection(value), dim=-1)

    def encode_records(self, pairs: torch.Tensor) -> torch.Tensor:
        self._validate_factor_pairs(pairs)
        value = self.record_factor_a(pairs[:, 0]) + self.record_factor_b(pairs[:, 1])
        return F.normalize(self.record_projection(value), dim=-1)

    def forward(self, query_pairs: torch.Tensor, record_pairs: torch.Tensor) -> torch.Tensor:
        return self.encode_query(query_pairs) @ self.encode_records(record_pairs).T


def _namespace_ids(pairs):
    """Return disjoint opaque bookkeeping IDs; encoder guards reject these IDs."""
    query_ids = [QUERY_NAMESPACE_BASE + a * FACTOR_COUNT + b for a, b in pairs]
    record_ids = [RECORD_NAMESPACE_BASE + a * FACTOR_COUNT + b for a, b in pairs]
    if set(query_ids) & set(record_ids):
        raise AssertionError("query and record namespaces must be disjoint")
    return query_ids, record_ids


def _sample_pairs(size: int):
    if size not in SAMPLE_SIZES:
        raise ValueError(f"unsupported sample size: {size}")
    if not set(LOW_SAMPLE_PAIRS).issubset(TRAIN_PAIRS):
        raise AssertionError("low-sample anchor must be a subset of training pairs")
    extras = [pair for pair in TRAIN_PAIRS if pair not in LOW_SAMPLE_PAIRS]
    pairs = tuple(LOW_SAMPLE_PAIRS) + tuple(extras[:size - len(LOW_SAMPLE_PAIRS)])
    if len(pairs) != size:
        raise AssertionError("sample-size construction produced the wrong count")
    return pairs


def train_one(seed: int, steps: int, train_pairs=TRAIN_PAIRS, shuffle_labels: bool = False):
    torch.manual_seed(seed)
    random.seed(seed)
    model = FactorAddressModel()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.025, weight_decay=0.0)
    train_tensor = torch.tensor(train_pairs, dtype=torch.long)
    labels_list = list(range(len(train_pairs)))
    if shuffle_labels:
        random.Random(seed + 900_001).shuffle(labels_list)
    labels = torch.tensor(labels_list, dtype=torch.long)
    losses = []
    for _ in range(steps):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        scores = model(train_tensor, train_tensor) * 12.0
        loss = F.cross_entropy(scores, labels)
        if not torch.isfinite(loss):
            raise RuntimeError("non-finite identity-breaking training loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        losses.append(float(loss.detach()))
    model.eval()
    with torch.no_grad():
        train_accuracy = float((model(train_tensor, train_tensor).argmax(dim=-1) == labels).float().mean())
    return model, {
        "seed": seed,
        "steps": steps,
        "train_pair_count": len(train_pairs),
        "train_accuracy": train_accuracy,
        "labels_shuffled": shuffle_labels,
        "label_permutation": labels_list,
        "loss_first_20": sum(losses[:20]) / min(20, len(losses)),
        "loss_last_20": sum(losses[-20:]) / min(20, len(losses)),
    }


@torch.no_grad()
def evaluate(model: FactorAddressModel):
    queries = torch.tensor(HELDOUT_PAIRS, dtype=torch.long)
    records = torch.tensor(ALL_PAIRS, dtype=torch.long)
    target_by_pair = {pair: index for index, pair in enumerate(ALL_PAIRS)}
    targets = torch.tensor([target_by_pair[pair] for pair in HELDOUT_PAIRS])
    predictions = (model(queries, records) * 12.0).argmax(dim=-1)
    accuracy = float((predictions == targets).float().mean())
    prediction_by_pair = dict(zip(HELDOUT_PAIRS, predictions.tolist()))
    ordered_pairs = [(a, b) for a, b in HELDOUT_PAIRS
                     if a < b and (b, a) in set(HELDOUT_PAIRS)]
    order_checks = [
        prediction_by_pair[(a, b)] == target_by_pair[(a, b)] and
        prediction_by_pair[(b, a)] == target_by_pair[(b, a)]
        for a, b in ordered_pairs
    ]
    order_distinguishability = sum(order_checks) / max(len(order_checks), 1)

    # Positive protocol check: permuting candidate rows' factor-B values and
    # remapping targets should preserve content-based retrieval under reindexing.
    permuted_pairs = [(a, (b + 1) % FACTOR_COUNT) for a, b in ALL_PAIRS]
    permuted_records = torch.tensor(permuted_pairs, dtype=torch.long)
    permuted_predictions = model(queries, permuted_records).argmax(dim=-1)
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


def _runtime_namespace_guard_passes(model, query_ids, record_ids):
    query_rejected = record_rejected = False
    try:
        model.encode_query(torch.tensor([[query_ids[0], 0]], dtype=torch.long))
    except ValueError:
        query_rejected = True
    try:
        model.encode_records(torch.tensor([[record_ids[0], 0]], dtype=torch.long))
    except ValueError:
        record_rejected = True
    return query_rejected and record_rejected


def run(steps: int = 600):
    if isinstance(steps, bool) or not isinstance(steps, int) or steps <= 0:
        raise ValueError("steps must be a positive integer")
    query_ids, record_ids = _namespace_ids(ALL_PAIRS)
    rows = []
    label_shuffle_rows = []
    sample_efficiency_rows = []
    for seed in SEEDS:
        model, training = train_one(seed, steps)
        rows.append({"training": training, "evaluation": evaluate(model)})

        shuffled_model, shuffled_training = train_one(seed, steps, shuffle_labels=True)
        label_shuffle_rows.append({
            "training": shuffled_training,
            "evaluation": evaluate(shuffled_model),
        })

        sample_rows = []
        for sample_size in SAMPLE_SIZES:
            sample_pairs = _sample_pairs(sample_size)
            sample_model, sample_training = train_one(seed, steps, train_pairs=sample_pairs)
            sample_rows.append({
                "sample_size": sample_size,
                "training": sample_training,
                "evaluation": evaluate(sample_model),
            })
        sample_efficiency_rows.append({"seed": seed, "sample_sizes": sample_rows})

    per_seed = [row["evaluation"]["heldout_accuracy"] for row in rows]
    invariance = [row["evaluation"]["record_relabeling_invariance_accuracy"] for row in rows]
    order_accuracy = [row["evaluation"]["ordered_pair_swap_distinguishability_accuracy"] for row in rows]
    train_accuracy = [row["training"]["train_accuracy"] for row in rows]
    shuffled_train = [row["training"]["train_accuracy"] for row in label_shuffle_rows]
    shuffled_heldout = [row["evaluation"]["heldout_accuracy"] for row in label_shuffle_rows]
    sample6 = [next(x for x in row["sample_sizes"] if x["sample_size"] == 6) for row in sample_efficiency_rows]
    sample12 = [next(x for x in row["sample_sizes"] if x["sample_size"] == 12) for row in sample_efficiency_rows]
    sample6_train = [x["training"]["train_accuracy"] for x in sample6]
    sample6_heldout = [x["evaluation"]["heldout_accuracy"] for x in sample6]
    sample12_train = [x["training"]["train_accuracy"] for x in sample12]
    sample12_heldout = [x["evaluation"]["heldout_accuracy"] for x in sample12]
    runtime_guard = _runtime_namespace_guard_passes(
        FactorAddressModel(), query_ids, record_ids)

    gates = {
        "disjoint_symbol_namespaces": not bool(set(query_ids) & set(record_ids)),
        "runtime_encoder_guards_reject_namespace_ids": runtime_guard,
        "all_factor_values_seen_in_each_position_during_training": all(
            any(a == factor for a, _ in TRAIN_PAIRS) and
            any(b == factor for _, b in TRAIN_PAIRS)
            for factor in range(FACTOR_COUNT)
        ),
        "training_fit_all_seeds": all(value >= 0.95 for value in train_accuracy),
        "strict_heldout_accuracy_all_seeds": all(value >= 0.95 for value in per_seed),
        "ordered_pair_swap_distinguishability_all_seeds": all(value == 1.0 for value in order_accuracy),
        "record_relabeling_invariance_all_seeds": all(value >= 0.95 for value in invariance),
        "label_shuffle_control_fits_training_all_seeds": all(value >= 0.95 for value in shuffled_train),
        "label_shuffle_control_breaks_heldout_identity_all_seeds": all(value <= 0.25 for value in shuffled_heldout),
        "six_example_control_fits_training_all_seeds": all(value >= 0.95 for value in sample6_train),
        "six_example_control_heldout_below_half_all_seeds": all(value <= 0.50 for value in sample6_heldout),
        "twelve_example_control_fits_training_all_seeds": all(value >= 0.95 for value in sample12_train),
        "twelve_example_control_recovers_heldout_all_seeds": all(value >= 0.95 for value in sample12_heldout),
    }
    sample_summary = {}
    for sample_size in SAMPLE_SIZES:
        values = [
            next(x for x in row["sample_sizes"] if x["sample_size"] == sample_size)
            ["evaluation"]["heldout_accuracy"]
            for row in sample_efficiency_rows
        ]
        sample_summary[str(sample_size)] = {
            "per_seed_heldout_accuracy": values,
            "mean_heldout_accuracy": sum(values) / len(values),
            "minimum_heldout_accuracy": min(values),
        }
    return {
        "experiment": "identity_breaking_factor_address_transfer_controls",
        "claim_scope": (
            "synthetic additive factor-address mechanism; demonstrates extrapolation "
            "under this explicit inductive bias and split only, not unconstrained "
            "compositional or natural-language generalization"
        ),
        "factor_count": FACTOR_COUNT,
        "heldout_rule": "(factor_a + factor_b) % 3 == 0",
        "train_pairs": [list(pair) for pair in TRAIN_PAIRS],
        "heldout_pairs": [list(pair) for pair in HELDOUT_PAIRS],
        "low_sample_anchor_pairs": [list(pair) for pair in LOW_SAMPLE_PAIRS],
        "sample_sizes": list(SAMPLE_SIZES),
        "query_namespace_range": [min(query_ids), max(query_ids)],
        "record_namespace_range": [min(record_ids), max(record_ids)],
        "steps": steps,
        "seeds": list(SEEDS),
        "per_seed": rows,
        "label_shuffle_control": label_shuffle_rows,
        "sample_efficiency_control": sample_efficiency_rows,
        "sample_efficiency_summary": sample_summary,
        "mean_heldout_accuracy": sum(per_seed) / len(per_seed),
        "minimum_heldout_accuracy": min(per_seed),
        "mean_record_relabeling_invariance_accuracy": sum(invariance) / len(invariance),
        "mean_label_shuffle_heldout_accuracy": sum(shuffled_heldout) / len(shuffled_heldout),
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
