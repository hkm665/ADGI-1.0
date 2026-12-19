"""Leakage-safe Native Transformer KV address-transfer v2.

Queries and records are encoded from factor tokens under distinct role prefixes.
Opaque key IDs and RHS target IDs are bookkeeping only: they never enter the
Transformer. Training sees only seen key/value records; held-out keys and their
randomly assigned RHS values are absent from every training schedule. At test
time the model must retrieve a record by its compositional key and copy that
record's RHS value. Synthetic mechanism evidence only, not natural-language
generalization.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import random
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from scripts.context_multihop_variable_binding_experiment import build_model_for_seed

FACTOR_COUNT = 6
ALL_PAIRS = tuple(itertools.product(range(FACTOR_COUNT), repeat=2))
HELDOUT_PAIRS = tuple(pair for pair in ALL_PAIRS if sum(pair) % 3 == 0)
TRAIN_PAIRS = tuple(pair for pair in ALL_PAIRS if pair not in HELDOUT_PAIRS)
SEEDS = (1729, 2718, 31415, 42424, 65537)
BOS_ID, QUERY_ROLE_ID, SEP_ID, RECORD_ROLE_ID = 1, 2, 3, 4
FACTOR_A_BASE, FACTOR_B_BASE = 10, 20
RHS_TOKENS = tuple(range(28, 64))
VOCAB_SIZE = 64
STEPS = 600
MIN_ACCURACY = 0.95


def _json_sha256(value) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _pair_payload(pairs):
    return [list(pair) for pair in pairs]


def _mapping_payload(mapping):
    return [[list(pair), int(mapping[pair])] for pair in sorted(mapping)]


def _build_value_mapping(seed: int):
    values = list(RHS_TOKENS)
    random.Random(seed + 700_001).shuffle(values)
    return dict(zip(ALL_PAIRS, values))


def _build_schedule(seed: int, steps: int):
    rng = random.Random(seed + 800_003)
    schedule = []
    for _ in range(steps):
        queries = list(TRAIN_PAIRS)
        records = list(TRAIN_PAIRS)
        rng.shuffle(queries)
        rng.shuffle(records)
        schedule.append({"queries": tuple(queries), "records": tuple(records)})
    return schedule, _json_sha256([
        {"queries": _pair_payload(row["queries"]),
         "records": _pair_payload(row["records"])}
        for row in schedule
    ])


def _assert_split_and_schedule(mapping, schedule):
    train_set, heldout_set = set(TRAIN_PAIRS), set(HELDOUT_PAIRS)
    assert train_set.isdisjoint(heldout_set)
    assert train_set | heldout_set == set(ALL_PAIRS)
    train_values = {mapping[pair] for pair in TRAIN_PAIRS}
    heldout_values = {mapping[pair] for pair in HELDOUT_PAIRS}
    assert train_values.isdisjoint(heldout_values)
    assert len(set(mapping.values())) == len(ALL_PAIRS)
    for row in schedule:
        query_set, record_set = set(row["queries"]), set(row["records"])
        assert query_set <= train_set
        assert record_set <= train_set
        assert heldout_set.isdisjoint(query_set | record_set)
        assert {mapping[pair] for pair in record_set} <= train_values
        assert not ({mapping[pair] for pair in record_set} & heldout_values)
    for factor in range(FACTOR_COUNT):
        assert any(a == factor for a, _ in TRAIN_PAIRS)
        assert any(b == factor for _, b in TRAIN_PAIRS)


def _prompt_ids(pairs, role_id: int):
    if role_id not in (QUERY_ROLE_ID, RECORD_ROLE_ID):
        raise ValueError("unknown role token")
    rows = []
    for pair in pairs:
        if len(pair) != 2 or any(isinstance(v, bool) or not isinstance(v, int)
                                 or v < 0 or v >= FACTOR_COUNT for v in pair):
            raise ValueError("prompt accepts only two factor indices; symbol IDs are forbidden")
        a, b = pair
        rows.append([BOS_ID, role_id, FACTOR_A_BASE + a,
                     FACTOR_B_BASE + b, SEP_ID])
    return torch.tensor(rows, dtype=torch.long)


def _encode(model, pairs, role_id: int):
    prompt = _prompt_ids(pairs, role_id)
    if int(prompt.max()) >= model.config.vocab_size:
        raise AssertionError("factor prompt token exceeds model vocabulary")
    output = model.forward_layer_range(
        model.token_embedding(prompt), layer_start=0, layer_end=1
    )
    return output["hidden_states"][:, -1]


class SharedAddressReader(nn.Module):
    """One shared projection maps both role-conditioned states into one space."""
    def __init__(self, d_model: int):
        super().__init__()
        self.projection = nn.Linear(d_model, d_model, bias=False)

    def score(self, query_states, record_states):
        query = F.normalize(self.projection(query_states), dim=-1)
        records = F.normalize(self.projection(record_states), dim=-1)
        return query @ records.T


def _copy_distribution(scores, rhs_ids, vocab_size: int = VOCAB_SIZE):
    weights = torch.softmax(scores * 20.0, dim=-1)
    ids = rhs_ids.reshape(1, -1).expand(weights.shape[0], -1)
    probabilities = torch.zeros(
        (weights.shape[0], vocab_size), dtype=weights.dtype, device=weights.device
    )
    probabilities.scatter_add_(1, ids, weights)
    return probabilities, weights


def _module_sha256(module):
    digest = hashlib.sha256()
    for name, value in sorted(module.state_dict().items()):
        digest.update(name.encode("utf-8"))
        digest.update(str(value.dtype).encode("ascii"))
        digest.update(str(tuple(value.shape)).encode("ascii"))
        raw = value.detach().to(device="cpu").contiguous().view(torch.uint8)
        digest.update(bytes(raw.tolist()))
    return digest.hexdigest()


def _training_target_map(mapping, seed: int, shuffle_labels: bool):
    pairs = list(TRAIN_PAIRS)
    values = [mapping[pair] for pair in pairs]
    if shuffle_labels:
        random.Random(seed + 900_007).shuffle(values)
        if values == [mapping[pair] for pair in pairs]:
            values = values[1:] + values[:1]
    return dict(zip(pairs, values))


def _train_one(seed: int, schedule, mapping, shuffle_labels: bool = False):
    torch.manual_seed(seed)
    model = build_model_for_seed(seed)
    if model.config.vocab_size != VOCAB_SIZE or model.config.d_model != 32:
        raise AssertionError("unexpected Native Transformer test profile")
    torch.manual_seed(seed + 500_009)
    reader = SharedAddressReader(model.config.d_model)
    initial_model = __import__("copy").deepcopy(model).eval()
    initial_reader = __import__("copy").deepcopy(reader).eval()
    optimizer = torch.optim.AdamW(
        list(model.parameters()) + list(reader.parameters()), lr=0.004,
        weight_decay=0.0,
    )
    target_map = _training_target_map(mapping, seed, shuffle_labels)
    losses = []
    for row in schedule:
        model.train()
        reader.train()
        optimizer.zero_grad(set_to_none=True)
        query_pairs = row["queries"]
        record_pairs = row["records"]
        query_states = _encode(model, query_pairs, QUERY_ROLE_ID)
        record_states = _encode(model, record_pairs, RECORD_ROLE_ID)
        scores = reader.score(query_states, record_states)
        rhs_ids = torch.tensor([mapping[pair] for pair in record_pairs], dtype=torch.long)
        probabilities, _ = _copy_distribution(scores, rhs_ids)
        targets = torch.tensor([target_map[pair] for pair in query_pairs], dtype=torch.long)
        loss = F.nll_loss(probabilities.clamp_min(1e-12).log(), targets)
        if not torch.isfinite(loss):
            raise RuntimeError("non-finite Native Transformer KV v2 loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            list(model.parameters()) + list(reader.parameters()), 1.0
        )
        optimizer.step()
        losses.append(float(loss.detach()))
    model.eval()
    reader.eval()
    training = {
        "seed": seed,
        "steps": len(schedule),
        "labels_shuffled": shuffle_labels,
        "train_target_map_sha256": _json_sha256(
            [[list(pair), target_map[pair]] for pair in sorted(target_map)]
        ),
        "loss_first_20": sum(losses[:20]) / min(20, len(losses)),
        "loss_last_20": sum(losses[-20:]) / min(20, len(losses)),
        "initial_model_sha256": _module_sha256(initial_model),
        "trained_model_sha256": _module_sha256(model),
        "initial_reader_sha256": _module_sha256(initial_reader),
        "trained_reader_sha256": _module_sha256(reader),
    }
    return (model, reader), (initial_model, initial_reader), training


@torch.no_grad()
def _evaluate(model, reader, query_pairs, candidate_pairs, candidate_values,
              expected_values):
    query_states = _encode(model, query_pairs, QUERY_ROLE_ID)
    record_states = _encode(model, candidate_pairs, RECORD_ROLE_ID)
    scores = reader.score(query_states, record_states)
    candidate_rhs = torch.tensor(
        [candidate_values[pair] for pair in candidate_pairs], dtype=torch.long
    )
    probabilities, weights = _copy_distribution(scores, candidate_rhs)
    predicted_values = probabilities.argmax(dim=-1).tolist()
    top_indices = weights.argmax(dim=-1).tolist()
    candidate_index = {pair: index for index, pair in enumerate(candidate_pairs)}
    margins = []
    rows = []
    for index, query_pair in enumerate(query_pairs):
        positive_index = candidate_index[query_pair]
        positive = float(scores[index, positive_index])
        negatives = torch.cat((scores[index, :positive_index],
                               scores[index, positive_index + 1:]))
        max_negative = float(negatives.max()) if negatives.numel() else float("-inf")
        margin = positive - max_negative
        margins.append(margin)
        predicted_pair = candidate_pairs[top_indices[index]]
        target_value = int(expected_values[query_pair])
        predicted_value = int(predicted_values[index])
        rows.append({
            "query_factor_pair": list(query_pair),
            "top1_record_factor_pair": list(predicted_pair),
            "top1_record_matches_query": predicted_pair == query_pair,
            "target_rhs_token": target_value,
            "predicted_rhs_token": predicted_value,
            "copied_value_correct": predicted_value == target_value,
            "positive_cosine": positive,
            "max_off_diagonal_cosine": max_negative,
            "margin": margin,
        })
    retrieval_accuracy = sum(row["top1_record_matches_query"] for row in rows) / max(len(rows), 1)
    copy_accuracy = sum(row["copied_value_correct"] for row in rows) / max(len(rows), 1)
    return {
        "query_count": len(rows),
        "record_count": len(candidate_pairs),
        "record_retrieval_accuracy": retrieval_accuracy,
        "copied_value_accuracy": copy_accuracy,
        "mean_positive_cosine": sum(row["positive_cosine"] for row in rows) / max(len(rows), 1),
        "mean_max_off_diagonal_cosine": sum(row["max_off_diagonal_cosine"] for row in rows) / max(len(rows), 1),
        "mean_margin": sum(margins) / max(len(margins), 1),
        "minimum_margin": min(margins) if margins else None,
        "positive_margin_ratio": sum(value > 0 for value in margins) / max(len(margins), 1),
        "per_query": rows,
    }


def _permuted_value_mapping(mapping, seed: int):
    values = [mapping[pair] for pair in ALL_PAIRS]
    rng = random.Random(seed + 1_100_009)
    # A random derangement prevents a fixed or lexicographic shift from
    # accidentally matching a systematic retrieval error.
    while True:
        rng.shuffle(values)
        if all(values[index] != mapping[pair]
               for index, pair in enumerate(ALL_PAIRS)):
            break
    return dict(zip(ALL_PAIRS, values))


def run(steps: int = STEPS):
    if isinstance(steps, bool) or not isinstance(steps, int) or steps <= 0:
        raise ValueError("steps must be a positive integer")
    torch.set_num_threads(1)
    per_seed = []
    for seed in SEEDS:
        mapping = _build_value_mapping(seed)
        schedule, schedule_sha = _build_schedule(seed, steps)
        _assert_split_and_schedule(mapping, schedule)
        (model, reader), (initial_model, initial_reader), training = _train_one(
            seed, schedule, mapping, shuffle_labels=False
        )
        shuffled_result = _train_one(seed, schedule, mapping, shuffle_labels=True)
        (shuffled_model, shuffled_reader), _, shuffled_training = shuffled_result

        initial_heldout = _evaluate(
            initial_model, initial_reader, HELDOUT_PAIRS, ALL_PAIRS, mapping, mapping
        )
        seen = _evaluate(model, reader, TRAIN_PAIRS, TRAIN_PAIRS, mapping, mapping)
        heldout = _evaluate(model, reader, HELDOUT_PAIRS, ALL_PAIRS, mapping, mapping)
        shuffled_label_control = _evaluate(
            shuffled_model, shuffled_reader, HELDOUT_PAIRS, ALL_PAIRS, mapping, mapping
        )
        permuted_values = _permuted_value_mapping(mapping, seed)
        record_value_permutation_control = _evaluate(
            model, reader, HELDOUT_PAIRS, ALL_PAIRS, permuted_values, mapping
        )
        candidate_order = list(ALL_PAIRS)
        random.Random(seed + 1_000_003).shuffle(candidate_order)
        candidate_order_control = _evaluate(
            model, reader, HELDOUT_PAIRS, candidate_order, mapping, mapping
        )
        candidate_order_predictions = {
            tuple(row["query_factor_pair"]): row["predicted_rhs_token"]
            for row in heldout["per_query"]
        }
        reordered_predictions = {
            tuple(row["query_factor_pair"]): row["predicted_rhs_token"]
            for row in candidate_order_control["per_query"]
        }
        candidate_order_invariance = candidate_order_predictions == reordered_predictions

        train_rhs = {mapping[pair] for pair in TRAIN_PAIRS}
        heldout_rhs = {mapping[pair] for pair in HELDOUT_PAIRS}
        per_seed.append({
            "seed": seed,
            "training": training,
            "shuffled_label_training": shuffled_training,
            "schedule_sha256": schedule_sha,
            "key_to_rhs_mapping_sha256": _json_sha256(_mapping_payload(mapping)),
            "train_key_ids_sha256": _json_sha256(_pair_payload(TRAIN_PAIRS)),
            "heldout_key_ids_sha256": _json_sha256(_pair_payload(HELDOUT_PAIRS)),
            "train_rhs_ids_sha256": _json_sha256(sorted(train_rhs)),
            "heldout_rhs_ids_sha256": _json_sha256(sorted(heldout_rhs)),
            "initial_heldout": initial_heldout,
            "seen_learnable_control": seen,
            "heldout": heldout,
            "shuffled_label_negative_control": shuffled_label_control,
            "record_value_permutation_sha256": _json_sha256(_mapping_payload(permuted_values)),
            "record_value_permutation_negative_control": record_value_permutation_control,
            "candidate_order_positive_control": candidate_order_control,
            "candidate_order_invariance": candidate_order_invariance,
            "same_factor_distractor_counts_per_query": {
                "same_a_different_b": FACTOR_COUNT - 1,
                "same_b_different_a": FACTOR_COUNT - 1,
            },
            "train_rhs_disjoint_from_heldout_rhs": train_rhs.isdisjoint(heldout_rhs),
        })

    gates = {
        "all_factor_values_seen_in_each_position": all(
            any(a == factor for a, _ in TRAIN_PAIRS) and
            any(b == factor for _, b in TRAIN_PAIRS)
            for factor in range(FACTOR_COUNT)
        ),
        "heldout_keys_and_values_absent_from_training_schedule": all(
            row["train_rhs_disjoint_from_heldout_rhs"] for row in per_seed
        ),
        "seen_learnable_control_all_seeds": all(
            row["seen_learnable_control"]["record_retrieval_accuracy"] >= MIN_ACCURACY and
            row["seen_learnable_control"]["copied_value_accuracy"] >= MIN_ACCURACY
            for row in per_seed
        ),
        "heldout_record_retrieval_all_seeds": all(
            row["heldout"]["record_retrieval_accuracy"] >= MIN_ACCURACY for row in per_seed
        ),
        "heldout_copied_value_all_seeds": all(
            row["heldout"]["copied_value_accuracy"] >= MIN_ACCURACY for row in per_seed
        ),
        "heldout_positive_margin_all_seeds": all(
            row["heldout"]["positive_margin_ratio"] >= MIN_ACCURACY and
            row["heldout"]["minimum_margin"] > 0 for row in per_seed
        ),
        "candidate_order_positive_control_all_seeds": all(
            row["candidate_order_invariance"] and
            row["candidate_order_positive_control"]["copied_value_accuracy"] >= MIN_ACCURACY
            for row in per_seed
        ),
        "shuffled_label_negative_control_all_seeds": all(
            row["shuffled_label_negative_control"]["copied_value_accuracy"] <= 0.20
            for row in per_seed
        ),
        "record_value_permutation_negative_control_all_seeds": all(
            row["record_value_permutation_negative_control"]["copied_value_accuracy"] <= 0.05
            for row in per_seed
        ),
    }
    result = {
        "schema_version": 2,
        "experiment": "native_transformer_leakage_safe_kv_address_transfer_v2",
        "claim_scope": (
            "Synthetic one-layer Native Transformer address-and-copy mechanism. "
            "Success is limited to this factorized split and does not establish "
            "unconstrained compositional generalization or natural-language understanding."
        ),
        "factor_count": FACTOR_COUNT,
        "all_pairs": _pair_payload(ALL_PAIRS),
        "train_pairs": _pair_payload(TRAIN_PAIRS),
        "heldout_pairs": _pair_payload(HELDOUT_PAIRS),
        "rhs_token_range": [min(RHS_TOKENS), max(RHS_TOKENS)],
        "steps_per_seed": steps,
        "seeds": list(SEEDS),
        "candidate_protocol": (
            "Training queries and candidate records are restricted to TRAIN_PAIRS. "
            "Evaluation queries are HELDOUT_PAIRS and the candidate set is ALL_PAIRS. "
            "Each key has a seed-specific random one-to-one RHS token mapping; held-out "
            "RHS tokens are not present in any training record or target."
        ),
        "model_input_protocol": (
            "Only BOS, role token, factor-A token, factor-B token, SEP enter the Transformer. "
            "Opaque key IDs, pair indices, target indices, and split IDs are metadata only."
        ),
        "metric_definitions": {
            "record_retrieval_accuracy": "top-scoring record key equals the query factor pair",
            "copied_value_accuracy": "argmax of attention mass copied from candidate RHS tokens equals the expected RHS token",
            "margin": "cosine(query, correct record) minus maximum cosine(query, any incorrect record)",
            "positive_margin_ratio": "fraction of queries whose global candidate-set margin is strictly positive",
            "lhs_hit": "top1 record key equals the actual query key; no separate query-identity accuracy is counted",
        },
        "per_seed": per_seed,
        "acceptance_gates": gates,
        "failed_acceptance_gates": [name for name, passed in gates.items() if not passed],
        "provenance": {
            "python": __import__("platform").python_version(),
            "torch": str(torch.__version__),
            "github_run_id": __import__("os").getenv("GITHUB_RUN_ID"),
            "github_sha": __import__("os").getenv("GITHUB_SHA"),
            "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        },
    }
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=STEPS)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.steps)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"failed_acceptance_gates": result["failed_acceptance_gates"],
                      "output": str(args.output)}, sort_keys=True))
    raise SystemExit(1 if result["failed_acceptance_gates"] else 0)


if __name__ == "__main__":
    main()
