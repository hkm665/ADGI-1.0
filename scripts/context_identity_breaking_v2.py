"""Identity-breaking v2: factorized address retrieval with global margins.

The model never receives semantic entity IDs. Query and record factors use
independent per-seed token permutations and disjoint token namespaces. Each
entity has multiple relation rows with distinct RHS values, creating same-LHS
distractors. Candidate rows are shuffled during every training step; RHS values
are independently randomized per seed. Held-out factor pairs are absent from
the complete training schedule and appear only in evaluation candidates.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import statistics
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from adgi.native_transformer import NativeTransformerConfig, build_model

FACTOR_A_COUNT = 6
FACTOR_B_COUNT = 6
RELATION_COUNT = 3
ALL_PAIRS = tuple((a, b) for a in range(FACTOR_A_COUNT) for b in range(FACTOR_B_COUNT))
HELDOUT_PAIRS = tuple(pair for pair in ALL_PAIRS if (pair[0] + pair[1]) % 3 == 0)
TRAIN_PAIRS = tuple(pair for pair in ALL_PAIRS if pair not in set(HELDOUT_PAIRS))
ALL_KEYS = tuple((a, b, relation) for a, b in ALL_PAIRS for relation in range(RELATION_COUNT))
TRAIN_KEYS = tuple((a, b, relation) for a, b in TRAIN_PAIRS for relation in range(RELATION_COUNT))
HELDOUT_KEYS = tuple((a, b, relation) for a, b in HELDOUT_PAIRS for relation in range(RELATION_COUNT))
SEEDS = (1729, 2718, 3141, 5772, 8191)
MODES = ("fixed_identity", "shared_learnable", "independent_learnable")
PRIMARY_MODE = "shared_learnable"
MIN_ACCURACY = 0.95

BOS_ID, QUERY_ROLE_ID, SEP_ID, RECORD_ROLE_ID = 1, 2, 3, 4
QUERY_A_BASE, QUERY_B_BASE, QUERY_REL_BASE = 16, 22, 28
RECORD_A_BASE, RECORD_B_BASE, RECORD_REL_BASE = 40, 46, 52
VOCAB_SIZE = 256
DIMENSION = 32
RHS_VALUE_IDS = tuple(range(128, 128 + len(ALL_KEYS)))
SEMANTIC_ENTITY_IDS = tuple(10_000 + i for i in range(len(ALL_PAIRS)))


def _sha256(value) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _permutation(rng: random.Random, count: int) -> dict[int, int]:
    values = list(range(count))
    rng.shuffle(values)
    return {semantic: encoded for semantic, encoded in enumerate(values)}


def build_seed_data(seed: int) -> dict:
    rng = random.Random(seed + 810_701)
    query_maps = {
        "a": _permutation(rng, FACTOR_A_COUNT),
        "b": _permutation(rng, FACTOR_B_COUNT),
        "relation": _permutation(rng, RELATION_COUNT),
    }
    record_maps = {
        "a": _permutation(rng, FACTOR_A_COUNT),
        "b": _permutation(rng, FACTOR_B_COUNT),
        "relation": _permutation(rng, RELATION_COUNT),
    }
    rhs_values = list(RHS_VALUE_IDS)
    rng.shuffle(rhs_values)
    rhs_map = dict(zip(ALL_KEYS, rhs_values))
    return {
        "seed": seed,
        "query_maps": query_maps,
        "record_maps": record_maps,
        "rhs_map": rhs_map,
        "train_keys": TRAIN_KEYS,
        "heldout_keys": HELDOUT_KEYS,
        "all_keys": ALL_KEYS,
        "rhs_mapping_sha256": _sha256([[list(key), rhs_map[key]] for key in ALL_KEYS]),
        "query_factor_mapping_sha256": _sha256(query_maps),
        "record_factor_mapping_sha256": _sha256(record_maps),
        "train_keys_sha256": _sha256([list(x) for x in TRAIN_KEYS]),
        "heldout_keys_sha256": _sha256([list(x) for x in HELDOUT_KEYS]),
    }


def _prompt_ids(keys, side: str, maps: dict, *, shift_record_b: int = 0) -> torch.Tensor:
    if side not in ("query", "record"):
        raise ValueError("side must be query or record")
    if side == "query":
        a_base, b_base, relation_base = QUERY_A_BASE, QUERY_B_BASE, QUERY_REL_BASE
        role = QUERY_ROLE_ID
    else:
        a_base, b_base, relation_base = RECORD_A_BASE, RECORD_B_BASE, RECORD_REL_BASE
        role = RECORD_ROLE_ID
    rows = []
    for a, b, relation in keys:
        encoded_a = maps["a"][a]
        encoded_b = maps["b"][(b + shift_record_b) % FACTOR_B_COUNT]
        encoded_relation = maps["relation"][relation]
        rows.append([
            BOS_ID, role, a_base + encoded_a, b_base + encoded_b,
            relation_base + encoded_relation, SEP_ID,
        ])
    return torch.tensor(rows, dtype=torch.long)


def _encode(model, keys, side: str, data: dict, *, shift_record_b: int = 0):
    maps = data["query_maps"] if side == "query" else data["record_maps"]
    prompts = _prompt_ids(keys, side, maps, shift_record_b=shift_record_b)
    return model.forward_layer_range(
        model.token_embedding(prompts), layer_start=0, layer_end=1
    )["hidden_states"][:, 5]


class FactorAddressReader(nn.Module):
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
            self.query_projection.weight.data.copy_(torch.linalg.qr(q).Q)
            self.record_projection.weight.data.copy_(torch.linalg.qr(k).Q)
        else:
            raise ValueError(f"unknown reader mode: {mode}")
        self.log_temperature = nn.Parameter(torch.tensor(2.0))

    def cosine_scores(self, query: torch.Tensor, records: torch.Tensor) -> torch.Tensor:
        if self.mode == "fixed_identity":
            q, k = query, records
        elif self.mode == "shared_learnable":
            q, k = self.shared(query), self.shared(records)
        else:
            q, k = self.query_projection(query), self.record_projection(records)
        return F.normalize(q, dim=-1) @ F.normalize(k, dim=-1).T

    def forward(self, query: torch.Tensor, records: torch.Tensor) -> torch.Tensor:
        return self.cosine_scores(query, records) * self.log_temperature.exp().clamp(max=40.0)


def build_model_for_seed(seed: int):
    torch.manual_seed(seed)
    config = NativeTransformerConfig(
        vocab_size=VOCAB_SIZE, d_model=DIMENSION, n_layers=1,
        n_heads=4, n_kv_heads=2, d_ff=64, max_seq_len=8,
        dropout=0.0, context_types=6, tie_embeddings=False,
        enable_lcsi=True, enable_lcsi_role_conditioning=False,
        enable_lcsi_role_output_readout=False,
    )
    return build_model(config)


def _record_order(rng: random.Random, count: int) -> list[int]:
    order = list(range(count))
    rng.shuffle(order)
    return order


def _train_one(seed: int, mode: str, steps: int, *, shuffle_labels: bool = False):
    data = build_seed_data(seed)
    torch.manual_seed(seed)
    model = build_model_for_seed(seed)
    reader = FactorAddressReader(model.config.d_model, mode, seed)
    train_keys = list(data["train_keys"])
    train_rhs = [data["rhs_map"][key] for key in train_keys]
    n = len(train_keys)
    label_map = list(range(n))
    if shuffle_labels:
        random.Random(seed + 991_003).shuffle(label_map)
        if label_map == list(range(n)):
            label_map[0], label_map[1] = label_map[1], label_map[0]
    trainable = [p for p in list(model.parameters()) + list(reader.parameters()) if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=0.004, weight_decay=0.0)
    rng = random.Random(seed + 701_009)
    initial = _evaluate(model, reader, data, data["heldout_keys"], data["all_keys"])
    losses = []
    schedule_digest = hashlib.sha256()
    for _ in range(steps):
        model.train()
        reader.train()
        optimizer.zero_grad(set_to_none=True)
        query_states = _encode(model, train_keys, "query", data)
        record_states = _encode(model, train_keys, "record", data)
        query_order = _record_order(rng, n)
        candidate_order = _record_order(rng, n)
        schedule_digest.update(json.dumps({
            "query_order": query_order,
            "candidate_order": candidate_order,
            "label_map": label_map,
        }, sort_keys=True, separators=(",", ":")).encode("utf-8") + b"\n")
        inverse_candidate = {original: position for position, original in enumerate(candidate_order)}
        scores = reader(
            query_states[query_order],
            record_states[candidate_order],
        )
        targets = torch.tensor(
            [inverse_candidate[label_map[query_index]] for query_index in query_order],
            dtype=torch.long,
        )
        loss = F.cross_entropy(scores, targets)
        if not torch.isfinite(loss):
            raise RuntimeError("non-finite identity-breaking v2 loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        optimizer.step()
        losses.append(float(loss.detach()))
    model.eval()
    reader.eval()
    train_scores = reader(
        _encode(model, train_keys, "query", data),
        _encode(model, train_keys, "record", data),
    )
    train_accuracy = float((train_scores.argmax(dim=-1) == torch.arange(n)).float().mean())
    return (model, reader, data), {
        "seed": seed,
        "mode": mode,
        "steps": steps,
        "shuffle_labels": shuffle_labels,
        "label_map_is_identity": label_map == list(range(n)),
        "label_map_sha256": _sha256(label_map),
        "train_key_count": n,
        "train_accuracy": train_accuracy,
        "schedule_sha256": schedule_digest.hexdigest(),
        "loss_first_20": statistics.mean(losses[:min(20, len(losses))]),
        "loss_last_20": statistics.mean(losses[-min(20, len(losses)):]),
        "initial_unseen": initial,
    }


@torch.no_grad()
def _evaluate(model, reader, data, query_keys, candidate_keys, *, shift_record_b: int = 0,
              candidate_order: list[int] | None = None) -> dict:
    if candidate_order is None:
        candidate_order = list(range(len(candidate_keys)))
    if sorted(candidate_order) != list(range(len(candidate_keys))):
        raise ValueError("candidate_order must be a permutation of the candidate inventory")
    ordered_candidates = [candidate_keys[i] for i in candidate_order]
    query_states = _encode(model, query_keys, "query", data)
    record_states = _encode(
        model, ordered_candidates, "record", data, shift_record_b=shift_record_b
    )
    cosine = reader.cosine_scores(query_states, record_states)
    candidate_index = {key: i for i, key in enumerate(ordered_candidates)}
    rhs_ids = [data["rhs_map"][key] for key in ordered_candidates]
    rows = []
    for row_index, query_key in enumerate(query_keys):
        target_index = candidate_index[query_key]
        target_score = float(cosine[row_index, target_index].item())
        off_diagonal = cosine[row_index].clone()
        off_diagonal[target_index] = float("-inf")
        max_off_diagonal = float(off_diagonal.max().item())
        prediction_index = int(cosine[row_index].argmax().item())
        predicted_key = ordered_candidates[prediction_index]
        target_value = data["rhs_map"][query_key]
        predicted_value = rhs_ids[prediction_index]
        rows.append({
            "query_key": list(query_key),
            "predicted_key": list(predicted_key),
            "target_value_id": target_value,
            "predicted_value_id": predicted_value,
            "record_key_correct": predicted_key == query_key,
            "correct": predicted_value == target_value,
            "diagonal_cosine": target_score,
            "max_off_diagonal_cosine": max_off_diagonal,
            "margin": target_score - max_off_diagonal,
        })
    margins = [row["margin"] for row in rows]
    return {
        "accuracy": statistics.mean(row["correct"] for row in rows),
        "record_key_accuracy": statistics.mean(row["record_key_correct"] for row in rows),
        "positive_margin_rate": statistics.mean(value > 0.0 for value in margins),
        "mean_margin": statistics.mean(margins),
        "minimum_margin": min(margins),
        "mean_diagonal_cosine": statistics.mean(row["diagonal_cosine"] for row in rows),
        "mean_max_off_diagonal_cosine": statistics.mean(row["max_off_diagonal_cosine"] for row in rows),
        "rows": rows,
    }


def _evaluate_seed(model, reader, data) -> dict:
    seen = _evaluate(model, reader, data, data["train_keys"], data["all_keys"])
    unseen = _evaluate(model, reader, data, data["heldout_keys"], data["all_keys"])
    rng = random.Random(data["seed"] + 440_017)
    order = _record_order(rng, len(data["all_keys"]))
    reordered = _evaluate(
        model, reader, data, data["heldout_keys"], data["all_keys"],
        candidate_order=order,
    )
    base_by_query = {tuple(row["query_key"]): row["predicted_value_id"] for row in unseen["rows"]}
    reordered_by_query = {
        tuple(row["query_key"]): row["predicted_value_id"] for row in reordered["rows"]
    }
    order_invariance = float(base_by_query == reordered_by_query)
    factor_shift = _evaluate(
        model, reader, data, data["heldout_keys"], data["all_keys"], shift_record_b=1
    )
    return {
        "seen": seen,
        "unseen": unseen,
        "candidate_order_invariance": order_invariance,
        "record_factor_shift_negative_control": factor_shift,
    }


def _schedule_audit(data: dict) -> dict:
    train_set = set(data["train_keys"])
    heldout_set = set(data["heldout_keys"])
    prompt_query = _prompt_ids(data["train_keys"], "query", data["query_maps"])
    prompt_record = _prompt_ids(data["train_keys"], "record", data["record_maps"])
    query_tokens = set(prompt_query.reshape(-1).tolist())
    record_tokens = set(prompt_record.reshape(-1).tolist())
    # BOS and SEP are intentionally shared control tokens; namespace
    # separation applies to role and factor tokens, not these delimiters.
    query_factor_tokens = query_tokens - {BOS_ID, QUERY_ROLE_ID, SEP_ID}
    record_factor_tokens = record_tokens - {BOS_ID, RECORD_ROLE_ID, SEP_ID}
    semantic_ids = set(SEMANTIC_ENTITY_IDS)
    pair_values_seen = (
        all(any(a == value for a, _ in TRAIN_PAIRS) for value in range(FACTOR_A_COUNT))
        and all(any(b == value for _, b in TRAIN_PAIRS) for value in range(FACTOR_B_COUNT))
    )
    same_lhs_distractors = all(
        len({data["rhs_map"][(a, b, relation)] for relation in range(RELATION_COUNT)}) == RELATION_COUNT
        for a, b in ALL_PAIRS
    )
    return {
        "training_keys_disjoint_from_heldout": train_set.isdisjoint(heldout_set),
        "training_keys_exactly_match_declared_train_split": train_set == set(TRAIN_KEYS),
        "heldout_keys_exactly_match_declared_holdout_split": heldout_set == set(HELDOUT_KEYS),
        "all_factor_values_seen_in_training": pair_values_seen,
        "query_record_token_namespaces_disjoint": query_factor_tokens.isdisjoint(record_factor_tokens),
        "semantic_entity_ids_absent_from_actual_prompts": semantic_ids.isdisjoint(query_tokens | record_tokens),
        "rhs_value_ids_absent_from_address_prompts": set(RHS_VALUE_IDS).isdisjoint(query_tokens | record_tokens),
        "same_lhs_different_rhs_distractors_present": same_lhs_distractors,
        "record_to_value_mapping_is_bijective": len(set(data["rhs_map"].values())) == len(ALL_KEYS),
        "candidate_inventory_covers_seen_and_heldout": set(data["all_keys"]) == set(TRAIN_KEYS) | set(HELDOUT_KEYS),
    }


def run(steps: int = 600) -> dict:
    if isinstance(steps, bool) or not isinstance(steps, int) or steps <= 0:
        raise ValueError("steps must be a positive integer")
    torch.set_num_threads(1)
    per_seed = []
    label_shuffle_rows = []
    schedule_gates = []
    for seed in SEEDS:
        seed_modes = []
        data = build_seed_data(seed)
        schedule_gates.append(_schedule_audit(data))
        for mode in MODES:
            (model, reader, _), training = _train_one(seed, mode, steps)
            evaluation = _evaluate_seed(model, reader, data)
            seed_modes.append({"training": training, "evaluation": evaluation})
        (shuffle_model, shuffle_reader, shuffle_data), shuffle_training = _train_one(
            seed, PRIMARY_MODE, steps, shuffle_labels=True
        )
        label_shuffle_rows.append({
            "training": shuffle_training,
            "unseen": _evaluate(
                shuffle_model, shuffle_reader, shuffle_data,
                shuffle_data["heldout_keys"], shuffle_data["all_keys"],
            ),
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
            "modes": seed_modes,
        })
    primary_index = MODES.index(PRIMARY_MODE)
    primary_rows = [row["modes"][primary_index] for row in per_seed]
    primary_train = [row["training"]["train_accuracy"] for row in primary_rows]
    primary_seen = [row["evaluation"]["seen"]["accuracy"] for row in primary_rows]
    primary_unseen = [row["evaluation"]["unseen"] for row in primary_rows]
    shifted = [row["evaluation"]["record_factor_shift_negative_control"]["accuracy"] for row in primary_rows]
    order_invariance = [row["evaluation"]["candidate_order_invariance"] for row in primary_rows]
    shuffled_unseen = [row["unseen"]["accuracy"] for row in label_shuffle_rows]
    gates = {
        "schedule_audit_all_seeds": all(all(item.values()) for item in schedule_gates),
        "primary_training_fit_all_seeds": all(value >= MIN_ACCURACY for value in primary_train),
        "primary_seen_accuracy_all_seeds": all(value >= MIN_ACCURACY for value in primary_seen),
        "primary_unseen_accuracy_all_seeds": all(row["accuracy"] >= MIN_ACCURACY for row in primary_unseen),
        "primary_unseen_positive_global_margin_all_seeds": all(
            row["positive_margin_rate"] >= MIN_ACCURACY and row["minimum_margin"] > 0.0
            for row in primary_unseen
        ),
        "primary_candidate_order_invariance_all_seeds": all(value == 1.0 for value in order_invariance),
        "record_factor_shift_negative_control_all_seeds": all(value <= 0.50 for value in shifted),
        "record_factor_shift_no_positive_margin_all_seeds": all(
            row["positive_margin_rate"] <= 0.50
            for row in [item["evaluation"]["record_factor_shift_negative_control"] for item in primary_rows]
        ),
        "label_shuffle_negative_control_all_seeds": all(value <= 0.50 for value in shuffled_unseen),
        "label_shuffle_no_positive_margin_all_seeds": all(
            row["positive_margin_rate"] <= 0.50
            for row in [item["unseen"] for item in label_shuffle_rows]
        ),
    }
    result = {
        "experiment": "identity_breaking_factorized_address_retrieval_v2",
        "claim_scope": (
            "synthetic native-Transformer factorized address retrieval with independent "
            "token namespaces, randomized per-seed factor/value mappings and global candidate margins; "
            "not natural-language generalization"
        ),
        "primary_mode": PRIMARY_MODE,
        "steps": steps,
        "seeds": list(SEEDS),
        "factor_split": {
            "factor_a_values": FACTOR_A_COUNT,
            "factor_b_values": FACTOR_B_COUNT,
            "relation_values": RELATION_COUNT,
            "train_pair_count": len(TRAIN_PAIRS),
            "heldout_pair_count": len(HELDOUT_PAIRS),
            "train_key_count": len(TRAIN_KEYS),
            "heldout_key_count": len(HELDOUT_KEYS),
            "candidate_key_count": len(ALL_KEYS),
            "train_pairs": [list(x) for x in TRAIN_PAIRS],
            "heldout_pairs": [list(x) for x in HELDOUT_PAIRS],
        },
        "schedule_audit_per_seed": schedule_gates,
        "per_seed": per_seed,
        "label_shuffle_negative_control": label_shuffle_rows,
        "summary": {
            "primary_train_accuracy_mean": statistics.mean(primary_train),
            "primary_seen_accuracy_mean": statistics.mean(primary_seen),
            "primary_unseen_accuracy_mean": statistics.mean(row["accuracy"] for row in primary_unseen),
            "primary_unseen_minimum_margin_min": min(row["minimum_margin"] for row in primary_unseen),
            "primary_unseen_positive_margin_rate_mean": statistics.mean(
                row["positive_margin_rate"] for row in primary_unseen
            ),
            "record_factor_shift_accuracy_mean": statistics.mean(shifted),
            "label_shuffle_unseen_accuracy_mean": statistics.mean(shuffled_unseen),
        },
        "acceptance_gates": gates,
        "failed_acceptance_gates": [name for name, passed in gates.items() if not passed],
    }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.steps)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({
        "failed_acceptance_gates": result["failed_acceptance_gates"],
        "summary": result["summary"],
    }, sort_keys=True))
    raise SystemExit(1 if result["failed_acceptance_gates"] else 0)


if __name__ == "__main__":
    main()
