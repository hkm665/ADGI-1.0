"""Factorized, disjoint-namespace KV address transfer in the native Transformer.

Semantic variable IDs are bookkeeping labels only. Query and record prompts use
separate factor-token namespaces; no raw variable ID enters either prompt.
Held-out variables use unseen factor combinations, while every individual
factor value is represented in training. This tests whether the native model
can align independently coded factor addresses rather than match identical
symbol-token embeddings.
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
from pathlib import Path

import torch
from torch.nn import functional as F
from adgi.native_transformer import NativeTransformerConfig, build_model

from scripts.context_shared_metric_unseen_symbol import (
    AddressReader,
    MODES,
    SEEDS,
    TRAIN_DEPTHS,
    EVAL_DEPTHS,
    EVAL_SEEN_IDS,
    HELDOUT_IDS,
    CONSTANT_IDS,
    BATCH_SIZE,
    EVAL_PROGRAMS_PER_DEPTH,
    MIN_ACCURACY,
    make_program,
    resolve,
    build_schedule,
    _record_batch,
    paired_order_programs,
)

TRAIN_IDS = tuple(range(10, 42))
FACTOR_A_VALUES = 6
FACTOR_B_VALUES = 8
HELDOUT_PAIRS = tuple(
    (a, b) for a in range(FACTOR_A_VALUES)
    for b in range(FACTOR_B_VALUES) if (a + b) % 4 == 0
)
_EXCLUDED_TRAIN_PAIRS = {(0, 1), (1, 2), (2, 3), (3, 4)}
_TRAIN_CANDIDATES = tuple(
    (a, b) for a in range(FACTOR_A_VALUES)
    for b in range(FACTOR_B_VALUES)
    if (a + b) % 4 != 0 and (a, b) not in _EXCLUDED_TRAIN_PAIRS
)
TRAIN_PAIRS = _TRAIN_CANDIDATES
if len(TRAIN_PAIRS) != len(TRAIN_IDS) or len(HELDOUT_PAIRS) != len(HELDOUT_IDS):
    raise RuntimeError("factor-address split does not match symbol inventories")
SYMBOL_TO_PAIR = dict(zip(TRAIN_IDS, TRAIN_PAIRS)) | dict(zip(HELDOUT_IDS, HELDOUT_PAIRS))

BOS_ID, QUERY_ROLE_ID, SEP_ID, RECORD_ROLE_ID = 1, 2, 3, 4
QUERY_A_BASE, QUERY_B_BASE = 64, 70
RECORD_A_BASE, RECORD_B_BASE = 78, 84
VOCAB_SIZE = 128
DIMENSION = 32
MODES_UNDER_TEST = ("fixed_identity", "shared_learnable", "independent_orthogonal")


def _factor_pair(symbol_id: int) -> tuple[int, int]:
    try:
        return SYMBOL_TO_PAIR[int(symbol_id)]
    except KeyError as exc:
        raise ValueError(f"unknown semantic symbol ID: {symbol_id}") from exc


def _prompt_ids(symbol_ids, side: str, *, shift_record_b: int = 0):
    if side not in {"query", "record"}:
        raise ValueError("side must be query or record")
    role = QUERY_ROLE_ID if side == "query" else RECORD_ROLE_ID
    a_base = QUERY_A_BASE if side == "query" else RECORD_A_BASE
    b_base = QUERY_B_BASE if side == "query" else RECORD_B_BASE
    rows = []
    for raw_id in symbol_ids:
        a, b = _factor_pair(int(raw_id))
        if side == "record":
            b = (b + shift_record_b) % FACTOR_B_VALUES
        rows.append([BOS_ID, role, a_base + a, b_base + b, SEP_ID])
    return torch.tensor(rows, dtype=torch.long)


def _encode_side(model, symbol_ids, side: str, *, shift_record_b: int = 0):
    prompts = _prompt_ids(symbol_ids, side, shift_record_b=shift_record_b)
    hidden = model.forward_layer_range(
        model.token_embedding(prompts), layer_start=0, layer_end=1
    )["hidden_states"][:, 4]
    return hidden


def build_factorized_model(seed: int):
    torch.manual_seed(seed)
    config = NativeTransformerConfig(
        vocab_size=VOCAB_SIZE, d_model=DIMENSION, n_layers=1,
        n_heads=4, n_kv_heads=2, d_ff=64, max_seq_len=8,
        dropout=0.0, context_types=6, tie_embeddings=False,
        enable_lcsi=True, enable_lcsi_role_conditioning=False,
        enable_lcsi_role_output_readout=False,
    )
    return build_model(config)


@torch.no_grad()
def _step(model, reader, query_id, records, *, shift_record_b: int = 0):
    lhs_ids = [row[0] for row in records]
    rhs_ids = torch.tensor([[row[2] for row in records]], dtype=torch.long)
    query = _encode_side(model, [query_id], "query")
    keys = _encode_side(model, lhs_ids, "record", shift_record_b=shift_record_b).unsqueeze(0)
    mask = torch.ones((1, len(records)), dtype=torch.bool)
    logits, weights = reader(query, keys, rhs_ids, mask)
    pred = int(logits.argmax(dim=-1).item())
    top_index = int(weights.argmax(dim=-1).item())
    return pred, {
        "query": int(query_id),
        "top1_lhs": int(lhs_ids[top_index]),
        "predicted_next": pred,
    }


@torch.no_grad()
def _predict(model, reader, program, *, shift_record_b: int = 0):
    current = int(program["query_variable"])
    trace = []
    for _ in range(8):
        current, diagnostic = _step(
            model, reader, current, program["records"],
            shift_record_b=shift_record_b,
        )
        trace.append(diagnostic)
        if current in CONSTANT_IDS:
            break
        if current not in SYMBOL_TO_PAIR:
            break
    return current, trace


@torch.no_grad()
def _evaluate(model, reader, programs, *, shift_record_b: int = 0):
    rows = []
    for program in programs:
        prediction, trace = _predict(
            model, reader, program, shift_record_b=shift_record_b
        )
        query_identity, lhs_hit, token_correct = [], [], []
        for hop in range(len(program["path"])):
            if hop >= len(trace):
                query_identity.append(None)
                lhs_hit.append(None)
                token_correct.append(None)
                continue
            expected_query = program["path"][hop]
            expected_next = (
                program["path"][hop + 1]
                if hop + 1 < len(program["path"]) else program["target"]
            )
            query_ok = trace[hop]["query"] == expected_query
            query_identity.append(query_ok)
            lhs_hit.append(query_ok and trace[hop]["top1_lhs"] == expected_query)
            token_correct.append(trace[hop]["predicted_next"] == expected_next)
        first_error = next((
            h + 1 for h in range(min(len(trace), len(program["path"])))
            if not query_identity[h] or not token_correct[h]
        ), None)
        if first_error is None and prediction != program["target"] and len(trace) < len(program["path"]):
            first_error = len(trace) + 1
        rows.append({
            "correct": prediction == program["target"],
            "prediction": prediction,
            "gold": program["target"],
            "hops_reached": len(trace),
            "per_hop_query_identity": query_identity,
            "per_hop_lhs_hit": lhs_hit,
            "per_hop_token_correct": token_correct,
            "first_error_hop": first_error,
        })
    return rows


def train_one(seed: int, schedule, mode: str):
    torch.manual_seed(seed)
    model = build_factorized_model(seed)
    reader = AddressReader(model.config.d_model, mode, seed)
    trainable = [p for p in list(model.parameters()) + list(reader.parameters()) if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=0.004, weight_decay=0.0)
    losses = []
    for batch in schedule:
        model.train()
        reader.train()
        optimizer.zero_grad(set_to_none=True)
        lhs_ids, rhs_ids, mask = _record_batch(batch)
        batch_size, record_count = lhs_ids.shape
        key_states = _encode_side(
            model, lhs_ids.reshape(-1).tolist(), "record"
        ).reshape(batch_size, record_count, -1)
        hop_losses = []
        for hop in range(max(len(p["path"]) for p in batch)):
            active_indices = [i for i, p in enumerate(batch) if len(p["path"]) > hop]
            active = [batch[i] for i in active_indices]
            query_ids = [p["path"][hop] for p in active]
            next_ids = [
                p["path"][hop + 1] if hop + 1 < len(p["path"]) else p["target"]
                for p in active
            ]
            query_states = _encode_side(model, query_ids, "query")
            logits, _ = reader(
                query_states, key_states[active_indices],
                rhs_ids[active_indices], mask[active_indices],
            )
            targets = torch.tensor(next_ids, dtype=torch.long)
            hop_losses.append(F.nll_loss(F.log_softmax(logits, dim=-1), targets))
        loss = torch.stack(hop_losses).mean()
        if not torch.isfinite(loss):
            raise RuntimeError("non-finite factorized KV training loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        optimizer.step()
        losses.append(float(loss.detach()))
    model.eval()
    reader.eval()
    probe_rng = random.Random(seed + 810_701)
    train_probe = [
        make_program(probe_rng, depth, TRAIN_IDS)
        for depth in TRAIN_DEPTHS
        for _ in range(2)
    ]
    training_accuracy = statistics.mean(
        row["correct"] for row in _evaluate(model, reader, train_probe)
    )
    return (model, reader), {
        "seed": seed,
        "mode": mode,
        "steps": len(schedule),
        "training_probe_accuracy": training_accuracy,
        "training_probe_count": len(train_probe),
        "loss_first_20": statistics.mean(losses[:20]),
        "loss_last_20": statistics.mean(losses[-20:]),
        "trainable_parameter_count": sum(p.numel() for p in trainable),
    }


def run(steps: int = 600):
    if isinstance(steps, bool) or not isinstance(steps, int) or steps <= 0:
        raise ValueError("steps must be a positive integer")
    torch.set_num_threads(1)
    per_seed = []
    for seed in SEEDS:
        schedule, schedule_sha = build_schedule(seed, steps)
        mode_rows = []
        for mode in MODES_UNDER_TEST:
            (model, reader), training = train_one(seed, schedule, mode)
            training["schedule_sha256"] = schedule_sha
            split_rows = []
            for split, ids in (("seen", EVAL_SEEN_IDS), ("unseen", HELDOUT_IDS)):
                depth_rows = []
                for depth in EVAL_DEPTHS:
                    eval_seed = seed * 1009 + depth + (0 if split == "seen" else 90001)
                    rng = random.Random(eval_seed)
                    programs = [make_program(rng, depth, ids) for _ in range(EVAL_PROGRAMS_PER_DEPTH)]
                    expanded = paired_order_programs(programs, seed * 13 + depth)
                    rows = _evaluate(model, reader, expanded)
                    corrupted = _evaluate(model, reader, expanded, shift_record_b=1)
                    per_hop = []
                    for hop in range(depth):
                        reached = [row for row in rows if hop < row["hops_reached"]]
                        per_hop.append({
                            "hop": hop + 1,
                            "hops_reached": len(reached),
                            "total_examples": len(rows),
                            "hop_execution_rate": len(reached) / max(len(rows), 1),
                            "query_identity_accuracy": statistics.mean(
                                row["per_hop_query_identity"][hop] for row in reached
                            ) if reached else None,
                            "record_lhs_accuracy": statistics.mean(
                                row["per_hop_lhs_hit"][hop] for row in reached
                            ) if reached else None,
                            "next_token_accuracy": statistics.mean(
                                row["per_hop_token_correct"][hop] for row in reached
                            ) if reached else None,
                        })
                    depth_rows.append({
                        "depth": depth,
                        "evaluation_seed": eval_seed,
                        "accuracy": statistics.mean(row["correct"] for row in rows),
                        "record_factor_shift_accuracy": statistics.mean(row["correct"] for row in corrupted),
                        "order_invariance": statistics.mean(
                            rows[i]["prediction"] == rows[i + 1]["prediction"]
                            for i in range(0, len(rows), 2)
                        ),
                        "per_hop": per_hop,
                    })
                split_rows.append({"split": split, "depths": depth_rows})
            mode_rows.append({"training": training, "splits": split_rows})
        per_seed.append({"seed": seed, "modes": mode_rows})

    query_prompt_tokens = set(_prompt_ids(TRAIN_IDS + HELDOUT_IDS, "query").reshape(-1).tolist())
    record_prompt_tokens = set(_prompt_ids(TRAIN_IDS + HELDOUT_IDS, "record").reshape(-1).tolist())
    semantic_symbol_ids = set(TRAIN_IDS + HELDOUT_IDS)
    gates = {
        "all_factor_values_seen_in_training": (
            all(any(a == value for a, _ in TRAIN_PAIRS) for value in range(FACTOR_A_VALUES)) and
            all(any(b == value for _, b in TRAIN_PAIRS) for value in range(FACTOR_B_VALUES))
        ),
        "query_record_attribute_token_namespaces_disjoint": (
            query_prompt_tokens - {BOS_ID, QUERY_ROLE_ID, SEP_ID}
        ).isdisjoint(record_prompt_tokens - {BOS_ID, RECORD_ROLE_ID, SEP_ID}),
        "semantic_symbol_ids_absent_from_actual_address_prompts": (
            semantic_symbol_ids.isdisjoint(query_prompt_tokens | record_prompt_tokens)
        ),
    }
    for mi, mode in enumerate(MODES_UNDER_TEST):
        gates[f"{mode}_training_probe_accuracy_all_seeds"] = all(
            seed_row["modes"][mi]["training"]["training_probe_accuracy"] >= MIN_ACCURACY
            for seed_row in per_seed
        )
        for si, split in enumerate(("seen", "unseen")):
            depth_rows = [seed_row["modes"][mi]["splits"][si]["depths"] for seed_row in per_seed]
            gates[f"{mode}_{split}_accuracy_all_seed_depths"] = all(
                row["accuracy"] >= MIN_ACCURACY for seed_rows in depth_rows for row in seed_rows
            )
            gates[f"{mode}_{split}_execution_coverage_all_seed_depths"] = all(
                hop["hop_execution_rate"] >= MIN_ACCURACY
                for seed_rows in depth_rows for row in seed_rows for hop in row["per_hop"]
            )
            gates[f"{mode}_{split}_per_hop_accuracy_all_seed_depths"] = all(
                hop["hops_reached"] > 0 and
                hop["query_identity_accuracy"] is not None and
                hop["query_identity_accuracy"] >= MIN_ACCURACY and
                hop["record_lhs_accuracy"] >= MIN_ACCURACY and
                hop["next_token_accuracy"] >= MIN_ACCURACY
                for seed_rows in depth_rows for row in seed_rows for hop in row["per_hop"]
            )
            gates[f"{mode}_{split}_record_factor_shift_negative_control"] = all(
                row["record_factor_shift_accuracy"] <= 0.50
                for seed_rows in depth_rows for row in seed_rows
            )
            gates[f"{mode}_{split}_candidate_order_invariance"] = all(
                row["order_invariance"] == 1.0
                for seed_rows in depth_rows for row in seed_rows
            )
    failed = [name for name, passed in gates.items() if not passed]
    return {
        "experiment": "factorized_disjoint_namespace_native_kv_address_transfer",
        "scope": "synthetic native-Transformer factor-address transfer; not natural-language generalization",
        "factor_split": {
            "factor_a_values": FACTOR_A_VALUES,
            "factor_b_values": FACTOR_B_VALUES,
            "train_symbol_count": len(TRAIN_IDS),
            "heldout_symbol_count": len(HELDOUT_IDS),
            "train_pairs": [list(x) for x in TRAIN_PAIRS],
            "heldout_pairs": [list(x) for x in HELDOUT_PAIRS],
            "every_factor_value_seen_in_training": all(
                any(a == value for a, _ in TRAIN_PAIRS) and
                any(b == value for _, b in TRAIN_PAIRS)
                for value in range(max(FACTOR_A_VALUES, FACTOR_B_VALUES))
                if value < FACTOR_A_VALUES
            ) and all(any(b == value for _, b in TRAIN_PAIRS) for value in range(FACTOR_B_VALUES)),
            "query_and_record_attribute_token_namespaces_disjoint": (
                set(range(QUERY_A_BASE, QUERY_A_BASE + FACTOR_A_VALUES)) |
                set(range(QUERY_B_BASE, QUERY_B_BASE + FACTOR_B_VALUES))
            ).isdisjoint(
                set(range(RECORD_A_BASE, RECORD_A_BASE + FACTOR_A_VALUES)) |
                set(range(RECORD_B_BASE, RECORD_B_BASE + FACTOR_B_VALUES))
            ),
            "semantic_symbol_ids_enter_prompts": False,
        },
        "seeds": per_seed,
        "acceptance_gates": gates,
        "failed_acceptance_gates": failed,
    }


def main(output_path: str, steps: int):
    result = run(steps)
    result["runtime"] = {
        "torch_version": torch.__version__,
        "python_version": __import__("platform").python_version(),
    }
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--output", default="artifacts/factorized_disjoint_namespace_native_kv.json")
    args = parser.parse_args()
    result = main(args.output, args.steps)
    raise SystemExit(1 if result["failed_acceptance_gates"] else 0)
