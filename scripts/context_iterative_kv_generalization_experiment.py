"""Held-out-symbol and initialization ablations for iterative KV binding.

This experiment tests whether iterative record lookup generalizes to variable
symbols whose embedding rows were never used during training. It also compares
the current identity query/key initialization with independently initialized
orthogonal projections. Evidence is synthetic and limited to unique-LHS
assignment tables; it is not natural-language or production evidence.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import platform
import random
import statistics
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from scripts.context_iterative_kv_variable_binding import IterativeKeyValueReader, _query_hidden, _paired_record_orders
from scripts.context_multihop_variable_binding_experiment import build_model_for_seed

SEEDS = (1729, 2718, 31415, 42424, 65537)
TRAIN_VARIABLE_IDS = tuple(range(10, 42))
EVAL_SEEN_VARIABLE_IDS = tuple(range(10, 18))
HELDOUT_VARIABLE_IDS = tuple(range(42, 50))
CONSTANT_IDS = tuple(range(50, 54))
TRAIN_DEPTHS = (1, 2, 3, 4)
EVAL_DEPTHS = tuple(range(1, 9))
BATCH_SIZE = 8
EVAL_PROGRAMS = 24
STEPS = 400
MIN_ACCURACY = 0.95
MAX_HOPS = 8
ARMS = ("identity", "orthogonal")
POOLS = ("seen", "heldout")
CONDITIONS = ("original", "renaming", "counterfactual")


def _tensor_sha256(tensor: torch.Tensor) -> str:
    raw = bytes(tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).tolist())
    return hashlib.sha256(raw).hexdigest()


def _module_sha256(module: nn.Module) -> str:
    digest = hashlib.sha256()
    for name, parameter in sorted(module.named_parameters()):
        digest.update(name.encode("utf-8"))
        digest.update(_tensor_sha256(parameter).encode("ascii"))
    return digest.hexdigest()


def make_program(rng: random.Random, depth: int, variable_ids: tuple[int, ...]):
    if isinstance(depth, bool) or not isinstance(depth, int) or not 1 <= depth <= min(MAX_HOPS, len(variable_ids)):
        raise ValueError("depth is outside the variable inventory")
    path = rng.sample(list(variable_ids), depth)
    target = rng.choice(CONSTANT_IDS)
    assignments = {}
    for left, right in zip(path[:-1], path[1:]):
        assignments[left] = right
    assignments[path[-1]] = target

    remaining = [v for v in variable_ids if v not in set(path)]
    rng.shuffle(remaining)
    while len(remaining) >= 2:
        chain_size = min(rng.randint(2, 4), len(remaining))
        chain, remaining = remaining[:chain_size], remaining[chain_size:]
        for left, right in zip(chain[:-1], chain[1:]):
            assignments[left] = right
        assignments[chain[-1]] = rng.choice(CONSTANT_IDS)
    for variable in remaining:
        assignments[variable] = rng.choice(CONSTANT_IDS)

    records = [(left, 6, right) for left, right in assignments.items()]
    if len(records) != len(variable_ids) or len({row[0] for row in records}) != len(records):
        raise AssertionError("each variable must have exactly one LHS record")
    return {"query_variable": path[0], "target": target, "depth": depth,
            "records": records, "path": path}


def make_schedule(seed: int, steps: int = STEPS):
    rng = random.Random(seed + 101)
    schedule, digest = [], hashlib.sha256()
    for _ in range(steps):
        programs = [make_program(rng, rng.choice(TRAIN_DEPTHS), TRAIN_VARIABLE_IDS)
                    for _ in range(BATCH_SIZE)]
        for program in programs:
            rng.shuffle(program["records"])
        digest.update(json.dumps(programs, sort_keys=True).encode("utf-8") + b"\n")
        schedule.append(programs)
    return schedule, digest.hexdigest()


def build_arms(seed: int):
    torch.manual_seed(seed)
    base = build_model_for_seed(seed)
    # Tie the output classifier to the input embedding so the model can copy
    # a never-trained symbol vector at evaluation time.
    base.lm_head.weight = base.token_embedding.weight
    if base.lm_head.weight.data_ptr() != base.token_embedding.weight.data_ptr():
        raise AssertionError("input embedding and output classifier are not tied")

    identity_model = copy.deepcopy(base)
    orthogonal_model = copy.deepcopy(base)
    torch.manual_seed(seed + 3031)
    identity_reader = IterativeKeyValueReader(base.config.d_model)
    orthogonal_reader = copy.deepcopy(identity_reader)
    torch.manual_seed(seed + 3032)
    nn.init.orthogonal_(orthogonal_reader.query.weight)
    torch.manual_seed(seed + 3033)
    nn.init.orthogonal_(orthogonal_reader.key.weight)
    return {
        "identity": (identity_model, identity_reader),
        "orthogonal": (orthogonal_model, orthogonal_reader),
    }


def _record_tensors(programs, device="cpu"):
    lhs = torch.tensor([[row[0] for row in p["records"]] for p in programs],
                       dtype=torch.long, device=device)
    rhs = torch.tensor([[row[2] for row in p["records"]] for p in programs],
                       dtype=torch.long, device=device)
    return lhs, rhs, torch.ones_like(lhs, dtype=torch.bool)


def train_arm(model, reader, schedule, *, steps: int):
    initial_model_sha = _module_sha256(model)
    initial_reader_sha = _module_sha256(reader)
    initial_model = {n: p.detach().clone() for n, p in model.named_parameters()}
    initial_reader = {n: p.detach().clone() for n, p in reader.named_parameters()}
    heldout_before = model.token_embedding.weight[list(HELDOUT_VARIABLE_IDS)].detach().clone()

    optimizer = torch.optim.AdamW(
        list(model.parameters()) + list(reader.parameters()), lr=0.004, weight_decay=0.0,
    )
    losses = []
    for programs in schedule:
        model.train()
        reader.train()
        optimizer.zero_grad(set_to_none=True)
        lhs, rhs, mask = _record_tensors(programs)
        lhs_emb, rhs_emb = model.token_embedding(lhs), model.token_embedding(rhs)
        hop_losses = []
        for hop in range(max(len(p["path"]) for p in programs)):
            indices = [i for i, p in enumerate(programs) if len(p["path"]) > hop]
            active = [programs[i] for i in indices]
            qids = torch.tensor([p["path"][hop] for p in active], dtype=torch.long)
            targets = torch.tensor([
                p["path"][hop + 1] if hop + 1 < len(p["path"]) else p["target"]
                for p in active
            ], dtype=torch.long)
            query = _query_hidden(model, qids)
            read, _ = reader(query, lhs_emb[indices], rhs_emb[indices], mask[indices])
            logits = model.lm_head(model.final_norm(read)).clone()
            # These classes are never targets or inputs during training. Masking
            # them prevents tied-output negative gradients from touching their rows.
            logits[:, list(HELDOUT_VARIABLE_IDS)] = torch.finfo(logits.dtype).min
            hop_losses.append(F.cross_entropy(logits, targets))
        loss = torch.stack(hop_losses).mean()
        if not torch.isfinite(loss):
            raise RuntimeError("non-finite held-out-symbol training loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(model.parameters()) + list(reader.parameters()), 1.0)
        optimizer.step()
        losses.append(float(loss.detach()))

    changed_model = sum(not torch.equal(initial_model[n], p.detach())
                        for n, p in model.named_parameters())
    changed_reader = sum(not torch.equal(initial_reader[n], p.detach())
                         for n, p in reader.named_parameters())
    heldout_after = model.token_embedding.weight[list(HELDOUT_VARIABLE_IDS)].detach()
    heldout_unchanged = torch.equal(heldout_before, heldout_after)
    model.eval()
    reader.eval()
    return {
        "initial_model_sha256": initial_model_sha,
        "initial_reader_sha256": initial_reader_sha,
        "final_model_sha256": _module_sha256(model),
        "final_reader_sha256": _module_sha256(reader),
        "changed_model_parameter_count": changed_model,
        "changed_reader_parameter_count": changed_reader,
        "heldout_embedding_rows_before_sha256": _tensor_sha256(heldout_before),
        "heldout_embedding_rows_after_sha256": _tensor_sha256(heldout_after),
        "heldout_embedding_rows_unchanged": heldout_unchanged,
        "steps": len(schedule),
        "loss_first_20_mean": statistics.mean(losses[:min(20, len(losses))]),
        "loss_last_20_mean": statistics.mean(losses[-min(20, len(losses)):]),
    }


@torch.no_grad()
def predict_trace(model, reader, query_variable: int, records):
    """Inference API accepts only the query symbol and records; no oracle fields."""
    current = int(query_variable)
    lhs = torch.tensor([[row[0] for row in records]], dtype=torch.long)
    rhs = torch.tensor([[row[2] for row in records]], dtype=torch.long)
    mask = torch.ones_like(lhs, dtype=torch.bool)
    lhs_emb, rhs_emb = model.token_embedding(lhs), model.token_embedding(rhs)
    trace = []
    for _ in range(MAX_HOPS):
        query = _query_hidden(model, torch.tensor([current], dtype=torch.long))
        read, weights = reader(query, lhs_emb, rhs_emb, mask)
        logits = model.lm_head(model.final_norm(read))
        predicted = int(logits.argmax(dim=-1).item())
        trace.append({"query": current, "prediction": predicted,
                      "weights": weights[0].detach().cpu().tolist()})
        current = predicted
        if current in CONSTANT_IDS:
            break
        if current not in TRAIN_VARIABLE_IDS and current not in HELDOUT_VARIABLE_IDS:
            break
    return current, trace


def _rename_programs(programs, variable_ids, seed):
    rng = random.Random(seed)
    renamed = []
    for p in programs:
        mapping = dict(zip(variable_ids, rng.sample(list(variable_ids), len(variable_ids))))
        q = dict(p)
        q["query_variable"] = mapping[p["query_variable"]]
        q["path"] = [mapping[v] for v in p["path"]]
        q["records"] = [(mapping[l], op, mapping[r] if r in mapping else r)
                        for l, op, r in p["records"]]
        renamed.append(q)
    return renamed


def _counterfactual_programs(programs):
    changed = []
    for p in programs:
        q = dict(p)
        alt = CONSTANT_IDS[(CONSTANT_IDS.index(p["target"]) + 1) % len(CONSTANT_IDS)]
        terminal = p["path"][-1]
        q["records"] = [(l, op, alt if l == terminal else r) for l, op, r in p["records"]]
        q["target"] = alt
        changed.append(q)
    return changed


def evaluate_condition(model, reader, programs, *, permutation_seed):
    expanded, permutation_rows = _paired_record_orders(programs, permutation_seed)
    predictions, traces = [], []
    for p in expanded:
        prediction, trace = predict_trace(model, reader, p["query_variable"], p["records"])
        predictions.append(prediction)
        traces.append(trace)

    hop_rows = []
    for hop in range(MAX_HOPS):
        query_hits, retrieval_hits, retrieval_conditional_hits = [], [], []
        next_hits, ranks, correct_weights, entropies, top1_weights = [], [], [], [], []
        for expanded_index, p in enumerate(expanded):
            if hop >= len(p["path"]):
                continue
            expected_query = p["path"][hop]
            expected_next = p["path"][hop + 1] if hop + 1 < len(p["path"]) else p["target"]
            record_index = next(i for i, row in enumerate(p["records"]) if row[0] == expected_query)
            trace = traces[expanded_index]
            if hop >= len(trace):
                query_hits.append(0)
                retrieval_hits.append(0)
                next_hits.append(0)
                ranks.append(len(p["records"]))
                correct_weights.append(0.0)
                continue
            query_ok = trace[hop]["query"] == expected_query
            query_hits.append(int(query_ok))
            weights = trace[hop]["weights"]
            order = sorted(range(len(weights)), key=lambda i: weights[i], reverse=True)
            rank = order.index(record_index) + 1
            retrieval_ok = order[0] == record_index
            retrieval_hits.append(int(query_ok and retrieval_ok))
            if query_ok:
                retrieval_conditional_hits.append(int(retrieval_ok))
            next_hits.append(int(trace[hop]["prediction"] == expected_next))
            ranks.append(rank)
            correct_weights.append(float(weights[record_index]))
            top1_weights.append(float(max(weights)))
            entropies.append(float(-sum(w * math.log(max(w, 1e-12)) for w in weights)))
        hop_rows.append({
            "hop": hop + 1,
            "query_identity_accuracy": statistics.mean(query_hits) if query_hits else None,
            "retrieval_accuracy": statistics.mean(retrieval_hits) if retrieval_hits else None,
            "retrieval_given_correct_query_accuracy": (
                statistics.mean(retrieval_conditional_hits) if retrieval_conditional_hits else 0.0),
            "next_hop_token_accuracy": statistics.mean(next_hits) if next_hits else None,
            "mean_correct_key_rank": statistics.mean(ranks) if ranks else None,
            "mean_correct_key_attention": statistics.mean(correct_weights) if correct_weights else None,
            "mean_top1_attention": statistics.mean(top1_weights) if top1_weights else None,
            "mean_attention_entropy": statistics.mean(entropies) if entropies else None,
            "evaluated_hop_instances": len(next_hits),
        })

    first_error = {}
    for i, p in enumerate(expanded):
        error_hop = None
        for hop, expected_query in enumerate(p["path"]):
            expected_next = p["path"][hop + 1] if hop + 1 < len(p["path"]) else p["target"]
            if hop >= len(traces[i]) or traces[i][hop]["prediction"] != expected_next:
                error_hop = hop + 1
                break
        key = str(error_hop) if error_hop is not None else "none"
        first_error[key] = first_error.get(key, 0) + 1

    correct = [int(pred == p["target"]) for pred, p in zip(predictions, expanded)]
    return {
        "accuracy": sum(correct) / len(correct),
        "order_invariant_rate": sum(predictions[i] == predictions[i + 1]
                                    for i in range(0, len(predictions), 2)) / len(programs),
        "record_order_schedule_sha256": hashlib.sha256(
            json.dumps(permutation_rows, separators=(",", ":")).encode("utf-8")
        ).hexdigest(),
        "per_hop": hop_rows,
        "first_error_hop_counts": first_error,
        "predictions": predictions,
    }


def _clean_metrics(result):
    return {k: v for k, v in result.items() if k != "predictions"}


def acceptance_exit_code(result):
    if not isinstance(result, dict) or not isinstance(result.get("failed_acceptance_gates"), list):
        raise ValueError("result must contain failed_acceptance_gates")
    return 1 if result["failed_acceptance_gates"] else 0


def main(output_path="artifacts/context_iterative_kv_generalization_experiment.json", steps=STEPS):
    torch.set_num_threads(1)
    per_seed = []
    for seed in SEEDS:
        schedule, schedule_sha = make_schedule(seed, steps)
        arms = build_arms(seed)
        initial_model_hashes = {arm: _module_sha256(pair[0]) for arm, pair in arms.items()}
        training = {}
        for arm, (model, reader) in arms.items():
            training[arm] = train_arm(model, reader, schedule, steps=steps)
            training[arm]["training_schedule_sha256"] = schedule_sha

        pool_results = {}
        for pool_index, pool in enumerate(POOLS):
            variable_ids = EVAL_SEEN_VARIABLE_IDS if pool == "seen" else HELDOUT_VARIABLE_IDS
            pool_results[pool] = {}
            for depth in EVAL_DEPTHS:
                rng = random.Random(seed * 1009 + depth + pool_index * 100003)
                programs = [make_program(rng, depth, variable_ids) for _ in range(EVAL_PROGRAMS)]
                renamed = _rename_programs(programs, variable_ids,
                                           seed * 7919 + depth + pool_index * 100003)
                counterfactual = _counterfactual_programs(programs)
                conditions = {
                    "original": programs,
                    "renaming": renamed,
                    "counterfactual": counterfactual,
                }
                result = {}
                for condition, condition_programs in conditions.items():
                    result[condition] = {}
                    for arm, (model, reader) in arms.items():
                        evaluated = evaluate_condition(
                            model, reader, condition_programs,
                            permutation_seed=seed * 13 + depth + pool_index * 100003,
                        )
                        result[condition][arm] = evaluated
                changed_rate = {
                    arm: sum(
                        result["original"][arm]["predictions"][2 * i]
                        != result["counterfactual"][arm]["predictions"][2 * i]
                        for i in range(len(programs))
                    ) / len(programs)
                    for arm in ARMS
                }
                pool_results[pool][str(depth)] = {
                    "conditions": {
                        condition: {arm: _clean_metrics(metrics[arm])
                                    for arm in ARMS}
                        for condition, metrics in result.items()
                    },
                    "counterfactual_changed_prediction_rate": changed_rate,
                }
        per_seed.append({
            "seed": seed,
            "training_schedule_sha256": schedule_sha,
            "initial_model_sha256_by_arm": initial_model_hashes,
            "training": training,
            "evaluation": pool_results,
        })

    summary = {}
    for pool in POOLS:
        summary[pool] = {}
        for depth in EVAL_DEPTHS:
            rows = [r["evaluation"][pool][str(depth)] for r in per_seed]
            summary[pool][str(depth)] = {
                "conditions": {
                    condition: {
                        arm: {
                            "mean_accuracy": statistics.mean(
                                row["conditions"][condition][arm]["accuracy"] for row in rows
                            ),
                            "min_seed_accuracy": min(
                                row["conditions"][condition][arm]["accuracy"] for row in rows
                            ),
                            "min_seed_order_invariance": min(
                                row["conditions"][condition][arm]["order_invariant_rate"] for row in rows
                            ),
                            "min_seed_query_identity_accuracy": min(
                                min(h["query_identity_accuracy"] for h in row["conditions"][condition][arm]["per_hop"]
                                    if h["query_identity_accuracy"] is not None)
                                for row in rows
                            ),
                            "min_seed_retrieval_given_correct_query_accuracy": min(
                                min(h["retrieval_given_correct_query_accuracy"]
                                    for h in row["conditions"][condition][arm]["per_hop"])
                                for row in rows
                            ),
                            "min_seed_retrieval_accuracy": min(
                                min(h["retrieval_accuracy"] for h in row["conditions"][condition][arm]["per_hop"]
                                    if h["retrieval_accuracy"] is not None)
                                for row in rows
                            ),
                            "min_seed_next_hop_accuracy": min(
                                min(h["next_hop_token_accuracy"] for h in row["conditions"][condition][arm]["per_hop"]
                                    if h["next_hop_token_accuracy"] is not None)
                                for row in rows
                            ),
                        }
                        for arm in ARMS
                    }
                    for condition in CONDITIONS
                },
                "min_seed_counterfactual_changed_prediction_rate": {
                    arm: min(row["counterfactual_changed_prediction_rate"][arm] for row in rows)
                    for arm in ARMS
                },
            }

    gates = {
        "paired_initial_model_weights_identical": all(
            r["initial_model_sha256_by_arm"]["identity"]
            == r["initial_model_sha256_by_arm"]["orthogonal"] for r in per_seed
        ),
        "paired_training_schedules_identical": all(
            r["training"]["identity"]["training_schedule_sha256"]
            == r["training"]["orthogonal"]["training_schedule_sha256"] for r in per_seed
        ),
        "paired_eval_record_order_schedules_identical": all(
            len({
                r["evaluation"][pool][str(depth)]["conditions"][condition][arm]["record_order_schedule_sha256"]
                for condition in CONDITIONS for arm in ARMS
            }) == 1
            for r in per_seed for pool in POOLS for depth in EVAL_DEPTHS
        ),
        "all_arms_update_model_and_reader": all(
            r["training"][arm]["changed_model_parameter_count"] > 0
            and r["training"][arm]["changed_reader_parameter_count"] > 0
            for r in per_seed for arm in ARMS
        ),
        "heldout_embedding_rows_never_updated": all(
            r["training"][arm]["heldout_embedding_rows_unchanged"]
            for r in per_seed for arm in ARMS
        ),
        "all_eval_conditions_meet_accuracy_gate": all(
            summary[pool][str(depth)]["conditions"][condition][arm]["min_seed_accuracy"] >= MIN_ACCURACY
            for pool in POOLS for depth in EVAL_DEPTHS
            for condition in CONDITIONS for arm in ARMS
        ),
        "all_eval_conditions_meet_order_invariance_gate": all(
            summary[pool][str(depth)]["conditions"][condition][arm]["min_seed_order_invariance"] == 1.0
            for pool in POOLS for depth in EVAL_DEPTHS
            for condition in CONDITIONS for arm in ARMS
        ),
        "all_eval_conditions_meet_per_hop_query_identity_gate": all(
            summary[pool][str(depth)]["conditions"][condition][arm]["min_seed_query_identity_accuracy"] >= MIN_ACCURACY
            for pool in POOLS for depth in EVAL_DEPTHS
            for condition in CONDITIONS for arm in ARMS
        ),
        "all_eval_conditions_meet_per_hop_retrieval_gate": all(
            summary[pool][str(depth)]["conditions"][condition][arm]["min_seed_retrieval_accuracy"] >= MIN_ACCURACY
            and summary[pool][str(depth)]["conditions"][condition][arm]["min_seed_retrieval_given_correct_query_accuracy"] >= MIN_ACCURACY
            for pool in POOLS for depth in EVAL_DEPTHS
            for condition in CONDITIONS for arm in ARMS
        ),
        "all_eval_conditions_meet_per_hop_token_gate": all(
            summary[pool][str(depth)]["conditions"][condition][arm]["min_seed_next_hop_accuracy"] >= MIN_ACCURACY
            for pool in POOLS for depth in EVAL_DEPTHS
            for condition in CONDITIONS for arm in ARMS
        ),
        "all_counterfactual_conditions_are_sensitive": all(
            summary[pool][str(depth)]["min_seed_counterfactual_changed_prediction_rate"][arm] >= MIN_ACCURACY
            for pool in POOLS for depth in EVAL_DEPTHS for arm in ARMS
        ),
    }
    result = {
        "schema_version": 1,
        "experiment": "iterative KV binding: identity vs orthogonal query/key initialization and held-out variable IDs",
        "scope": "synthetic unique-LHS assignment tables only; not natural-language or production evidence; no duplicate-key conflict/version semantics",
        "seeds": list(SEEDS), "train_steps_per_arm": steps, "batch_size": BATCH_SIZE,
        "training_variable_ids": list(TRAIN_VARIABLE_IDS),
        "eval_seen_variable_ids": list(EVAL_SEEN_VARIABLE_IDS),
        "heldout_variable_ids": list(HELDOUT_VARIABLE_IDS),
        "constant_ids": list(CONSTANT_IDS), "train_depths": list(TRAIN_DEPTHS),
        "evaluation_depths": list(EVAL_DEPTHS), "minimum_accuracy": MIN_ACCURACY,
        "embedding_output_tied": True, "heldout_output_classes_masked_during_training": True,
        "arms": list(ARMS), "per_seed": per_seed, "summary": summary,
        "acceptance_gates": gates,
        "failed_acceptance_gates": [name for name, passed in gates.items() if not passed],
        "provenance": {
            "python_version": platform.python_version(), "torch_version": str(torch.__version__),
            "github_run_id": os.environ.get("GITHUB_RUN_ID"),
            "github_sha": os.environ.get("GITHUB_SHA"), "github_ref": os.environ.get("GITHUB_REF"),
            "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "kv_reader_source_sha256": hashlib.sha256(
                Path(__file__).with_name("context_iterative_kv_variable_binding.py").read_bytes()
            ).hexdigest(),
            "base_generator_sha256": hashlib.sha256(
                Path(__file__).with_name("context_multihop_variable_binding_experiment.py").read_bytes()
            ).hexdigest(),
        },
    }
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps({"failed_acceptance_gates": result["failed_acceptance_gates"],
                      "summary": summary, "output": str(output)}, indent=2))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="artifacts/context_iterative_kv_generalization_experiment.json")
    parser.add_argument("--steps", type=int, default=STEPS)
    args = parser.parse_args()
    raise SystemExit(acceptance_exit_code(main(args.output, args.steps)))
