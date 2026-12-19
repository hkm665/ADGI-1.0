"""Per-hop diagnostics for the learned iterative KV variable-binding executor.

This script preserves the trained model and inference path. Oracle paths are used
only to annotate expected intermediate states after prediction, never as inputs.
Synthetic mechanism diagnostics only; not natural-language evidence.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
from pathlib import Path

import torch
import torch.nn.functional as F

from scripts import context_iterative_kv_variable_binding as iterative
from scripts.context_multihop_variable_binding_experiment import (
    EVAL_DEPTHS, EVAL_PROGRAMS_PER_DEPTH, SEEDS, make_program,
)


@torch.no_grad()
def trace_candidate(model, reader, program, *, top_k=5):
    """Run the exact candidate inference loop and expose every intermediate hop."""
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
        raise ValueError("top_k must be a positive integer")
    records = [(int(lhs), int(operator), int(rhs)) for lhs, operator, rhs in program["records"]]
    lhs_ids = torch.tensor([[row[0] for row in records]], dtype=torch.long)
    rhs_ids = torch.tensor([[row[2] for row in records]], dtype=torch.long)
    record_mask = torch.ones_like(lhs_ids, dtype=torch.bool)
    lhs_embeddings = iterative._address_hidden(model, lhs_ids)
    rhs_embeddings = model.token_embedding(rhs_ids)

    # Oracle path is strictly annotation-only. It is not read by the execution loop.
    oracle_path = [int(x) for x in program.get("path", [])]
    oracle_target = int(program["target"])
    current = int(program["query_variable"])
    hops = []

    for hop_index in range(iterative.MAX_HOPS):
        query_ids = torch.tensor([current], dtype=torch.long)
        query_state = iterative._query_hidden(model, query_ids)
        projected_query = F.normalize(reader.address(query_state), dim=-1)
        projected_keys = F.normalize(reader.address(lhs_embeddings), dim=-1)
        raw_scores = torch.einsum("bd,brd->br", projected_query, projected_keys)
        scores = raw_scores * reader.log_temperature.exp().clamp(max=100.0)
        scores = scores.masked_fill(~record_mask, torch.finfo(scores.dtype).min)
        attention = torch.softmax(scores, dim=-1)
        projected_values = reader.value(rhs_embeddings)
        read_state = torch.einsum("br,brd->bd", attention, projected_values)
        logits = model.lm_head(model.final_norm(read_state))
        probabilities = torch.softmax(logits, dim=-1)
        prediction = int(logits.argmax(dim=-1).item())

        matching_indices = [i for i, row in enumerate(records) if row[0] == current]
        attention_on_matching_address = sum(float(attention[0, i]) for i in matching_indices)
        selected_index = int(attention.argmax(dim=-1).item())
        selected_record = records[selected_index]
        top_indices = torch.topk(attention[0], k=min(top_k, len(records))).indices.tolist()
        top_records = [
            {
                "record_index": int(i),
                "lhs": records[i][0],
                "operator": records[i][1],
                "rhs": records[i][2],
                "attention_weight": float(attention[0, i]),
            }
            for i in top_indices
        ]
        top_tokens = torch.topk(probabilities[0], k=min(top_k, probabilities.shape[-1])).indices.tolist()
        top_predictions = [
            {"token_id": int(token), "probability": float(probabilities[0, token])}
            for token in top_tokens
        ]

        expected_query = oracle_path[hop_index] if hop_index < len(oracle_path) else None
        expected_next = (
            oracle_path[hop_index + 1]
            if hop_index + 1 < len(oracle_path)
            else oracle_target
        ) if expected_query is not None else None
        query_matches_oracle = expected_query is None or current == expected_query
        next_matches_oracle = expected_next is None or prediction == expected_next

        hop_row = {
            "hop": hop_index + 1,
            "query_token_id": current,
            "oracle_query_token_id_annotation": expected_query,
            "query_matches_oracle_annotation": query_matches_oracle,
            "query_state_norm": float(query_state.norm()),
            "query_state": [round(float(x), 7) for x in query_state[0].tolist()],
            "matching_lhs_record_indices": matching_indices,
            "attention_mass_on_matching_lhs": attention_on_matching_address,
            "attention_argmax_record_index": selected_index,
            "attention_argmax_lhs": selected_record[0],
            "attention_argmax_rhs": selected_record[2],
            "attention_argmax_is_matching_lhs": selected_record[0] == current,
            "top_address_reads": top_records,
            "retrieved_value_state_norm": float(read_state.norm()),
            "retrieved_value_state": [round(float(x), 7) for x in read_state[0].tolist()],
            "top_token_predictions": top_predictions,
            "predicted_token_id": prediction,
            "oracle_next_token_id_annotation": expected_next,
            "prediction_matches_oracle_next_annotation": next_matches_oracle,
            "state_transition": {
                "from_query_token_id": current,
                "to_predicted_token_id": prediction,
                "next_query_state_recomputed_from_predicted_token": True,
            },
        }
        hops.append(hop_row)
        current = prediction
        if current in iterative.CONSTANT_IDS or not 10 <= current <= 21:
            break

    return {
        "query_variable": int(program["query_variable"]),
        "target": oracle_target,
        "depth": int(program.get("depth", len(oracle_path))),
        "record_count": len(records),
        "prediction": current,
        "correct": current == oracle_target,
        "hop_count": len(hops),
        "hops": hops,
    }


def run(*, steps=iterative.STEPS, seeds=SEEDS, depths=EVAL_DEPTHS,
        programs_per_depth=EVAL_PROGRAMS_PER_DEPTH, top_k=5):
    if isinstance(steps, bool) or not isinstance(steps, int) or steps <= 0:
        raise ValueError("steps must be a positive integer")
    if not seeds or not depths or programs_per_depth <= 0:
        raise ValueError("seeds, depths and programs_per_depth must be positive")
    torch.set_num_threads(1)
    seed_results = []
    for seed in seeds:
        schedule, schedule_sha = iterative.make_schedule(seed, steps)
        (model, reader), training = iterative.train_arm(seed, schedule, candidate=True)
        training["training_schedule_sha256"] = schedule_sha
        depth_results = []
        for depth in depths:
            import random
            rng = random.Random(seed * 1009 + depth)
            programs = [make_program(rng, depth) for _ in range(programs_per_depth)]
            traces = [trace_candidate(model, reader, program, top_k=top_k) for program in programs]
            hop_rows = [hop for trace in traces for hop in trace["hops"]]
            depth_results.append({
                "depth": depth,
                "program_count": len(programs),
                "final_accuracy": sum(trace["correct"] for trace in traces) / len(traces),
                "address_argmax_accuracy_by_hop": {
                    str(h): sum(
                        row["attention_argmax_is_matching_lhs"]
                        for row in hop_rows if row["hop"] == h
                    ) / max(1, sum(row["hop"] == h for row in hop_rows))
                    for h in range(1, depth + 1)
                },
                "mean_attention_mass_on_matching_lhs_by_hop": {
                    str(h): (
                        sum(row["attention_mass_on_matching_lhs"] for row in hop_rows if row["hop"] == h)
                        / max(1, sum(row["hop"] == h for row in hop_rows))
                    )
                    for h in range(1, depth + 1)
                },
                "prediction_matches_oracle_next_by_hop": {
                    str(h): (
                        sum(row["prediction_matches_oracle_next_annotation"] for row in hop_rows if row["hop"] == h)
                        / max(1, sum(row["hop"] == h for row in hop_rows))
                    )
                    for h in range(1, depth + 1)
                },
                "query_matches_oracle_by_hop": {
                    str(h): (
                        sum(row["query_matches_oracle_annotation"] for row in hop_rows if row["hop"] == h)
                        / max(1, sum(row["hop"] == h for row in hop_rows))
                    )
                    for h in range(1, depth + 1)
                },
                "traces": traces,
            })
        seed_results.append({
            "seed": seed,
            "training": training,
            "depth_results": depth_results,
        })
    return {
        "schema_version": 1,
        "experiment": "iterative_kv_per_hop_trace",
        "scope": "synthetic mechanism diagnostics only; not natural-language or production evidence",
        "protocol": {
            "steps_per_seed": steps,
            "seeds": list(seeds),
            "evaluation_depths": list(depths),
            "programs_per_depth_per_seed": programs_per_depth,
            "top_k_diagnostics": top_k,
            "oracle_path_used_only_for_post_prediction_annotations": True,
            "inference_execution_unchanged": True,
            "records_are_unordered": True,
        },
        "per_seed": seed_results,
        "provenance": {
            "python_version": platform.python_version(),
            "torch_version": str(torch.__version__),
            "github_run_id": os.environ.get("GITHUB_RUN_ID"),
            "github_sha": os.environ.get("GITHUB_SHA"),
            "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        },
    }


def main(output_path, steps, top_k):
    result = run(steps=steps, top_k=top_k)
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({
        "experiment": result["experiment"],
        "seed_count": len(result["per_seed"]),
        "depth_count": len(result["protocol"]["evaluation_depths"]),
        "program_count": sum(
            row["program_count"]
            for seed in result["per_seed"]
            for row in seed["depth_results"]
        ),
        "output": str(output),
    }, indent=2))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=iterative.STEPS)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--output", default="artifacts/context_iterative_kv_per_hop_trace.json")
    args = parser.parse_args()
    main(args.output, args.steps, args.top_k)
