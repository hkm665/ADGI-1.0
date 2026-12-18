"""Leakage-safe held-out joint generation with shared field-value tokens."""
from __future__ import annotations

import hashlib
import json
import os
import platform
import random
import sys
from pathlib import Path

import torch

from adgi.native_transformer import NativeTransformerConfig, build_model
from adgi.cognitive_context import CHANNELS

SEEDS = (1729, 2718, 31415, 42424, 65537)
COMBINATIONS = ((0, 0), (0, 1), (1, 0), (1, 1))
HELDOUT_BY_SEED = tuple(COMBINATIONS[i % 4] for i in range(len(SEEDS)))
STEPS = 1200
REPEATS_PER_PAIR = 10
INPUT_VALUE_IDS = (40, 41)
OUTPUT_VALUE_IDS = (20, 21)
TASK_RECORD_CHANNEL_ID = CHANNELS["task"]
EVIDENCE_RECORD_CHANNEL_ID = CHANNELS["evidence"]
QUERY_ID, BOS_ID, SEP_ID = 10, 1, 12
PROMPT = (BOS_ID, QUERY_ID, SEP_ID)
MIN_ACCURACY = 0.95


def split_factor_combinations(heldout):
    heldout = tuple(heldout)
    if heldout not in COMBINATIONS:
        raise ValueError("invalid heldout pair")
    train = tuple(pair for pair in COMBINATIONS if pair != heldout)
    if {p[0] for p in train} != {0, 1} or {p[1] for p in train} != {0, 1}:
        raise ValueError("factor values missing from train split")
    if set(train) & {heldout}:
        raise AssertionError("train/heldout overlap")
    return train, (heldout,)


def encode_context_records(content_bit, channel_bit, permutation=0):
    """Return aligned (value-token, type-id) records; only whole pairs move."""
    if content_bit not in (0, 1) or channel_bit not in (0, 1):
        raise ValueError("factors must be binary")
    if permutation not in (0, 1):
        raise ValueError("permutation must be 0 or 1")
    records = [
        (INPUT_VALUE_IDS[content_bit], TASK_RECORD_CHANNEL_ID),
        (INPUT_VALUE_IDS[channel_bit], EVIDENCE_RECORD_CHANNEL_ID),
    ]
    if permutation:
        records.reverse()
    return tuple(zip(*records))


def encode_rows(rows):
    """Rows are (content_bit, channel_bit, permutation) triples."""
    inputs, labels, context_ids, context_types = [], [], [], []
    for content_bit, channel_bit, permutation in rows:
        first = OUTPUT_VALUE_IDS[content_bit]
        second = OUTPUT_VALUE_IDS[channel_bit]
        inputs.append([BOS_ID, QUERY_ID, SEP_ID, first, second])
        labels.append([-100, -100, -100, first, second])
        ids, types = encode_context_records(content_bit, channel_bit, permutation)
        context_ids.append(ids)
        context_types.append(types)
    return tuple(torch.tensor(v, dtype=torch.long) for v in (inputs, labels, context_ids, context_types))


def make_training_batch(heldout, generator):
    train_pairs, _ = split_factor_combinations(heldout)
    rows = [
        (content, channel, repeat % 2)
        for content, channel in train_pairs
        for repeat in range(REPEATS_PER_PAIR)
    ]
    order = torch.randperm(len(rows), generator=generator).tolist()
    rows = [rows[index] for index in order]
    return encode_rows(rows), rows


def tensor_fingerprint(tensor):
    raw = bytes(tensor.detach().cpu().contiguous().view(torch.uint8).reshape(-1).tolist())
    return hashlib.sha256(raw).hexdigest()


def parameter_fingerprint(model):
    digest = hashlib.sha256()
    for name, parameter in sorted(model.named_parameters()):
        digest.update(name.encode("utf-8"))
        digest.update(bytes(parameter.detach().cpu().contiguous().view(torch.uint8).reshape(-1).tolist()))
    return digest.hexdigest()


def _embedding_gradient_evidence(model):
    value_grad = model.token_embedding.weight.grad
    type_grad = model.context_type_embedding.weight.grad
    return {
        "shared_input_value_embedding_gradient_nonzero": bool(
            value_grad is not None and torch.count_nonzero(value_grad[40:42]).item()
        ),
        "shared_output_value_embedding_gradient_nonzero": bool(
            value_grad is not None and torch.count_nonzero(value_grad[20:22]).item()
        ),
        "task_type_embedding_gradient_nonzero": bool(
            type_grad is not None and torch.count_nonzero(type_grad[TASK_RECORD_CHANNEL_ID]).item()
        ),
        "evidence_type_embedding_gradient_nonzero": bool(
            type_grad is not None and torch.count_nonzero(type_grad[EVIDENCE_RECORD_CHANNEL_ID]).item()
        ),
    }


def train_one_seed(seed, heldout):
    torch.manual_seed(seed)
    random.seed(seed)
    config = NativeTransformerConfig(
        vocab_size=64, d_model=32, n_layers=1, n_heads=4, n_kv_heads=2,
        d_ff=64, max_seq_len=8, dropout=0.0, context_types=6, tie_embeddings=True,
    )
    model = build_model(config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.006, weight_decay=0.0)
    initial = {
        "parameters": parameter_fingerprint(model),
        "input_values": tensor_fingerprint(model.token_embedding.weight[40:42]),
        "output_values": tensor_fingerprint(model.token_embedding.weight[20:22]),
        "task_type": tensor_fingerprint(model.context_type_embedding.weight[TASK_RECORD_CHANNEL_ID]),
        "evidence_type": tensor_fingerprint(model.context_type_embedding.weight[EVIDENCE_RECORD_CHANNEL_ID]),
    }
    generator = torch.Generator().manual_seed(seed + 1)
    last_gradients, last_rows = {}, []
    for _ in range(STEPS):
        (x, labels, context_ids, context_types), last_rows = make_training_batch(heldout, generator)
        model.train()
        output = model(
            x, labels=labels, context_input_ids=context_ids, context_type_ids=context_types,
        )
        optimizer.zero_grad(set_to_none=True)
        output["loss"].backward()
        last_gradients = _embedding_gradient_evidence(model)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
    final = {
        "parameters": parameter_fingerprint(model),
        "input_values": tensor_fingerprint(model.token_embedding.weight[40:42]),
        "output_values": tensor_fingerprint(model.token_embedding.weight[20:22]),
        "task_type": tensor_fingerprint(model.context_type_embedding.weight[TASK_RECORD_CHANNEL_ID]),
        "evidence_type": tensor_fingerprint(model.context_type_embedding.weight[EVIDENCE_RECORD_CHANNEL_ID]),
    }
    permutation_counts = {
        f"{content}{channel}": {
            "0": sum(1 for c, h, p in last_rows if (c, h) == (content, channel) and p == 0),
            "1": sum(1 for c, h, p in last_rows if (c, h) == (content, channel) and p == 1),
        }
        for content, channel in split_factor_combinations(heldout)[0]
    }
    return model, {
        "seed": seed,
        "heldout_combination": list(heldout),
        "train_combinations": [list(pair) for pair in split_factor_combinations(heldout)[0]],
        "optimizer_steps": STEPS,
        "parameters_changed": initial["parameters"] != final["parameters"],
        "shared_input_value_embedding_changed": initial["input_values"] != final["input_values"],
        "shared_output_value_embedding_changed": initial["output_values"] != final["output_values"],
        "training_permutation_counts_per_pair": permutation_counts,
        "task_type_embedding_changed": initial["task_type"] != final["task_type"],
        "evidence_type_embedding_changed": initial["evidence_type"] != final["evidence_type"],
        "embedding_gradient_evidence": last_gradients,
        "token_embedding_and_lm_head_tied": (
            model.token_embedding.weight.data_ptr() == model.lm_head.weight.data_ptr()
        ),
    }


def slice_generated_tokens(generated, prompt_length):
    if generated.ndim != 2:
        raise ValueError("generated must be [batch, full_sequence]")
    if isinstance(prompt_length, bool) or not isinstance(prompt_length, int) or prompt_length < 0:
        raise ValueError("invalid prompt length")
    if generated.shape[1] < prompt_length:
        raise ValueError("generated shorter than prompt")
    return generated[:, prompt_length:]


def score_generated_sequence(tokens, content_bit, channel_bit):
    values = [int(value) for value in tokens]
    length_ok = len(values) == 2
    first = values[0] if values else None
    second = values[1] if len(values) > 1 else None
    first_valid = first in OUTPUT_VALUE_IDS
    second_valid = second in OUTPUT_VALUE_IDS
    first_correct = first_valid and first == OUTPUT_VALUE_IDS[content_bit]
    second_correct = second_valid and second == OUTPUT_VALUE_IDS[channel_bit]
    return {
        "length_ok": length_ok,
        "first_valid": first_valid,
        "second_valid": second_valid,
        "first_correct": first_correct,
        "second_correct": second_correct,
        "joint_correct": length_ok and first_correct and second_correct,
    }


def evaluate(model, combinations):
    model.eval()
    per_combo = {}
    totals = {
        key: 0 for key in (
            "content_correct", "channel_correct", "joint_correct", "format_correct",
            "content_total", "channel_total", "joint_total", "format_total",
            "invalid_output_count", "invalid_length_count",
            "invalid_first_token_count", "invalid_second_token_count",
        )
    }
    confusion = {"content": [[0, 0], [0, 0]], "channel": [[0, 0], [0, 0]]}
    generation_api_calls = 0
    with torch.no_grad():
        for content_bit, channel_bit in combinations:
            per_permutation = {}
            for permutation in (0, 1):
                prompt = torch.tensor([PROMPT], dtype=torch.long)
                ids, types = encode_context_records(content_bit, channel_bit, permutation)
                generated = model.generate(
                    prompt,
                    max_new_tokens=2,
                    context_input_ids=torch.tensor([ids], dtype=torch.long),
                    context_type_ids=torch.tensor([types], dtype=torch.long),
                )
                generation_api_calls += 1
                new_tokens = slice_generated_tokens(generated, len(PROMPT))
                tokens = new_tokens[0].tolist()
                scored = score_generated_sequence(tokens, content_bit, channel_bit)
                format_ok = scored["length_ok"] and scored["first_valid"] and scored["second_valid"]
                per_permutation[str(permutation)] = {
                    "content_accuracy": float(scored["first_correct"]),
                    "channel_accuracy": float(scored["second_correct"]),
                    "joint_accuracy": float(scored["joint_correct"]),
                    "format_accuracy": float(format_ok),
                    "evaluated_examples": 1,
                    "generated_token_count": len(tokens),
                    "generated_tokens": tokens,
                    "invalid_output_count": int(not format_ok),
                }
                for metric, correct in (
                    ("content", scored["first_correct"]),
                    ("channel", scored["second_correct"]),
                    ("joint", scored["joint_correct"]),
                    ("format", format_ok),
                ):
                    totals[f"{metric}_total"] += 1
                    totals[f"{metric}_correct"] += int(correct)
                totals["invalid_output_count"] += int(not format_ok)
                totals["invalid_length_count"] += int(not scored["length_ok"])
                totals["invalid_first_token_count"] += int(not scored["first_valid"])
                totals["invalid_second_token_count"] += int(not scored["second_valid"])
                if scored["first_valid"]:
                    confusion["content"][content_bit][OUTPUT_VALUE_IDS.index(tokens[0])] += 1
                if scored["second_valid"]:
                    confusion["channel"][channel_bit][OUTPUT_VALUE_IDS.index(tokens[1])] += 1
            per_combo[f"{content_bit}{channel_bit}"] = {
                "permutation": per_permutation,
                "permutation_count": 2,
                **{
                    f"{metric}_accuracy": sum(row[f"{metric}_accuracy"] for row in per_permutation.values()) / 2
                    for metric in ("content", "channel", "joint", "format")
                },
            }
    return {
        **{
            f"{metric}_accuracy": totals[f"{metric}_correct"] / max(totals[f"{metric}_total"], 1)
            for metric in ("content", "channel", "joint", "format")
        },
        "generation_api_calls": generation_api_calls,
        "evaluated_examples": totals["joint_total"],
        "invalid_output_count": totals["invalid_output_count"],
        "invalid_length_count": totals["invalid_length_count"],
        "invalid_first_token_count": totals["invalid_first_token_count"],
        "invalid_second_token_count": totals["invalid_second_token_count"],
        "content_confusion_rows_gold_cols_predicted": confusion["content"],
        "channel_confusion_rows_gold_cols_predicted": confusion["channel"],
        "per_combination": per_combo,
    }


def runtime_metadata():
    event_payload = {}
    event_path = os.environ.get("GITHUB_EVENT_PATH")
    if event_path and Path(event_path).is_file():
        try:
            event_payload = json.loads(Path(event_path).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            pass
    pull_request = event_payload.get("pull_request", {})
    return {
        "python_version": sys.version,
        "torch_version": str(torch.__version__),
        "platform": platform.platform(),
        "github_sha": os.environ.get("GITHUB_SHA"),
        "github_event_pull_request_head_sha": pull_request.get("head", {}).get("sha"),
        "github_event_pull_request_base_sha": pull_request.get("base", {}).get("sha"),
        "github_run_id": os.environ.get("GITHUB_RUN_ID"),
        "github_ref": os.environ.get("GITHUB_REF"),
    }


def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    if hasattr(torch.backends, "mkldnn"):
        torch.backends.mkldnn.deterministic = True
        torch.backends.mkldnn.enabled = False
    results = []
    for seed, heldout in zip(SEEDS, HELDOUT_BY_SEED):
        model, diagnostics = train_one_seed(seed, heldout)
        train_pairs, heldout_pairs = split_factor_combinations(heldout)
        results.append({
            "seed": seed,
            "heldout_combination": list(heldout),
            "training_diagnostics": diagnostics,
            "seen_combination_generation_evaluation": evaluate(model, train_pairs),
            "heldout_combination_generation_evaluation": evaluate(model, heldout_pairs),
        })
    heldout_content = [row["heldout_combination_generation_evaluation"]["content_accuracy"] for row in results]
    heldout_channel = [row["heldout_combination_generation_evaluation"]["channel_accuracy"] for row in results]
    heldout_joint = [row["heldout_combination_generation_evaluation"]["joint_accuracy"] for row in results]
    seen = [row["seen_combination_generation_evaluation"] for row in results]
    diagnostics = [row["training_diagnostics"] for row in results]
    gates = {
        "train_heldout_combinations_disjoint": all(
            set(split_factor_combinations(tuple(row["heldout_combination"]))[0]).isdisjoint(
                {tuple(row["heldout_combination"])}
            ) for row in results
        ),
        "both_permutations_trained_for_every_seen_pair": all(
            all(counts == {"0": 5, "1": 5} for counts in diag["training_permutation_counts_per_pair"].values())
            for diag in diagnostics
        ),
        "both_permutations_evaluated_for_every_pair": all(
            all(item["permutation_count"] == 2
                for evaluation in (row["seen_combination_generation_evaluation"],
                                   row["heldout_combination_generation_evaluation"])
                for item in evaluation["per_combination"].values())
            for row in results
        ),
        "shared_input_value_ids_across_fields": True,
        "shared_output_value_ids_across_fields": True,
        "heldout_content_component_generalizes": min(heldout_content) >= MIN_ACCURACY,
        "heldout_channel_component_generalizes": min(heldout_channel) >= MIN_ACCURACY,
        "heldout_joint_composition_generalizes": min(heldout_joint) >= MIN_ACCURACY,
        "seen_combinations_are_learned": min(
            value for row in seen for value in (
                row["content_accuracy"], row["channel_accuracy"], row["joint_accuracy"]
            )
        ) >= MIN_ACCURACY,
        "parameters_updated_every_seed": all(diag["parameters_changed"] for diag in diagnostics),
        "shared_input_output_value_and_both_type_embeddings_updated": all(
            diag[key]
            for diag in diagnostics
            for key in (
                "shared_input_value_embedding_changed", "shared_output_value_embedding_changed",
                "task_type_embedding_changed", "evidence_type_embedding_changed",
            )
        ),
        "shared_input_output_value_and_both_type_embeddings_receive_gradients": all(
            all(diag["embedding_gradient_evidence"].values()) for diag in diagnostics
        ),
        "no_invalid_outputs": all(
            row["heldout_combination_generation_evaluation"]["invalid_output_count"] == 0
            for row in results
        ),
    }
    failed = [key for key, passed in gates.items() if not passed]
    result = {
        "schema_version": "adgi-heldout-joint-shared-values-v2",
        "experiment": "five_seed_permutation_balanced_shared_value_joint_autoregressive_generation",
        "runtime": runtime_metadata(),
        "seeds": list(SEEDS),
        "heldout_combination_by_seed": [list(pair) for pair in HELDOUT_BY_SEED],
        "training_steps_per_seed": STEPS,
        "repeats_per_seen_factor_pair": REPEATS_PER_PAIR,
        "acceptance_threshold": MIN_ACCURACY,
        "input_shared_value_token_ids": list(INPUT_VALUE_IDS),
        "output_shared_value_token_ids": list(OUTPUT_VALUE_IDS),
        "type_ids": {"task": TASK_RECORD_CHANNEL_ID, "evidence": EVIDENCE_RECORD_CHANNEL_ID},
        "per_seed": results,
        "aggregate": {
            "heldout_content_accuracy_mean": sum(heldout_content) / len(heldout_content),
            "heldout_content_accuracy_min": min(heldout_content),
            "heldout_channel_accuracy_mean": sum(heldout_channel) / len(heldout_channel),
            "heldout_channel_accuracy_min": min(heldout_channel),
            "heldout_joint_accuracy_mean": sum(heldout_joint) / len(heldout_joint),
            "heldout_joint_accuracy_min": min(heldout_joint),
            "seen_joint_accuracy_mean": sum(row["joint_accuracy"] for row in seen) / len(seen),
        },
        "acceptance_gates": gates,
        "failed_acceptance_gates": failed,
        "mechanism_acceptance": not failed,
        "interpretation": (
            "Synthetic typed-record permutation and held-out joint-generation experiment only; "
            "not evidence of natural-language understanding."
        ),
    }
    output_path = Path("artifacts/context_heldout_composition_experiment.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print("SCIENTIFIC_ACCEPTANCE=" + ("ACCEPTED" if not failed else "NOT_ACCEPTED"))
    if failed:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
