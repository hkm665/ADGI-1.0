"""Held-out two-factor composition generalization experiment.

Each prediction is queried independently. Training excludes one joint factor
combination while retaining every individual factor value in the training set.
Synthetic mechanism evidence only; not a natural-language benchmark.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import random
import statistics
import sys
from pathlib import Path

import torch

from adgi.native_transformer import NativeTransformerConfig, build_model

SEEDS = (1729, 2718, 31415, 42424, 65537)
COMBINATIONS = ((0, 0), (0, 1), (1, 0), (1, 1))
HELDOUT_BY_SEED = tuple(COMBINATIONS[index % len(COMBINATIONS)] for index in range(len(SEEDS)))
STEPS = 1200
REPEATS_PER_PAIR_TASK = 5
EVAL_REPEATS = 256
CONTENT_CONTEXT_IDS = (40, 41)
CHANNEL_CONTEXT_IDS = (0, 3)
CONTENT_TARGET_IDS = (20, 21)
CHANNEL_TARGET_IDS = (22, 23)
CONTENT_QUERY_ID = 10
CHANNEL_QUERY_ID = 11


def split_factor_combinations(heldout):
    heldout = tuple(heldout)
    if heldout not in COMBINATIONS:
        raise ValueError("heldout must be one of the four binary factor combinations")
    train = tuple(pair for pair in COMBINATIONS if pair != heldout)
    train_content_values = {pair[0] for pair in train}
    train_channel_values = {pair[1] for pair in train}
    if train_content_values != {0, 1} or train_channel_values != {0, 1}:
        raise ValueError("held-out split must retain both values of each factor in training")
    if set(train) & {heldout}:
        raise AssertionError("train and held-out combinations overlap")
    return train, (heldout,)


def make_training_batch(heldout, generator):
    train_pairs, heldout_pairs = split_factor_combinations(heldout)
    rows = []
    for content_bit, channel_bit in train_pairs:
        for task in ("content", "channel"):
            rows.extend([(content_bit, channel_bit, task)] * REPEATS_PER_PAIR_TASK)
    order = torch.randperm(len(rows), generator=generator).tolist()
    rows = [rows[index] for index in order]
    return encode_rows(rows)


def encode_rows(rows):
    x, labels, context_ids, context_types, tasks = [], [], [], [], []
    for content_bit, channel_bit, task in rows:
        query = CONTENT_QUERY_ID if task == "content" else CHANNEL_QUERY_ID
        target = (CONTENT_TARGET_IDS[content_bit] if task == "content"
                  else CHANNEL_TARGET_IDS[channel_bit])
        x.append([1, query, 2])
        labels.append([-100, -100, target])
        context_ids.append([CONTENT_CONTEXT_IDS[content_bit]])
        context_types.append([CHANNEL_CONTEXT_IDS[channel_bit]])
        tasks.append(task)
    return (
        torch.tensor(x, dtype=torch.long),
        torch.tensor(labels, dtype=torch.long),
        torch.tensor(context_ids, dtype=torch.long),
        torch.tensor(context_types, dtype=torch.long),
        tasks,
    )


def tensor_fingerprint(tensor):
    raw = bytes(
        tensor.detach().cpu().contiguous().view(torch.uint8).reshape(-1).tolist()
    )
    return hashlib.sha256(raw).hexdigest()


def parameter_fingerprint(model):
    digest = hashlib.sha256()
    for name, parameter in sorted(model.named_parameters()):
        digest.update(name.encode("utf-8"))
        digest.update(bytes(
            parameter.detach().cpu().contiguous().view(torch.uint8).reshape(-1).tolist()
        ))
    return digest.hexdigest()


def train_one_seed(seed, heldout):
    torch.manual_seed(seed)
    random.seed(seed)
    config = NativeTransformerConfig(
        vocab_size=64, d_model=32, n_layers=1, n_heads=4,
        n_kv_heads=2, d_ff=64, max_seq_len=8, dropout=0.0,
    )
    model = build_model(config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.006, weight_decay=0.0)
    initial_fingerprint = parameter_fingerprint(model)
    initial_content_embedding = tensor_fingerprint(model.token_embedding.weight[40:42])
    initial_channel_embedding = tensor_fingerprint(
        model.context_type_embedding.weight[[0, 3]]
    )
    generator = torch.Generator().manual_seed(seed + 1)
    for _ in range(STEPS):
        x, labels, context_ids, context_types, _ = make_training_batch(heldout, generator)
        model.train()
        output = model(
            x, labels=labels,
            context_input_ids=context_ids,
            context_type_ids=context_types,
        )
        optimizer.zero_grad(set_to_none=True)
        output["loss"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
    final_fingerprint = parameter_fingerprint(model)
    final_content_embedding = tensor_fingerprint(model.token_embedding.weight[40:42])
    final_channel_embedding = tensor_fingerprint(
        model.context_type_embedding.weight[[0, 3]]
    )
    return model, {
        "initial_parameter_sha256": initial_fingerprint,
        "final_parameter_sha256": final_fingerprint,
        "parameters_changed": initial_fingerprint != final_fingerprint,
        "content_context_embedding_changed": initial_content_embedding != final_content_embedding,
        "channel_context_embedding_changed": initial_channel_embedding != final_channel_embedding,
        "optimizer_steps": STEPS,
        "seed": seed,
        "heldout_combination": list(heldout),
        "train_combinations": [list(pair) for pair in split_factor_combinations(heldout)[0]],
    }


def select_target_prediction_logits(logits, *, context_length, target_position):
    """Select the causal predictor for a target in the text portion.

    NativeTransformer prepends cognitive context to the text input, and shifts
    labels left by one. Therefore the predictor index in combined logits is
    context_length + target_position - 1.
    """
    if logits.ndim != 3:
        raise ValueError("logits must be [batch, sequence, vocab]")
    if context_length < 0 or target_position < 1:
        raise ValueError("context_length must be >=0 and target_position must be >=1")
    predictor_position = context_length + target_position - 1
    if predictor_position >= logits.shape[1] - 1:
        raise ValueError("target position has no causal predictor in logits")
    return logits[:, predictor_position, :]


def evaluate(model, combinations, seed):
    rows = []
    pair_groups = []
    for content_bit, channel_bit in combinations:
        for _ in range(EVAL_REPEATS):
            content_index = len(rows)
            rows.append((content_bit, channel_bit, "content"))
            channel_index = len(rows)
            rows.append((content_bit, channel_bit, "channel"))
            pair_groups.append((content_bit, channel_bit, content_index, channel_index))
    x, labels, context_ids, context_types, tasks = encode_rows(rows)
    model.eval()
    with torch.no_grad():
        output = model(
            x, labels=labels,
            context_input_ids=context_ids,
            context_type_ids=context_types,
        )
        predictions = select_target_prediction_logits(
            output["logits"], context_length=context_ids.shape[1], target_position=2,
        ).argmax(dim=-1)
    content_correct = channel_correct = content_total = channel_total = 0
    confusion = {"content": [[0, 0], [0, 0]], "channel": [[0, 0], [0, 0]]}
    correct_flags = []
    per_combo = {}
    for index, (content_bit, channel_bit, task) in enumerate(rows):
        if task == "content":
            gold_bit = content_bit
            predicted_bit = int(predictions[index].item()) - CONTENT_TARGET_IDS[0]
            valid = predicted_bit in (0, 1)
            content_total += 1
            content_correct += int(valid and predicted_bit == gold_bit)
            if valid:
                confusion["content"][gold_bit][predicted_bit] += 1
        else:
            gold_bit = channel_bit
            predicted_bit = int(predictions[index].item()) - CHANNEL_TARGET_IDS[0]
            valid = predicted_bit in (0, 1)
            channel_total += 1
            channel_correct += int(valid and predicted_bit == gold_bit)
            if valid:
                confusion["channel"][gold_bit][predicted_bit] += 1
        correct = bool(valid and predicted_bit == gold_bit)
        correct_flags.append(correct)
        key = f"{content_bit}{channel_bit}"
        slot = per_combo.setdefault(key, {
            "content_correct": 0, "content_total": 0,
            "channel_correct": 0, "channel_total": 0,
            "joint_correct": 0, "joint_total": 0,
        })
        if task == "content":
            slot["content_total"] += 1
            slot["content_correct"] += int(correct)
        else:
            slot["channel_total"] += 1
            slot["channel_correct"] += int(correct)
    for content_bit, channel_bit, content_index, channel_index in pair_groups:
        slot = per_combo[f"{content_bit}{channel_bit}"]
        slot["joint_total"] += 1
        slot["joint_correct"] += int(
            correct_flags[content_index] and correct_flags[channel_index]
        )
    for slot in per_combo.values():
        slot["content_accuracy"] = slot["content_correct"] / max(slot["content_total"], 1)
        slot["channel_accuracy"] = slot["channel_correct"] / max(slot["channel_total"], 1)
        slot["joint_accuracy"] = slot["joint_correct"] / max(slot["joint_total"], 1)
    joint_correct = sum(
        correct_flags[content_index] and correct_flags[channel_index]
        for _, _, content_index, channel_index in pair_groups
    )
    return {
        "content_accuracy": content_correct / content_total,
        "channel_accuracy": channel_correct / channel_total,
        "joint_accuracy": joint_correct / len(pair_groups),
        "content_confusion_rows_gold_cols_predicted": confusion["content"],
        "channel_confusion_rows_gold_cols_predicted": confusion["channel"],
        "invalid_content_prediction_count": content_total - sum(sum(row) for row in confusion["content"]),
        "invalid_channel_prediction_count": channel_total - sum(sum(row) for row in confusion["channel"]),
        "per_combination": per_combo,
    }

def runtime_metadata():
    event_payload = {}
    event_path = os.environ.get("GITHUB_EVENT_PATH")
    if event_path and Path(event_path).is_file():
        try:
            event_payload = json.loads(Path(event_path).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            event_payload = {}
    pull_request = event_payload.get("pull_request", {})
    return {
        "python_version": sys.version,
        "torch_version": str(torch.__version__),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
        "torch_num_threads": torch.get_num_threads(),
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "github_sha": os.environ.get("GITHUB_SHA"),
        "github_event_pull_request_head_sha": pull_request.get("head", {}).get("sha"),
        "github_event_pull_request_base_sha": pull_request.get("base", {}).get("sha"),
        "github_event_pull_request_merge_sha": pull_request.get("merge_commit_sha"),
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
        train_pairs, heldout_pairs = split_factor_combinations(heldout)
        model, training = train_one_seed(seed, heldout)
        train_eval = evaluate(model, train_pairs, seed + 101)
        heldout_eval = evaluate(model, heldout_pairs, seed + 202)
        results.append({
            "seed": seed,
            "heldout_combination": list(heldout),
            "train_factor_combinations": [list(pair) for pair in train_pairs],
            "heldout_factor_combinations": [list(pair) for pair in heldout_pairs],
            "training_factor_values": {
                "content": sorted({pair[0] for pair in train_pairs}),
                "channel": sorted({pair[1] for pair in train_pairs}),
            },
            "training_diagnostics": training,
            "seen_combination_evaluation": train_eval,
            "heldout_combination_evaluation": heldout_eval,
        })
    heldout_content = [row["heldout_combination_evaluation"]["content_accuracy"] for row in results]
    heldout_channel = [row["heldout_combination_evaluation"]["channel_accuracy"] for row in results]
    heldout_joint = [row["heldout_combination_evaluation"]["joint_accuracy"] for row in results]
    seen_content = [row["seen_combination_evaluation"]["content_accuracy"] for row in results]
    seen_channel = [row["seen_combination_evaluation"]["channel_accuracy"] for row in results]
    seen_joint = [row["seen_combination_evaluation"]["joint_accuracy"] for row in results]
    gates = {
        "train_heldout_combinations_disjoint": all(
            not set(map(tuple, row["train_factor_combinations"])).intersection(
                set(map(tuple, row["heldout_factor_combinations"]))
            )
            for row in results
        ),
        "each_factor_value_seen_during_training": all(
            row["training_factor_values"] == {"content": [0, 1], "channel": [0, 1]}
            for row in results
        ),
        "heldout_content_component_generalizes": min(heldout_content) >= 0.95,
        "heldout_channel_component_generalizes": min(heldout_channel) >= 0.95,
        "heldout_joint_composition_generalizes": min(heldout_joint) >= 0.95,
        "seen_combinations_are_learned": min(seen_content + seen_channel + seen_joint) >= 0.95,
        "parameters_updated_for_every_seed": all(
            row["training_diagnostics"]["parameters_changed"] for row in results
        ),
        "both_factor_embedding_tables_updated_for_every_seed": all(
            row["training_diagnostics"]["content_context_embedding_changed"]
            and row["training_diagnostics"]["channel_context_embedding_changed"]
            for row in results
        ),
        "all_four_combinations_held_out_across_seeds": set(HELDOUT_BY_SEED) == set(COMBINATIONS),
    }
    aggregate = {
        "heldout_content_accuracy_mean": statistics.mean(heldout_content),
        "heldout_content_accuracy_min": min(heldout_content),
        "heldout_channel_accuracy_mean": statistics.mean(heldout_channel),
        "heldout_channel_accuracy_min": min(heldout_channel),
        "heldout_joint_accuracy_mean": statistics.mean(heldout_joint),
        "heldout_joint_accuracy_min": min(heldout_joint),
        "seen_content_accuracy_mean": statistics.mean(seen_content),
        "seen_channel_accuracy_mean": statistics.mean(seen_channel),
        "seen_joint_accuracy_mean": statistics.mean(seen_joint),
    }
    accepted = all(gates.values())
    result = {
        "environment": runtime_metadata(),
        "schema_version": "adgi-heldout-factor-composition-v1",
        "experiment": "five_seed_independent_query_heldout_two_factor_composition",
        "seeds": list(SEEDS),
        "heldout_combination_by_seed": [list(pair) for pair in HELDOUT_BY_SEED],
        "training_steps_per_seed": STEPS,
        "repeats_per_factor_pair_and_task": REPEATS_PER_PAIR_TASK,
        "evaluation_repeats_per_factor_pair_and_task": EVAL_REPEATS,
        "task_design": {
            "content_query_id": CONTENT_QUERY_ID,
            "channel_query_id": CHANNEL_QUERY_ID,
            "content_targets": list(CONTENT_TARGET_IDS),
            "channel_targets": list(CHANNEL_TARGET_IDS),
            "independent_supervision": True,
            "teacher_forcing_between_outputs": False,
            "description": "Each example asks for exactly one factor output; the other factor's gold output is never provided as input.",
        },
        "per_seed": results,
        "aggregate": aggregate,
        "acceptance_gates": gates,
        "failed_acceptance_gates": [name for name, passed in gates.items() if not passed],
        "mechanism_acceptance": accepted,
        "interpretation": (
            "Synthetic held-out joint-factor generalization test. Each seed excludes one "
            "factor pair from all training batches; each individual factor value remains "
            "represented in training. Content and channel are queried and supervised "
            "independently. This is not a natural-language understanding benchmark."
        ),
    }
    path = Path("artifacts/context_heldout_composition_experiment.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print("SCIENTIFIC_ACCEPTANCE=" + ("ACCEPTED" if accepted else "NOT_ACCEPTED"))
    if not accepted:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
