"""Held-out two-factor *joint autoregressive generation* experiment.

Each example carries two typed context records (task/evidence channels) and one fixed query. The model
is trained to emit [content_output, channel_output] in one causal sequence.
Evaluation calls the real generate() path once per example; no gold output is
fed during evaluation. Synthetic mechanism evidence only.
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
from adgi.cognitive_context import CHANNELS

SEEDS = (1729, 2718, 31415, 42424, 65537)
COMBINATIONS = ((0, 0), (0, 1), (1, 0), (1, 1))
HELDOUT_BY_SEED = tuple(COMBINATIONS[index % len(COMBINATIONS)] for index in range(len(SEEDS)))
STEPS = 1200
REPEATS_PER_PAIR = 10
EVAL_REPEATS = 256
CONTENT_CONTEXT_IDS = (40, 41)
CHANNEL_CONTEXT_IDS = (42, 43)
CONTENT_TARGET_IDS = (20, 21)
CHANNEL_TARGET_IDS = (22, 23)
TASK_RECORD_CHANNEL_ID = CHANNELS["task"]
EVIDENCE_RECORD_CHANNEL_ID = CHANNELS["evidence"]
QUERY_ID = 10
BOS_ID = 1
SEP_ID = 12
PROMPT = (BOS_ID, QUERY_ID, SEP_ID)
MIN_ACCURACY = 0.95


def split_factor_combinations(heldout):
    heldout = tuple(heldout)
    if heldout not in COMBINATIONS:
        raise ValueError("heldout must be one of the four binary factor combinations")
    train = tuple(pair for pair in COMBINATIONS if pair != heldout)
    if {pair[0] for pair in train} != {0, 1} or {pair[1] for pair in train} != {0, 1}:
        raise ValueError("training split must retain both values of each factor")
    if set(train).intersection({heldout}):
        raise AssertionError("train and held-out combinations overlap")
    return train, (heldout,)


def encode_rows(rows):
    """Encode one query, two typed context records, and a two-token target."""
    x, labels, context_ids, context_types = [], [], [], []
    for content_bit, channel_bit in rows:
        first = CONTENT_TARGET_IDS[content_bit]
        second = CHANNEL_TARGET_IDS[channel_bit]
        # Standard causal-LM teacher forcing: the input contains the full
        # target suffix, while shifted labels make SEP predict the first target
        # and the first target position predict the second target.
        x.append([BOS_ID, QUERY_ID, SEP_ID, first, second])
        labels.append([-100, -100, -100, first, second])
        context_ids.append([
            CONTENT_CONTEXT_IDS[content_bit],
            CHANNEL_CONTEXT_IDS[channel_bit],
        ])
        context_types.append([TASK_RECORD_CHANNEL_ID, EVIDENCE_RECORD_CHANNEL_ID])
    return tuple(torch.tensor(value, dtype=torch.long) for value in (x, labels, context_ids, context_types))


def make_training_batch(heldout, generator):
    train_pairs, _ = split_factor_combinations(heldout)
    rows = [pair for pair in train_pairs for _ in range(REPEATS_PER_PAIR)]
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
    grad = model.token_embedding.weight.grad
    type_grad = model.context_type_embedding.weight.grad
    if grad is None or type_grad is None:
        return {
            "content_value_embedding_gradient_nonzero": False,
            "channel_value_embedding_gradient_nonzero": False,
            "task_channel_gradient_nonzero": False,
            "evidence_channel_gradient_nonzero": False,
        }
    return {
        "content_value_embedding_gradient_nonzero": bool(torch.count_nonzero(grad[40:42]).item()),
        "channel_value_embedding_gradient_nonzero": bool(torch.count_nonzero(grad[42:44]).item()),
        "task_channel_gradient_nonzero": bool(torch.count_nonzero(type_grad[TASK_RECORD_CHANNEL_ID]).item()),
        "evidence_channel_gradient_nonzero": bool(torch.count_nonzero(type_grad[EVIDENCE_RECORD_CHANNEL_ID]).item()),
    }


def train_one_seed(seed, heldout):
    torch.manual_seed(seed)
    random.seed(seed)
    config = NativeTransformerConfig(
        vocab_size=64, d_model=32, n_layers=1, n_heads=4,
        n_kv_heads=2, d_ff=64, max_seq_len=8, dropout=0.0,
        context_types=6, tie_embeddings=True,
    )
    model = build_model(config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.006, weight_decay=0.0)
    initial = {
        "parameters": parameter_fingerprint(model),
        "content_values": tensor_fingerprint(model.token_embedding.weight[40:42]),
        "channel_values": tensor_fingerprint(model.token_embedding.weight[42:44]),
        "content_type": tensor_fingerprint(model.context_type_embedding.weight[TASK_RECORD_CHANNEL_ID]),
        "channel_type": tensor_fingerprint(model.context_type_embedding.weight[EVIDENCE_RECORD_CHANNEL_ID]),
    }
    generator = torch.Generator().manual_seed(seed + 1)
    last_gradients = {}
    for _ in range(STEPS):
        (x, labels, context_ids, context_types), _ = make_training_batch(heldout, generator)
        model.train()
        output = model(
            x, labels=labels,
            context_input_ids=context_ids,
            context_type_ids=context_types,
        )
        optimizer.zero_grad(set_to_none=True)
        output["loss"].backward()
        last_gradients = _embedding_gradient_evidence(model)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
    final = {
        "parameters": parameter_fingerprint(model),
        "content_values": tensor_fingerprint(model.token_embedding.weight[40:42]),
        "channel_values": tensor_fingerprint(model.token_embedding.weight[42:44]),
        "content_type": tensor_fingerprint(model.context_type_embedding.weight[TASK_RECORD_CHANNEL_ID]),
        "channel_type": tensor_fingerprint(model.context_type_embedding.weight[EVIDENCE_RECORD_CHANNEL_ID]),
    }
    changes = {name: initial[name] != final[name] for name in initial}
    return model, {
        "seed": seed,
        "heldout_combination": list(heldout),
        "train_combinations": [list(pair) for pair in split_factor_combinations(heldout)[0]],
        "optimizer_steps": STEPS,
        "initial_parameter_sha256": initial["parameters"],
        "final_parameter_sha256": final["parameters"],
        "parameters_changed": changes["parameters"],
        "content_value_embedding_changed": changes["content_values"],
        "channel_value_embedding_changed": changes["channel_values"],
        "task_channel_embedding_changed": changes["content_type"],
        "evidence_channel_embedding_changed": changes["channel_type"],
        "embedding_gradient_evidence": last_gradients,
        "token_embedding_and_lm_head_tied": model.token_embedding.weight.data_ptr() == model.lm_head.weight.data_ptr(),
    }


def slice_generated_tokens(generated, prompt_length):
    if generated.ndim != 2:
        raise ValueError("generated must be [batch, full_sequence]")
    if isinstance(prompt_length, bool) or not isinstance(prompt_length, int) or prompt_length < 0:
        raise ValueError("prompt_length must be a non-negative integer")
    if generated.shape[1] < prompt_length:
        raise ValueError("generated sequence is shorter than its prompt")
    return generated[:, prompt_length:]


def score_generated_sequence(tokens, content_bit, channel_bit):
    """Score the two positions from one generated sequence, never two queries."""
    values = [int(value) for value in tokens]
    length_ok = len(values) == 2
    first = values[0] if values else None
    second = values[1] if len(values) > 1 else None
    first_valid = first in CONTENT_TARGET_IDS
    second_valid = second in CHANNEL_TARGET_IDS
    first_correct = first_valid and first == CONTENT_TARGET_IDS[content_bit]
    second_correct = second_valid and second == CHANNEL_TARGET_IDS[channel_bit]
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
    totals = {
        "content_correct": 0, "content_total": 0,
        "channel_correct": 0, "channel_total": 0,
        "joint_correct": 0, "joint_total": 0,
        "format_correct": 0, "format_total": 0, "invalid_output_count": 0,
        "invalid_first_token_count": 0, "invalid_second_token_count": 0,
        "invalid_length_count": 0,
    }
    confusion = {"content": [[0, 0], [0, 0]], "channel": [[0, 0], [0, 0]]}
    per_combo = {}
    generation_api_calls = 0
    with torch.no_grad():
        for content_bit, channel_bit in combinations:
            slot = per_combo.setdefault(f"{content_bit}{channel_bit}", {
                "content_correct": 0, "content_total": 0,
                "channel_correct": 0, "channel_total": 0,
                "joint_correct": 0, "joint_total": 0,
                "format_correct": 0, "format_total": 0, "invalid_output_count": 0,
                "invalid_first_token_count": 0, "invalid_second_token_count": 0,
                "invalid_length_count": 0,
            })
            # Batch independent examples for throughput, but every row follows
            # the same real two-step autoregressive generate() path.
            prompt = torch.tensor([PROMPT] * EVAL_REPEATS, dtype=torch.long)
            context_ids = torch.tensor([[
                CONTENT_CONTEXT_IDS[content_bit], CHANNEL_CONTEXT_IDS[channel_bit],
            ]] * EVAL_REPEATS, dtype=torch.long)
            context_types = torch.tensor([[
                TASK_RECORD_CHANNEL_ID, EVIDENCE_RECORD_CHANNEL_ID,
            ]] * EVAL_REPEATS, dtype=torch.long)
            generated = model.generate(
                prompt, max_new_tokens=2,
                context_input_ids=context_ids,
                context_type_ids=context_types,
            )
            generation_api_calls += 1
            new_tokens = slice_generated_tokens(generated, prompt.shape[1])
            length_ok = new_tokens.shape[1] == 2
            for row_index in range(EVAL_REPEATS):
                scored = score_generated_sequence(
                    new_tokens[row_index].tolist(), content_bit, channel_bit,
                )
                first = int(new_tokens[row_index, 0].item()) if new_tokens.shape[1] >= 1 else None
                second = int(new_tokens[row_index, 1].item()) if new_tokens.shape[1] >= 2 else None
                first_valid = scored["first_valid"]
                second_valid = scored["second_valid"]
                first_ok = scored["first_correct"]
                second_ok = scored["second_correct"]
                joint_ok = length_ok and scored["joint_correct"]
                format_ok = length_ok and first_valid and second_valid
                invalid_output = not format_ok

                totals["content_total"] += 1
                totals["channel_total"] += 1
                totals["joint_total"] += 1
                totals["format_total"] += 1
                totals["format_correct"] += int(format_ok)
                totals["invalid_output_count"] += int(invalid_output)
                slot["format_total"] += 1
                slot["format_correct"] += int(format_ok)
                slot["invalid_output_count"] += int(invalid_output)
                slot["content_total"] += 1
                slot["channel_total"] += 1
                slot["joint_total"] += 1
                if not length_ok:
                    totals["invalid_length_count"] += 1
                    slot["invalid_length_count"] += 1
                if not first_valid:
                    totals["invalid_first_token_count"] += 1
                    slot["invalid_first_token_count"] += 1
                else:
                    predicted = CONTENT_TARGET_IDS.index(first)
                    confusion["content"][content_bit][predicted] += 1
                if not second_valid:
                    totals["invalid_second_token_count"] += 1
                    slot["invalid_second_token_count"] += 1
                else:
                    predicted = CHANNEL_TARGET_IDS.index(second)
                    confusion["channel"][channel_bit][predicted] += 1
                totals["content_correct"] += int(first_ok)
                totals["channel_correct"] += int(second_ok)
                totals["joint_correct"] += int(joint_ok)
                slot["content_correct"] += int(first_ok)
                slot["channel_correct"] += int(second_ok)
                slot["joint_correct"] += int(joint_ok)

    for slot in per_combo.values():
        for metric in ("content", "channel", "joint", "format"):
            slot[f"{metric}_accuracy"] = slot[f"{metric}_correct"] / max(slot[f"{metric}_total"], 1)
    return {
        "content_accuracy": totals["content_correct"] / max(totals["content_total"], 1),
        "channel_accuracy": totals["channel_correct"] / max(totals["channel_total"], 1),
        "joint_accuracy": totals["joint_correct"] / max(totals["joint_total"], 1),
        "format_accuracy": totals["format_correct"] / max(totals["format_total"], 1),
        "generated_token_count_per_example": 2,
        "prompt_token_count": len(PROMPT),
        "generation_api_calls": generation_api_calls,
        "evaluated_examples": totals["joint_total"],
        "invalid_first_token_count": totals["invalid_first_token_count"],
        "invalid_second_token_count": totals["invalid_second_token_count"],
        "invalid_length_count": totals["invalid_length_count"],
        "invalid_output_count": totals["invalid_output_count"],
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
        seen_eval = evaluate(model, train_pairs)
        heldout_eval = evaluate(model, heldout_pairs)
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
            "seen_combination_generation_evaluation": seen_eval,
            "heldout_combination_generation_evaluation": heldout_eval,
        })
    heldout_content = [row["heldout_combination_generation_evaluation"]["content_accuracy"] for row in results]
    heldout_channel = [row["heldout_combination_generation_evaluation"]["channel_accuracy"] for row in results]
    heldout_joint = [row["heldout_combination_generation_evaluation"]["joint_accuracy"] for row in results]
    seen_content = [row["seen_combination_generation_evaluation"]["content_accuracy"] for row in results]
    seen_channel = [row["seen_combination_generation_evaluation"]["channel_accuracy"] for row in results]
    seen_joint = [row["seen_combination_generation_evaluation"]["joint_accuracy"] for row in results]
    all_embedding_changes = all(
        row["training_diagnostics"][key]
        for row in results
        for key in (
            "content_value_embedding_changed", "channel_value_embedding_changed",
            "task_channel_embedding_changed", "evidence_channel_embedding_changed",
        )
    )
    all_gradient_paths = all(
        all(row["training_diagnostics"]["embedding_gradient_evidence"].values())
        for row in results
    )
    gates = {
        "train_heldout_combinations_disjoint": all(
            set(map(tuple, row["train_factor_combinations"])).isdisjoint(
                set(map(tuple, row["heldout_factor_combinations"]))
            ) for row in results
        ),
        "each_factor_value_seen_during_training": all(
            row["training_factor_values"] == {"content": [0, 1], "channel": [0, 1]}
            for row in results
        ),
        "single_query_and_two_typed_context_records": True,
        "one_autoregressive_generation_path_for_both_outputs": True,
        "heldout_content_component_generalizes": min(heldout_content) >= MIN_ACCURACY,
        "heldout_channel_component_generalizes": min(heldout_channel) >= MIN_ACCURACY,
        "heldout_joint_composition_generalizes": min(heldout_joint) >= MIN_ACCURACY,
        "seen_combinations_are_learned": min(seen_content + seen_channel + seen_joint) >= MIN_ACCURACY,
        "parameters_updated_for_every_seed": all(row["training_diagnostics"]["parameters_changed"] for row in results),
        "all_value_and_cognitive_channel_embeddings_updated": all_embedding_changes,
        "all_value_and_cognitive_channel_embeddings_receive_gradients": all_gradient_paths,
        "all_four_combinations_held_out_across_seeds": set(HELDOUT_BY_SEED) == set(COMBINATIONS),
        "invalid_outputs_absent_on_seen_and_heldout": all(
            row[phase]["invalid_output_count"] == 0
            for row in results
            for phase in ("seen_combination_generation_evaluation", "heldout_combination_generation_evaluation")
        ),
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
        "schema_version": "adgi-heldout-joint-autoregressive-v2",
        "experiment": "five_seed_single_query_two_typed_records_two_token_autoregressive_generation",
        "seeds": list(SEEDS),
        "heldout_combination_by_seed": [list(pair) for pair in HELDOUT_BY_SEED],
        "training_steps_per_seed": STEPS,
        "repeats_per_seen_factor_pair": REPEATS_PER_PAIR,
        "evaluation_repeats_per_factor_pair": EVAL_REPEATS,
        "acceptance_threshold": MIN_ACCURACY,
        "task_design": {
            "prompt_token_ids": list(PROMPT),
            "separator_token_id": SEP_ID,
            "context_value_token_ids": {
                "content": list(CONTENT_CONTEXT_IDS),
                "channel": list(CHANNEL_CONTEXT_IDS),
            },
            "context_cognitive_channel_ids": {
                "content_value_record_uses_task_channel": TASK_RECORD_CHANNEL_ID,
                "channel_value_record_uses_evidence_channel": EVIDENCE_RECORD_CHANNEL_ID,
            },
            "output_token_ids": {
                "content_first": list(CONTENT_TARGET_IDS),
                "channel_second": list(CHANNEL_TARGET_IDS),
            },
            "training_input_suffix": "full two-token target suffix is teacher-forced; causal shift predicts first from separator and second from first target",
            "training_labels": "[-100, -100, -100, content_target, channel_target]",
            "evaluation": "one batched generate(max_new_tokens=2) call per factor pair; each row is an example and the returned prompt prefix is sliced by prompt length",
            "gold_output_in_evaluation_input": False,
            "joint_metric": "both positions correct in the same actual generated two-token sequence",
            "token_embedding_and_lm_head_tied": True,
            "cognitive_channel_mapping": {"task": TASK_RECORD_CHANNEL_ID, "evidence": EVIDENCE_RECORD_CHANNEL_ID},
        },
        "per_seed": results,
        "aggregate": aggregate,
        "acceptance_gates": gates,
        "failed_acceptance_gates": [name for name, passed in gates.items() if not passed],
        "mechanism_acceptance": accepted,
        "interpretation": (
            "Synthetic held-out joint-factor autoregressive generation test only. "
            "Each seed excludes one factor pair from every training batch. Both factor "
            "values remain represented in training. This does not establish natural-language "
            "understanding or semantic generalization."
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
