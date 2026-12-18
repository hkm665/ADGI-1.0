"""Held-out joint autoregressive generation with typed, permutation-balanced context.

Synthetic mechanism evidence only. Field identity is carried by cognitive type IDs,
not by field-specific value token IDs or a fixed record position.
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
FACTOR_VALUES = (0, 1, 2, 3)
COMBINATIONS = tuple((content, channel) for content in FACTOR_VALUES for channel in FACTOR_VALUES)
# Each seed holds out a perfect matching: every factor value remains paired
# with three distinct values of the other factor during training.
HELDOUT_BY_SEED = (
    ((0, 0), (1, 1), (2, 2), (3, 3)),
    ((0, 1), (1, 2), (2, 3), (3, 0)),
    ((0, 2), (1, 3), (2, 0), (3, 1)),
    ((0, 3), (1, 0), (2, 1), (3, 2)),
    ((0, 0), (1, 2), (2, 3), (3, 1)),
)
STEPS = 1200
REPEATS_PER_PAIR = 10
EVAL_REPEATS = 1
# Both fields use the same value-token inventory. Type IDs carry field identity.
VALUE_CONTEXT_IDS = (40, 41, 42, 43)
CONTENT_CONTEXT_IDS = VALUE_CONTEXT_IDS
CHANNEL_CONTEXT_IDS = VALUE_CONTEXT_IDS
# Both output positions use the same value-token inventory; position is the
# fixed output schema (content first, channel second).
OUTPUT_VALUE_IDS = (20, 21, 22, 23)
CONTENT_TARGET_IDS = OUTPUT_VALUE_IDS
CHANNEL_TARGET_IDS = OUTPUT_VALUE_IDS
TASK_RECORD_CHANNEL_ID = CHANNELS["task"]
EVIDENCE_RECORD_CHANNEL_ID = CHANNELS["evidence"]
QUERY_ID = 10
BOS_ID = 1
SEP_ID = 12
PROMPT = (BOS_ID, QUERY_ID, SEP_ID)
MIN_ACCURACY = 0.95


def split_factor_combinations(heldout):
    heldout = tuple(tuple(pair) for pair in heldout)
    if len(heldout) != len(FACTOR_VALUES) or len(set(heldout)) != len(FACTOR_VALUES):
        raise ValueError("heldout must contain four distinct factor pairs")
    if any(pair not in COMBINATIONS for pair in heldout):
        raise ValueError("heldout contains an unknown factor pair")
    if {pair[0] for pair in heldout} != set(FACTOR_VALUES) or {pair[1] for pair in heldout} != set(FACTOR_VALUES):
        raise ValueError("heldout must be a perfect matching across factor values")
    heldout_set = set(heldout)
    train = tuple(pair for pair in COMBINATIONS if pair not in heldout_set)
    if set(train).intersection(heldout_set):
        raise AssertionError("train and held-out combinations overlap")
    for value in FACTOR_VALUES:
        content_partners = {channel for content, channel in train if content == value}
        channel_partners = {content for content, channel in train if channel == value}
        if len(content_partners) < 2 or len(channel_partners) < 2:
            raise ValueError("each factor value must retain at least two distinct training partners")
    return train, heldout


def encode_context_records(content_bit, channel_bit, permutation=0):
    """Return value IDs and type IDs for two intact (value, type) records.

    permutation=0: content/task then channel/evidence.
    permutation=1: channel/evidence then content/task.
    """
    if permutation not in (0, 1):
        raise ValueError("permutation must be 0 (content-first) or 1 (channel-first)")
    records = [
        (VALUE_CONTEXT_IDS[content_bit], TASK_RECORD_CHANNEL_ID),
        (VALUE_CONTEXT_IDS[channel_bit], EVIDENCE_RECORD_CHANNEL_ID),
    ]
    if permutation:
        records.reverse()
    return [record[0] for record in records], [record[1] for record in records]


def decode_context_records(context_ids, context_types):
    """Decode field values by type ID, independent of record position."""
    if len(context_ids) != 2 or len(context_types) != 2:
        raise ValueError("exactly two typed records are required")
    decoded = {}
    for value_id, type_id in zip(context_ids, context_types):
        if value_id not in VALUE_CONTEXT_IDS:
            raise ValueError("unknown shared context value token")
        bit = VALUE_CONTEXT_IDS.index(value_id)
        if type_id == TASK_RECORD_CHANNEL_ID:
            field = "content"
        elif type_id == EVIDENCE_RECORD_CHANNEL_ID:
            field = "channel"
        else:
            raise ValueError("unknown cognitive record type")
        if field in decoded:
            raise ValueError("duplicate cognitive record type")
        decoded[field] = bit
    if set(decoded) != {"content", "channel"}:
        raise ValueError("one task and one evidence record are required")
    return decoded["content"], decoded["channel"]


def encode_rows(rows, permutations=None):
    """Encode query, two intact typed records, and canonical two-token targets."""
    if permutations is None:
        permutations = [0] * len(rows)
    if len(permutations) != len(rows):
        raise ValueError("one record permutation is required per row")
    x, labels, context_ids, context_types = [], [], [], []
    for (content_bit, channel_bit), permutation in zip(rows, permutations):
        first = OUTPUT_VALUE_IDS[content_bit]
        second = OUTPUT_VALUE_IDS[channel_bit]
        # The target order is canonical and never follows context record order.
        x.append([BOS_ID, QUERY_ID, SEP_ID, first, second])
        labels.append([-100, -100, -100, first, second])
        ids, types = encode_context_records(content_bit, channel_bit, permutation)
        context_ids.append(ids)
        context_types.append(types)
    return tuple(torch.tensor(value, dtype=torch.long) for value in (x, labels, context_ids, context_types))


def make_training_batch(heldout, generator):
    train_pairs, _ = split_factor_combinations(heldout)
    rows, permutations = [], []
    # Every seen factor pair occurs equally often in both record orders.
    repeats_per_order = REPEATS_PER_PAIR // 2
    if REPEATS_PER_PAIR % 2:
        raise ValueError("REPEATS_PER_PAIR must be even for exact permutation balance")
    for pair in train_pairs:
        for permutation in (0, 1):
            for _ in range(repeats_per_order):
                rows.append(pair)
                permutations.append(permutation)
    order = torch.randperm(len(rows), generator=generator).tolist()
    rows = [rows[index] for index in order]
    permutations = [permutations[index] for index in order]
    return encode_rows(rows, permutations), rows, permutations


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
    input_grad = model.token_embedding.weight.grad
    output_grad = model.lm_head.weight.grad
    type_grad = model.context_type_embedding.weight.grad
    return {
        "shared_input_value_embedding_gradient_nonzero": bool(
            input_grad is not None and torch.count_nonzero(input_grad[40:44]).item()
        ),
        "shared_output_value_head_gradient_nonzero": bool(
            output_grad is not None and torch.count_nonzero(output_grad[20:24]).item()
        ),
        "task_channel_gradient_nonzero": bool(
            type_grad is not None and torch.count_nonzero(type_grad[TASK_RECORD_CHANNEL_ID]).item()
        ),
        "evidence_channel_gradient_nonzero": bool(
            type_grad is not None and torch.count_nonzero(type_grad[EVIDENCE_RECORD_CHANNEL_ID]).item()
        ),
    }


def _permutation_counts(rows, permutations):
    counts = {}
    for pair, permutation in zip(rows, permutations):
        key = f"{pair[0]}{pair[1]}"
        slot = counts.setdefault(key, {"0": 0, "1": 0})
        slot[str(permutation)] += 1
    return counts


def train_one_seed(seed, heldout):
    torch.manual_seed(seed)
    random.seed(seed)
    config = NativeTransformerConfig(
        vocab_size=64, d_model=32, n_layers=1, n_heads=4,
        n_kv_heads=2, d_ff=64, max_seq_len=8, dropout=0.0,
        context_types=6, tie_embeddings=False,
    )
    model = build_model(config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.006, weight_decay=0.0)
    initial = {
        "parameters": parameter_fingerprint(model),
        "shared_input_values": tensor_fingerprint(model.token_embedding.weight[40:44]),
        "shared_output_values": tensor_fingerprint(model.lm_head.weight[20:24]),
        "content_type": tensor_fingerprint(model.context_type_embedding.weight[TASK_RECORD_CHANNEL_ID]),
        "channel_type": tensor_fingerprint(model.context_type_embedding.weight[EVIDENCE_RECORD_CHANNEL_ID]),
    }
    generator = torch.Generator().manual_seed(seed + 1)
    last_gradients = {}
    final_rows, final_permutations = [], []
    for _ in range(STEPS):
        (x, labels, context_ids, context_types), rows, permutations = make_training_batch(heldout, generator)
        final_rows, final_permutations = rows, permutations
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
        "shared_input_values": tensor_fingerprint(model.token_embedding.weight[40:44]),
        "shared_output_values": tensor_fingerprint(model.lm_head.weight[20:24]),
        "content_type": tensor_fingerprint(model.context_type_embedding.weight[TASK_RECORD_CHANNEL_ID]),
        "channel_type": tensor_fingerprint(model.context_type_embedding.weight[EVIDENCE_RECORD_CHANNEL_ID]),
    }
    changes = {name: initial[name] != final[name] for name in initial}
    return model, {
        "seed": seed,
        "heldout_factor_pairs": [list(pair) for pair in heldout],
        "train_combinations": [list(pair) for pair in split_factor_combinations(heldout)[0]],
        "optimizer_steps": STEPS,
        "initial_parameter_sha256": initial["parameters"],
        "final_parameter_sha256": final["parameters"],
        "parameters_changed": changes["parameters"],
        "shared_input_value_embedding_changed": changes["shared_input_values"],
        "shared_output_value_head_changed": changes["shared_output_values"],
        "task_channel_embedding_changed": changes["content_type"],
        "evidence_channel_embedding_changed": changes["channel_type"],
        "embedding_gradient_evidence": last_gradients,
        "token_embedding_and_lm_head_tied": model.token_embedding.weight.data_ptr() == model.lm_head.weight.data_ptr(),
        "training_permutation_counts": _permutation_counts(final_rows, final_permutations),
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
    """Score shared value IDs at two schema-defined output positions."""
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
        "first_predicted_bit": OUTPUT_VALUE_IDS.index(first) if first_valid else None,
        "second_predicted_bit": OUTPUT_VALUE_IDS.index(second) if second_valid else None,
        "first_correct": first_correct,
        "second_correct": second_correct,
        "joint_correct": length_ok and first_correct and second_correct,
    }


def _new_metrics():
    return {
        "content_correct": 0, "content_total": 0,
        "channel_correct": 0, "channel_total": 0,
        "joint_correct": 0, "joint_total": 0,
        "format_correct": 0, "format_total": 0,
        "invalid_output_count": 0, "invalid_first_token_count": 0,
        "invalid_second_token_count": 0, "invalid_length_count": 0,
        "content_confusion_matrix_rows_gold_cols_predicted": [[0 for _ in OUTPUT_VALUE_IDS] for _ in OUTPUT_VALUE_IDS],
        "channel_confusion_matrix_rows_gold_cols_predicted": [[0 for _ in OUTPUT_VALUE_IDS] for _ in OUTPUT_VALUE_IDS],
    }


def _update_metrics(slot, scored, content_bit, channel_bit):
    if scored["first_valid"]:
        slot["content_confusion_matrix_rows_gold_cols_predicted"][content_bit][scored["first_predicted_bit"]] += 1
    if scored["second_valid"]:
        slot["channel_confusion_matrix_rows_gold_cols_predicted"][channel_bit][scored["second_predicted_bit"]] += 1
    slot["content_total"] += 1
    slot["channel_total"] += 1
    slot["joint_total"] += 1
    slot["format_total"] += 1
    slot["content_correct"] += int(scored["first_correct"])
    slot["channel_correct"] += int(scored["second_correct"])
    slot["joint_correct"] += int(scored["joint_correct"])
    format_ok = scored["length_ok"] and scored["first_valid"] and scored["second_valid"]
    slot["format_correct"] += int(format_ok)
    slot["invalid_output_count"] += int(not format_ok)
    slot["invalid_first_token_count"] += int(not scored["first_valid"])
    slot["invalid_second_token_count"] += int(not scored["second_valid"])
    slot["invalid_length_count"] += int(not scored["length_ok"])


def _finalize_metrics(slot):
    for metric in ("content", "channel", "joint", "format"):
        slot[f"{metric}_accuracy"] = slot[f"{metric}_correct"] / max(slot[f"{metric}_total"], 1)
    return slot


def evaluate(model, combinations):
    model.eval()
    totals = _new_metrics()
    per_combo = {}
    per_combo_permutation = {}
    generation_api_calls = 0
    with torch.no_grad():
        for content_bit, channel_bit in combinations:
            combo_key = f"{content_bit}{channel_bit}"
            combo_slot = per_combo.setdefault(combo_key, _new_metrics())
            permutation_slots = per_combo_permutation.setdefault(combo_key, {})
            # Both intact record orders are evaluated. Gold output remains in
            # canonical [content, channel] order for both permutations.
            for permutation in (0, 1):
                ids, types = encode_context_records(content_bit, channel_bit, permutation)
                prompt = torch.tensor([PROMPT], dtype=torch.long)
                context_ids = torch.tensor([ids], dtype=torch.long)
                context_types = torch.tensor([types], dtype=torch.long)
                generated = model.generate(
                    prompt, max_new_tokens=2,
                    context_input_ids=context_ids,
                    context_type_ids=context_types,
                )
                generation_api_calls += 1
                new_tokens = slice_generated_tokens(generated, prompt.shape[1])
                scored = score_generated_sequence(
                    new_tokens[0].tolist(), content_bit, channel_bit,
                )
                slot = permutation_slots.setdefault(str(permutation), _new_metrics())
                _update_metrics(slot, scored, content_bit, channel_bit)
                _update_metrics(combo_slot, scored, content_bit, channel_bit)
                _update_metrics(totals, scored, content_bit, channel_bit)
    for slot in per_combo.values():
        _finalize_metrics(slot)
    for permutation_slots in per_combo_permutation.values():
        for slot in permutation_slots.values():
            _finalize_metrics(slot)
    _finalize_metrics(totals)
    return {
        "content_accuracy": totals["content_accuracy"],
        "channel_accuracy": totals["channel_accuracy"],
        "joint_accuracy": totals["joint_accuracy"],
        "format_accuracy": totals["format_accuracy"],
        "generated_token_count_per_example": 2,
        "prompt_token_count": len(PROMPT),
        "generation_api_calls": generation_api_calls,
        "evaluated_examples": totals["joint_total"],
        "invalid_first_token_count": totals["invalid_first_token_count"],
        "invalid_second_token_count": totals["invalid_second_token_count"],
        "invalid_length_count": totals["invalid_length_count"],
        "invalid_output_count": totals["invalid_output_count"],
        "per_combination": per_combo,
        "per_combination_permutation": per_combo_permutation,
        "record_permutation_ids": {"0": "content/task first", "1": "channel/evidence first"},
    }


def _has_both_pair_permutations(evaluation):
    """Check coverage only; correctness is evaluated by separate accuracy gates.

    Each pair/permutation cell is a structural probe, not an independent
    statistical sample. Do not conflate coverage with model accuracy.
    """
    combinations = evaluation.get("per_combination_permutation", {})
    if not combinations:
        return False
    for permutation_slots in combinations.values():
        if set(permutation_slots) != {"0", "1"}:
            return False
        if any(slot.get("joint_total", 0) <= 0 for slot in permutation_slots.values()):
            return False
    return True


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
            "shared_input_value_embedding_changed", "shared_output_value_head_changed",
            "task_channel_embedding_changed", "evidence_channel_embedding_changed",
        )
    )
    all_gradient_paths = all(
        all(row["training_diagnostics"]["embedding_gradient_evidence"].values())
        for row in results
    )
    training_permutations_balanced = all(
        all(counts == {"0": REPEATS_PER_PAIR // 2, "1": REPEATS_PER_PAIR // 2}
            for counts in row["training_diagnostics"]["training_permutation_counts"].values())
        for row in results
    )
    gates = {
        "train_heldout_combinations_disjoint": all(
            set(map(tuple, row["train_factor_combinations"])).isdisjoint(
                set(map(tuple, row["heldout_factor_combinations"]))
            ) for row in results
        ),
        "each_factor_value_seen_during_training": all(
            row["training_factor_values"] == {"content": list(FACTOR_VALUES), "channel": list(FACTOR_VALUES)}
            for row in results
        ),
        "each_factor_value_has_three_distinct_training_partners": all(
            all(
                len({channel for content, channel in map(tuple, row["train_factor_combinations"]) if content == value}) == 3
                and len({content for content, channel in map(tuple, row["train_factor_combinations"]) if channel == value}) == 3
                for value in FACTOR_VALUES
            )
            for row in results
        ),
        "shared_input_value_ids_across_fields": CONTENT_CONTEXT_IDS == CHANNEL_CONTEXT_IDS,
        "shared_output_value_ids_across_positions": CONTENT_TARGET_IDS == CHANNEL_TARGET_IDS,
        "training_contains_both_record_permutations_for_every_pair": training_permutations_balanced,
        "seen_and_heldout_evaluation_contains_both_record_permutations": all(
            _has_both_pair_permutations(row[phase])
            for row in results
            for phase in ("seen_combination_generation_evaluation", "heldout_combination_generation_evaluation")
        ),
        "single_query_and_two_typed_context_records": True,
        "one_autoregressive_generation_path_for_both_outputs": True,
        "heldout_content_component_generalizes": min(heldout_content) >= MIN_ACCURACY,
        "heldout_channel_component_generalizes": min(heldout_channel) >= MIN_ACCURACY,
        "heldout_joint_composition_generalizes": min(heldout_joint) >= MIN_ACCURACY,
        "seen_combinations_are_learned": min(seen_content + seen_channel + seen_joint) >= MIN_ACCURACY,
        "parameters_updated_for_every_seed": all(row["training_diagnostics"]["parameters_changed"] for row in results),
        "shared_input_output_and_cognitive_type_parameters_updated": all_embedding_changes,
        "shared_input_output_and_both_type_embeddings_receive_gradients": all_gradient_paths,
        "input_embedding_and_output_head_are_untied_for_gradient_attribution": all(
            not row["training_diagnostics"]["token_embedding_and_lm_head_tied"] for row in results
        ),
        "all_sixteen_factor_pairs_held_out_across_seed_schedule": set(pair for heldout in HELDOUT_BY_SEED for pair in heldout) == set(COMBINATIONS),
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
        "schema_version": "adgi-heldout-joint-autoregressive-v4",
        "experiment": "five_seed_four_by_four_factorial_perfect_matching_heldout_joint_autoregressive_generation",
        "seeds": list(SEEDS),
        "factor_values": list(FACTOR_VALUES),
        "heldout_factor_pairs_by_seed": [[list(pair) for pair in pairs] for pairs in HELDOUT_BY_SEED],
        "training_steps_per_seed": STEPS,
        "repeats_per_seen_factor_pair": REPEATS_PER_PAIR,
        "evaluation_examples_per_factor_pair": 2,
        "heldout_factor_pairs_per_seed": len(FACTOR_VALUES),
        "acceptance_threshold": MIN_ACCURACY,
        "task_design": {
            "prompt_token_ids": list(PROMPT),
            "separator_token_id": SEP_ID,
            "factor_values_per_field": len(FACTOR_VALUES),
            "shared_context_value_token_ids": list(VALUE_CONTEXT_IDS),
            "context_value_ids_shared_across_content_and_channel": True,
            "context_cognitive_channel_ids": {
                "content_value_record_uses_task_channel": TASK_RECORD_CHANNEL_ID,
                "channel_value_record_uses_evidence_channel": EVIDENCE_RECORD_CHANNEL_ID,
            },
            "shared_output_value_token_ids": list(OUTPUT_VALUE_IDS),
            "output_ids_shared_across_content_and_channel": True,
            "output_position_schema": ["content", "channel"],
            "record_permutations": {"0": "content/task first", "1": "channel/evidence first"},
            "heldout_split_policy": "each seed holds out a perfect matching; every factor value remains paired with three distinct partner values in training",
            "training_permutation_policy": "each seen factor pair has exactly five examples in each record order per training batch",
            "evaluation_permutation_policy": "each factor pair is evaluated once in each record order; canonical output order is unchanged",
            "training_input_suffix": "full two-token target suffix is teacher-forced; causal shift predicts first from separator and second from first target",
            "training_labels": "[-100, -100, -100, shared_content_value_target, shared_channel_value_target]",
            "evaluation": "one real greedy generate(max_new_tokens=2) call per factor-pair and record-order condition",
            "gold_output_in_evaluation_input": False,
            "joint_metric": "both shared-value output positions correct in the same actual generated two-token sequence",
            "token_embedding_and_lm_head_tied": False,
            "gradient_attribution": "input token embedding and output LM head are untied so shared input-value and shared output-class gradients are separately attributable",
            "cognitive_channel_mapping": {"task": TASK_RECORD_CHANNEL_ID, "evidence": EVIDENCE_RECORD_CHANNEL_ID},
        },
        "per_seed": results,
        "aggregate": aggregate,
        "acceptance_gates": gates,
        "failed_acceptance_gates": [name for name, passed in gates.items() if not passed],
        "mechanism_acceptance": accepted,
        "interpretation": (
            "Synthetic four-by-four held-out joint-factor autoregressive generation test only. "
            "Each held-out split is a perfect matching, so every factor value has three distinct "
            "training partners and the held-out pairing cannot be inferred from a single observed "
            "partner. Field identity is carried by cognitive type IDs, both record permutations "
            "are trained and evaluated, and output order remains canonical. This does not establish "
            "natural-language understanding or semantic generalization."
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
