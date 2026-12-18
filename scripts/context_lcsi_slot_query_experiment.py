"""Four-value held-out composition through ADGI's actual LCSI record path.

This experiment exercises the native typed-record encoder and cross-attention,
using the same five-seed 4x4 perfect-matching split as the raw-prefix baseline.
Synthetic mechanism evidence only; it is not evidence of natural-language
composition or production readiness.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import statistics
import sys
from pathlib import Path

import torch

from adgi.native_transformer import NativeTransformerConfig, build_model
from scripts.context_heldout_composition_experiment import (
    BOS_ID, PROMPT, SEEDS, HELDOUT_BY_SEED, STEPS, REPEATS_PER_PAIR,
    MIN_ACCURACY, TASK_RECORD_CHANNEL_ID, EVIDENCE_RECORD_CHANNEL_ID,
    VALUE_CONTEXT_IDS, OUTPUT_VALUE_IDS, COMBINATIONS,
    split_factor_combinations, make_training_batch, encode_context_records,
    score_generated_sequence,
)

# Roles align with causal next-token prediction positions in
# [BOS, QUERY, SEP, content_target, channel_target].
ROLE_SCHEDULE = (0, 0, 1, 2, 0)  # 0=neutral, 1=content slot, 2=channel slot

def fingerprint(model):
    h = hashlib.sha256()
    for name, parameter in sorted(model.named_parameters()):
        h.update(name.encode("utf-8"))
        h.update(bytes(parameter.detach().cpu().contiguous().reshape(-1).view(torch.uint8).tolist()))
    return h.hexdigest()


def as_state_records(context_ids, context_types):
    if context_ids.ndim != 2 or context_types.shape != context_ids.shape:
        raise ValueError("context IDs and types must both be [batch, records]")
    ids = context_ids.unsqueeze(-1)
    types = context_types.unsqueeze(-1)
    mask = torch.ones_like(ids, dtype=torch.long)
    return ids, types, mask


def encode_state(model, context_ids, context_types):
    ids, types, mask = as_state_records(context_ids, context_types)
    return model.encode_cognitive_state_records(ids, types, mask)


def _row_evidence(parameter, initial, row_indices):
    gradient = parameter.grad
    return {
        str(index): {
            "gradient_nonzero": gradient is not None and torch.count_nonzero(gradient[index]).item() > 0,
            "parameter_changed": not torch.equal(initial[index], parameter.detach()[index]),
        }
        for index in row_indices
    }


def _parameter_group_evidence(model, initial, predicate):
    result = {}
    for name, parameter in model.named_parameters():
        if predicate(name):
            result[name] = {
                "gradient_nonzero": parameter.grad is not None and torch.count_nonzero(parameter.grad).item() > 0,
                "parameter_changed": not torch.equal(initial[name], parameter.detach()),
            }
    return result


def _update_framed_digest(hasher, header, payload=b""):
    """Hash a self-delimiting canonical record, including metadata and payload lengths."""
    header_bytes = json.dumps(
        header, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
    ).encode("utf-8")
    hasher.update(len(header_bytes).to_bytes(8, "little"))
    hasher.update(header_bytes)
    hasher.update(len(payload).to_bytes(8, "little"))
    hasher.update(payload)


def _update_batch_tensor_digest(hasher, name, tensor):
    """Hash tensor bytes together with name, dtype, shape and explicit byte length."""
    cpu_tensor = tensor.detach().cpu().contiguous()
    raw = bytes(cpu_tensor.view(torch.uint8).reshape(-1).tolist())
    _update_framed_digest(
        hasher,
        {
            "kind": "training_tensor",
            "name": name,
            "dtype": str(cpu_tensor.dtype),
            "shape": list(cpu_tensor.shape),
            "byte_length": len(raw),
        },
        raw,
    )


def train_seed(seed, heldout, steps=STEPS, *, slot_query=True, initial_state_dict=None):
    if steps <= 0:
        raise ValueError("steps must be positive")
    torch.manual_seed(seed)
    config = NativeTransformerConfig(
        vocab_size=64, d_model=32, n_layers=1, n_heads=4, n_kv_heads=2,
        d_ff=64, max_seq_len=8, dropout=0.0, context_types=6,
        tie_embeddings=False, enable_lcsi=True, enable_lcsi_role_conditioning=True, enable_lcsi_role_only_queries=slot_query,
    )
    model = build_model(config)
    if initial_state_dict is not None:
        model.load_state_dict(initial_state_dict, strict=True)
    initial_fingerprint = fingerprint(model)
    initial = {name: parameter.detach().clone() for name, parameter in model.named_parameters()}
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.006, weight_decay=0.0)
    optimizer_state = optimizer.state_dict()
    optimizer_initial_signature = {
        "state": optimizer_state["state"],
        "param_groups": [
            {key: value for key, value in group.items() if key != "params"}
            for group in optimizer_state["param_groups"]
        ],
        "parameter_counts": [len(group["params"]) for group in optimizer.param_groups],
        "parameter_names": [name for name, parameter in model.named_parameters()],
    }
    optimizer_initial_state_sha256 = hashlib.sha256(
        json.dumps(optimizer_initial_signature, sort_keys=True).encode("utf-8")
    ).hexdigest()
    generator = torch.Generator().manual_seed(seed + 1)
    accumulated_gradient_flags = None
    final_permutation_counts = {}
    batch_schedule_digest = hashlib.sha256()
    # The readout flag is the treatment variable, not part of the shared
    # schedule identity. Excluding only that flag keeps the two arm digests
    # comparable while recording the intended intervention explicitly.
    shared_model_config = config.to_dict()
    shared_model_config.pop("enable_lcsi_role_only_queries")
    _update_framed_digest(batch_schedule_digest, {
        "kind": "training_schedule_identity",
        "seed": seed,
        "heldout_matching": [list(pair) for pair in heldout],
        "steps": steps,
        "role_schedule": list(ROLE_SCHEDULE),
        "shared_model_config": shared_model_config,
        "treatment_variable": "enable_lcsi_role_only_queries",
        "optimizer": {
            "class": "AdamW",
            "learning_rate": 0.006,
            "weight_decay": 0.0,
            "gradient_clip_norm": 1.0,
        },
    })
    train_combinations, heldout_combinations = split_factor_combinations(heldout)

    for _ in range(steps):
        (x, labels, context_ids, context_types), rows, permutations = make_training_batch(
            heldout, generator,
        )
        for tensor_name, batch_tensor in (
            ("input_ids", x),
            ("labels", labels),
            ("context_ids", context_ids),
            ("context_types", context_types),
        ):
            _update_batch_tensor_digest(batch_schedule_digest, tensor_name, batch_tensor)
        _update_framed_digest(batch_schedule_digest, {
            "kind": "training_batch_order",
            "rows": rows,
            "permutations": permutations,
        })
        optimizer.zero_grad(set_to_none=True)
        state_vectors, state_mask = encode_state(model, context_ids, context_types)
        model.train()
        output = model(
            x, labels=labels, cognitive_state_vectors=state_vectors,
            cognitive_state_mask=state_mask, cognitive_state_mode="cross_attention",
            cognitive_state_role_ids=torch.tensor(
                [ROLE_SCHEDULE] * x.shape[0], dtype=torch.long, device=x.device,
            ),
        )
        output["loss"].backward()
        step_gradient_evidence = {
            "all_four_shared_input_value_rows": _row_evidence(
                model.token_embedding.weight, initial["token_embedding.weight"], range(40, 44),
            ),
            "both_output_role_rows": _row_evidence(
                model.cognitive_state_role_embedding.weight,
                initial["cognitive_state_role_embedding.weight"], (1, 2),
            ),
            "both_task_and_evidence_type_rows": _row_evidence(
                model.context_type_embedding.weight, initial["context_type_embedding.weight"],
                (TASK_RECORD_CHANNEL_ID, EVIDENCE_RECORD_CHANNEL_ID),
            ),
            "all_four_shared_output_rows": _row_evidence(
                model.lm_head.weight, initial["lm_head.weight"], range(20, 24),
            ),
            "record_encoder_parameters": _parameter_group_evidence(
                model, initial,
                lambda name: name.startswith("cognitive_state_record_norm.")
                or name.startswith("cognitive_state_record_mlp."),
            ),
            "cross_attention_parameters": _parameter_group_evidence(
                model, initial, lambda name: ".cognitive_state_cross_" in name,
            ),
        }
        # A training contract must describe the whole run, not only its final
        # minibatch. Accumulate whether each row/parameter ever received a
        # nonzero gradient; parameter_changed is finalized against the initial
        # weights after the last optimizer step below.
        if accumulated_gradient_flags is None:
            accumulated_gradient_flags = {
                group: {
                    name: bool(evidence["gradient_nonzero"])
                    for name, evidence in values.items()
                }
                for group, values in step_gradient_evidence.items()
            }
        else:
            for group, values in step_gradient_evidence.items():
                for name, evidence in values.items():
                    accumulated_gradient_flags[group][name] = (
                        accumulated_gradient_flags[group][name]
                        or bool(evidence["gradient_nonzero"])
                    )
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        final_permutation_counts = {}
        for pair, permutation in zip(rows, permutations):
            key = f"{pair[0]}{pair[1]}"
            counts = final_permutation_counts.setdefault(key, {"0": 0, "1": 0})
            counts[str(permutation)] += 1

    named_parameters = dict(model.named_parameters())

    def finalize_row_evidence(group, parameter_name, row_indices):
        parameter = named_parameters[parameter_name]
        return {
            str(index): {
                "gradient_nonzero": accumulated_gradient_flags[group][str(index)],
                "parameter_changed": not torch.equal(
                    initial[parameter_name][index], parameter.detach()[index],
                ),
            }
            for index in row_indices
        }

    def finalize_parameter_group(group, predicate):
        return {
            name: {
                "gradient_nonzero": accumulated_gradient_flags[group][name],
                "parameter_changed": not torch.equal(initial[name], parameter.detach()),
            }
            for name, parameter in named_parameters.items()
            if predicate(name)
        }

    gradient_and_update_evidence = {
        "all_four_shared_input_value_rows": finalize_row_evidence(
            "all_four_shared_input_value_rows", "token_embedding.weight", range(40, 44),
        ),
        "both_output_role_rows": finalize_row_evidence(
            "both_output_role_rows", "cognitive_state_role_embedding.weight", (1, 2),
        ),
        "both_task_and_evidence_type_rows": finalize_row_evidence(
            "both_task_and_evidence_type_rows", "context_type_embedding.weight",
            (TASK_RECORD_CHANNEL_ID, EVIDENCE_RECORD_CHANNEL_ID),
        ),
        "all_four_shared_output_rows": finalize_row_evidence(
            "all_four_shared_output_rows", "lm_head.weight", range(20, 24),
        ),
        "record_encoder_parameters": finalize_parameter_group(
            "record_encoder_parameters",
            lambda name: name.startswith("cognitive_state_record_norm.")
            or name.startswith("cognitive_state_record_mlp."),
        ),
        "cross_attention_parameters": finalize_parameter_group(
            "cross_attention_parameters", lambda name: ".cognitive_state_cross_" in name,
        ),
    }

    def rows_pass(group):
        return all(
            item["gradient_nonzero"] and item["parameter_changed"]
            for item in gradient_and_update_evidence[group].values()
        )

    record_encoder_pass = bool(gradient_and_update_evidence["record_encoder_parameters"]) and all(
        item["gradient_nonzero"] and item["parameter_changed"]
        for item in gradient_and_update_evidence["record_encoder_parameters"].values()
    )
    cross_attention_pass = bool(gradient_and_update_evidence["cross_attention_parameters"]) and all(
        item["gradient_nonzero"] and item["parameter_changed"]
        for item in gradient_and_update_evidence["cross_attention_parameters"].values()
    )
    training_diagnostics = {
        "seed": seed,
        "role_only_slot_query_enabled": slot_query,
        "initial_parameter_fingerprint": initial_fingerprint,
        "optimizer_initial_state_sha256": optimizer_initial_state_sha256,
        "training_batch_schedule_sha256": batch_schedule_digest.hexdigest(),
        "heldout_combinations": [list(x) for x in heldout_combinations],
        "train_combinations": [list(x) for x in train_combinations],
        "steps": steps,
        "parameters_changed": initial_fingerprint != fingerprint(model),
        "gradient_and_update_evidence": gradient_and_update_evidence,
        "all_four_shared_input_value_rows_pass": rows_pass("all_four_shared_input_value_rows"),
        "both_type_embedding_rows_pass": rows_pass("both_task_and_evidence_type_rows"),
        "both_output_role_embedding_rows_pass": rows_pass("both_output_role_rows"),
        "all_four_shared_output_rows_pass": rows_pass("all_four_shared_output_rows"),
        "record_encoder_parameters_pass": record_encoder_pass,
        "cross_attention_parameters_pass": cross_attention_pass,
        "training_permutation_counts": final_permutation_counts,
    }
    model.eval()
    return model, training_diagnostics


def _top_two_output_candidates(logits):
    candidate_ids = torch.tensor(OUTPUT_VALUE_IDS, dtype=torch.long, device=logits.device)
    candidate_logits = logits.index_select(-1, candidate_ids).squeeze(0)
    values, indices = torch.topk(candidate_logits, k=2)
    return {
        "token_ids": [OUTPUT_VALUE_IDS[int(index)] for index in indices.tolist()],
        "logits": [float(value) for value in values.tolist()],
        "margin": float((values[0] - values[1]).item()),
    }


@torch.no_grad()
def evaluate_pair(model, pair):
    content, channel = pair
    result = {}
    model.eval()
    for permutation in (0, 1):
        ids, types = encode_context_records(content, channel, permutation)
        context_ids = torch.tensor([ids], dtype=torch.long)
        context_types = torch.tensor([types], dtype=torch.long)
        state_vectors, state_mask = encode_state(model, context_ids, context_types)
        prompt = torch.tensor([PROMPT], dtype=torch.long)
        prompt_roles = torch.tensor([ROLE_SCHEDULE[:len(PROMPT)]], dtype=torch.long)
        channel_role = torch.tensor([[ROLE_SCHEDULE[len(PROMPT)]]], dtype=torch.long)

        # Predicted-first path: this is the actual autoregressive second-step
        # condition, not a teacher-forced substitute.
        predicted_prefill = model(
            prompt, cognitive_state_vectors=state_vectors,
            cognitive_state_mask=state_mask, cognitive_state_mode="cross_attention",
            cognitive_state_role_ids=prompt_roles, use_cache=True,
        )
        first_logits = predicted_prefill["logits"][:, -1, :]
        first_predicted = first_logits.argmax(dim=-1, keepdim=True)
        predicted_second = model(
            first_predicted, past_key_values=predicted_prefill["past_key_values"],
            cognitive_state_vectors=state_vectors, cognitive_state_mask=state_mask,
            cognitive_state_mode="cross_attention",
            cognitive_state_role_ids=channel_role, use_cache=True,
        )["logits"][:, -1, :]

        # Gold-first path uses a fresh prefill cache so cache mutation from the
        # predicted path cannot contaminate the teacher-forced comparison.
        gold_prefill = model(
            prompt, cognitive_state_vectors=state_vectors,
            cognitive_state_mask=state_mask, cognitive_state_mode="cross_attention",
            cognitive_state_role_ids=prompt_roles, use_cache=True,
        )
        gold_first = torch.tensor([[OUTPUT_VALUE_IDS[content]]], dtype=torch.long)
        gold_second = model(
            gold_first, past_key_values=gold_prefill["past_key_values"],
            cognitive_state_vectors=state_vectors, cognitive_state_mask=state_mask,
            cognitive_state_mode="cross_attention",
            cognitive_state_role_ids=channel_role, use_cache=True,
        )["logits"][:, -1, :]
        teacher_forced = model(
            torch.cat((prompt, gold_first), dim=1),
            cognitive_state_vectors=state_vectors, cognitive_state_mask=state_mask,
            cognitive_state_mode="cross_attention",
            cognitive_state_role_ids=torch.tensor(
                [ROLE_SCHEDULE[:len(PROMPT) + 1]], dtype=torch.long,
            ),
        )["logits"][:, -1, :]
        teacher_forced_incremental_max_abs_diff = float(
            (teacher_forced - gold_second).abs().max().item()
        )

        # The public generate() route still encodes typed records itself.
        state_ids = context_ids.unsqueeze(-1)
        state_type_ids = context_types.unsqueeze(-1)
        state_attention_mask = torch.ones_like(state_ids)
        generated = model.generate(
            prompt, max_new_tokens=2,
            cognitive_state_input_ids=state_ids,
            cognitive_state_type_ids=state_type_ids,
            cognitive_state_attention_mask=state_attention_mask,
            cognitive_state_mode="cross_attention",
            cognitive_state_role_ids=torch.tensor([ROLE_SCHEDULE], dtype=torch.long),
        )
        tokens = generated[0, len(PROMPT):].tolist()
        scored = score_generated_sequence(tokens, content, channel)
        predicted_second_token_id = int(predicted_second.argmax(dim=-1).item())
        gold_second_token_id = int(gold_second.argmax(dim=-1).item())
        manual_tokens = [
            int(first_predicted.item()), predicted_second_token_id,
        ]
        result[str(permutation)] = {
            "tokens": tokens,
            **scored,
            "first_step_predicted_token_id": int(first_predicted.item()),
            "first_step_expected_token_id": OUTPUT_VALUE_IDS[content],
            "second_given_predicted_first_token_id": predicted_second_token_id,
            "second_given_predicted_first_correct": predicted_second_token_id == OUTPUT_VALUE_IDS[channel],
            "second_given_gold_first_token_id": gold_second_token_id,
            "second_given_gold_first_correct": gold_second_token_id == OUTPUT_VALUE_IDS[channel],
            "teacher_forced_incremental_max_abs_diff": teacher_forced_incremental_max_abs_diff,
            "teacher_forced_incremental_consistent": teacher_forced_incremental_max_abs_diff <= 1e-5,
            "manual_incremental_tokens": manual_tokens,
            "manual_incremental_matches_generate": tokens == manual_tokens,
            "first_step_output_candidate_top2": _top_two_output_candidates(first_logits),
            "second_gold_first_output_candidate_top2": _top_two_output_candidates(gold_second),
            "second_predicted_first_output_candidate_top2": _top_two_output_candidates(predicted_second),
        }
    return result

def evaluate_matching(model, matching):
    matching = tuple(tuple(pair) for pair in matching)
    if len(matching) != 4 or len(set(matching)) != 4:
        raise ValueError("matching must contain four distinct pairs")
    if {pair[0] for pair in matching} != {0, 1, 2, 3} or {pair[1] for pair in matching} != {0, 1, 2, 3}:
        raise ValueError("matching must cover each value in both factor positions")
    return {f"{content}{channel}": evaluate_pair(model, (content, channel))
            for content, channel in matching}


def flatten_pair_results(pair_results):
    return {
        f"{pair_key}:{permutation}": result
        for pair_key, permutations in pair_results.items()
        for permutation, result in permutations.items()
    }


def summarize(permutations):
    flat = list(permutations.values()) if isinstance(permutations, dict) else list(permutations)
    if not flat:
        raise ValueError("cannot summarize an empty evaluation set")
    n = len(flat)
    content_correct = sum(int(x["first_correct"]) for x in flat)
    channel_correct = sum(int(x["second_correct"]) for x in flat)
    joint_correct = sum(int(x["joint_correct"]) for x in flat)
    invalid = sum(int(not x["length_ok"] or not x["first_valid"] or not x["second_valid"]) for x in flat)
    return {
        "examples": n,
        "content_accuracy": content_correct / n,
        "channel_accuracy": channel_correct / n,
        "joint_accuracy": joint_correct / n,
        "format_accuracy": 1.0 - invalid / n,
        "invalid_output_count": invalid,
        "second_given_gold_first_accuracy": sum(int(x["second_given_gold_first_correct"]) for x in flat) / n,
        "second_given_predicted_first_accuracy": sum(int(x["second_given_predicted_first_correct"]) for x in flat) / n,
        "teacher_forced_incremental_consistency": all(x["teacher_forced_incremental_consistent"] for x in flat),
        "teacher_forced_incremental_max_abs_diff": max(x["teacher_forced_incremental_max_abs_diff"] for x in flat),
        "manual_incremental_generation_matches": all(x["manual_incremental_matches_generate"] for x in flat),
    }


def parameter_counts(model):
    prefixes = {
        "token_embedding": ("token_embedding.",),
        "type_embedding": ("context_type_embedding.",),
        "output_role_embedding": ("cognitive_state_role_embedding.",),
        "record_encoder_norm": ("cognitive_state_record_norm.",),
        "record_encoder_mlp": ("cognitive_state_record_mlp.",),
        "transformer_layers": ("layers.",),
        "final_norm": ("final_norm.",),
        "shared_output_head": ("lm_head.",),
    }
    named = list(model.named_parameters())
    result = {
        group: sum(parameter.numel() for name, parameter in named
                   if name.startswith(prefixes[group]))
        for group in prefixes
    }
    result["total"] = sum(parameter.numel() for _, parameter in named)
    return result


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
        "github_sha": os.environ.get("GITHUB_SHA"),
        "github_event_pull_request_head_sha": pull_request.get("head", {}).get("sha"),
        "github_event_pull_request_base_sha": pull_request.get("base", {}).get("sha"),
        "github_event_pull_request_number": pull_request.get("number"),
        "github_run_id": os.environ.get("GITHUB_RUN_ID"),
        "github_run_attempt": os.environ.get("GITHUB_RUN_ATTEMPT"),
        "github_ref": os.environ.get("GITHUB_REF"),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="artifacts/context_lcsi_slot_query_experiment.json")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    if hasattr(torch.backends, "mkldnn"):
        torch.backends.mkldnn.deterministic = True
        torch.backends.mkldnn.enabled = False

    rows = []
    paired_integrity = []
    for seed, heldout in zip(SEEDS, HELDOUT_BY_SEED):
        # Both arms start from the exact same single initialization.
        torch.manual_seed(seed)
        template = build_model(NativeTransformerConfig(
            vocab_size=64, d_model=32, n_layers=1, n_heads=4, n_kv_heads=2,
            d_ff=64, max_seq_len=8, dropout=0.0, context_types=6,
            tie_embeddings=False, enable_lcsi=True,
            enable_lcsi_role_conditioning=True,
            enable_lcsi_role_only_queries=True,
        ))
        initial_state = {
            name: tensor.detach().clone()
            for name, tensor in template.state_dict().items()
        }
        shared_initial_fingerprint = fingerprint(template)
        del template

        hidden_role_model, hidden_role_training = train_seed(
            seed, heldout, slot_query=False, initial_state_dict=initial_state,
        )
        role_only_slot_query_model, role_only_slot_query_training = train_seed(
            seed, heldout, slot_query=True, initial_state_dict=initial_state,
        )
        train_combinations, heldout_combinations = split_factor_combinations(heldout)

        def evaluate_arm(model):
            seen_per_pair = {
                f"{content}{channel}": evaluate_pair(model, (content, channel))
                for content, channel in train_combinations
            }
            heldout_per_pair = evaluate_matching(model, heldout_combinations)
            return {
                "seen_per_pair_permutation_results": seen_per_pair,
                "seen": summarize(flatten_pair_results(seen_per_pair)),
                "heldout_pair_permutation_results": heldout_per_pair,
                "heldout": summarize(flatten_pair_results(heldout_per_pair)),
            }

        hidden_role_eval = evaluate_arm(hidden_role_model)
        role_only_slot_query_eval = evaluate_arm(role_only_slot_query_model)
        hidden_role_counts = parameter_counts(hidden_role_model)
        role_only_slot_query_counts = parameter_counts(role_only_slot_query_model)
        initial_equal = (
            hidden_role_training["initial_parameter_fingerprint"] == shared_initial_fingerprint
            and role_only_slot_query_training["initial_parameter_fingerprint"] == shared_initial_fingerprint
        )
        batches_equal = (
            hidden_role_training["training_batch_schedule_sha256"]
            == role_only_slot_query_training["training_batch_schedule_sha256"]
        )
        optimizer_states_equal = (
            hidden_role_training["optimizer_initial_state_sha256"]
            == role_only_slot_query_training["optimizer_initial_state_sha256"]
        )
        counts_equal = hidden_role_counts == role_only_slot_query_counts
        paired_integrity.append({
            "seed": seed,
            "initial_state_identical_to_shared_template": initial_equal,
            "training_batch_schedule_identical": batches_equal,
            "optimizer_initial_states_identical": optimizer_states_equal,
            "parameter_counts_identical": counts_equal,
            "initial_parameter_fingerprint": shared_initial_fingerprint,
            "training_batch_schedule_sha256": hidden_role_training["training_batch_schedule_sha256"],
            "hidden_plus_role_query_training_batch_schedule_sha256": hidden_role_training["training_batch_schedule_sha256"],
            "role_only_slot_query_training_batch_schedule_sha256": role_only_slot_query_training["training_batch_schedule_sha256"],
            "hidden_plus_role_query_enabled": False,
            "role_only_slot_query_enabled": True,
            "hidden_plus_role_query_parameter_counts": hidden_role_counts,
            "role_only_slot_query_parameter_counts": role_only_slot_query_counts,
        })
        delta_metrics = (
            "content_accuracy", "channel_accuracy", "joint_accuracy",
            "second_given_gold_first_accuracy",
            "second_given_predicted_first_accuracy",
        )
        rows.append({
            "seed": seed,
            "heldout_combinations": [list(x) for x in heldout_combinations],
            "hidden_plus_role_query": {"training": hidden_role_training, **hidden_role_eval},
            "role_only_slot_query": {"training": role_only_slot_query_training, **role_only_slot_query_eval},
            "paired_delta_slot_query_minus_hidden_role_query": {
                metric: role_only_slot_query_eval["heldout"][metric] - hidden_role_eval["heldout"][metric]
                for metric in delta_metrics
            },
        })

    heldout_content = [row["role_only_slot_query"]["heldout"]["content_accuracy"] for row in rows]
    heldout_channel = [row["role_only_slot_query"]["heldout"]["channel_accuracy"] for row in rows]
    heldout_joint = [row["role_only_slot_query"]["heldout"]["joint_accuracy"] for row in rows]
    seen_joint = [row["role_only_slot_query"]["seen"]["joint_accuracy"] for row in rows]
    hidden_role_joint = [row["hidden_plus_role_query"]["heldout"]["joint_accuracy"] for row in rows]
    paired_joint_delta = [
        row["paired_delta_slot_query_minus_hidden_role_query"]["joint_accuracy"] for row in rows
    ]
    matching_schedule_unique = len({frozenset(matching) for matching in HELDOUT_BY_SEED}) == len(HELDOUT_BY_SEED)
    all_heldout_pairs = {pair for matching in HELDOUT_BY_SEED for pair in matching}
    all_training_disjoint = all(
        set(map(tuple, row["role_only_slot_query"]["training"]["train_combinations"])).isdisjoint(
            set(map(tuple, row["heldout_combinations"]))
        )
        for row in rows
    )
    def gradient_update_contract_pass(training):
        return (
            training["all_four_shared_input_value_rows_pass"]
            and training["both_type_embedding_rows_pass"]
            and training["both_output_role_embedding_rows_pass"]
            and training["all_four_shared_output_rows_pass"]
            and training["record_encoder_parameters_pass"]
            and training["cross_attention_parameters_pass"]
        )

    gradients_pass = all(
        gradient_update_contract_pass(row["hidden_plus_role_query"]["training"])
        and gradient_update_contract_pass(row["role_only_slot_query"]["training"])
        for row in rows
    )
    permutations_balanced = all(
        all(counts == {"0": REPEATS_PER_PAIR // 2, "1": REPEATS_PER_PAIR // 2}
            for counts in row["role_only_slot_query"]["training"]["training_permutation_counts"].values())
        and len(row["role_only_slot_query"]["training"]["training_permutation_counts"]) == 12
        for row in rows
    )
    paired_initial_equal = all(item["initial_state_identical_to_shared_template"] for item in paired_integrity)
    paired_batches_equal = all(item["training_batch_schedule_identical"] for item in paired_integrity)
    paired_optimizer_states_equal = all(item["optimizer_initial_states_identical"] for item in paired_integrity)
    paired_counts_equal = all(item["parameter_counts_identical"] for item in paired_integrity)
    gates = {
        "actual_lcsi_record_encoder_enabled": True,
        "cross_attention_state_path_used": True,
        "raw_context_prefix_not_used": True,
        "paired_arms_share_exact_initial_state": paired_initial_equal,
        "paired_arms_use_identical_training_batches_and_order": paired_batches_equal,
        "paired_arms_have_identical_optimizer_initial_states": paired_optimizer_states_equal,
        "paired_arms_have_identical_parameter_counts": paired_counts_equal,
        "train_heldout_combinations_disjoint": all_training_disjoint,
        "five_matching_splits_are_unique": matching_schedule_unique,
        "all_sixteen_factor_pairs_held_out_across_seeds": all_heldout_pairs == set(COMBINATIONS),
        "each_seed_has_four_heldout_pairs": all(len(row["heldout_combinations"]) == 4 for row in rows),
        "each_seed_has_eight_heldout_pair_permutation_probes": all(row["role_only_slot_query"]["heldout"]["examples"] == 8 for row in rows),
        "training_permutations_balanced_for_all_twelve_seen_pairs": permutations_balanced,
        "all_four_value_rows_type_rows_output_rows_role_rows_and_lcsi_modules_receive_gradients_and_update": gradients_pass,
        "all_seed_parameters_updated": all(row["role_only_slot_query"]["training"]["parameters_changed"] for row in rows)
            and all(row["hidden_plus_role_query"]["training"]["parameters_changed"] for row in rows),
        "seen_joint_combinations_learned": min(seen_joint) >= MIN_ACCURACY,
        "heldout_content_generalizes": min(heldout_content) >= MIN_ACCURACY,
        "heldout_channel_generalizes": min(heldout_channel) >= MIN_ACCURACY,
        "heldout_joint_generation_generalizes": min(heldout_joint) >= MIN_ACCURACY,
        "slot_query_paired_joint_accuracy_delta_positive": statistics.mean(paired_joint_delta) > 0.0,
        "all_outputs_well_formed": all(row["role_only_slot_query"]["heldout"]["format_accuracy"] == 1.0 for row in rows),
        "teacher_forced_and_incremental_second_logits_match": all(row["role_only_slot_query"]["heldout"]["teacher_forced_incremental_consistency"] for row in rows),
        "manual_incremental_generation_matches_generate_api": all(row["role_only_slot_query"]["heldout"]["manual_incremental_generation_matches"] for row in rows),
        "hidden_plus_role_query_all_outputs_well_formed": all(row["hidden_plus_role_query"]["heldout"]["format_accuracy"] == 1.0 for row in rows),
        "hidden_plus_role_query_teacher_forced_and_incremental_second_logits_match": all(row["hidden_plus_role_query"]["heldout"]["teacher_forced_incremental_consistency"] for row in rows),
        "hidden_plus_role_query_manual_incremental_generation_matches_generate_api": all(row["hidden_plus_role_query"]["heldout"]["manual_incremental_generation_matches"] for row in rows),
    }
    report = {
        "schema_version": "adgi-lcsi-four-value-heldout-hidden-plus-role-vs-role-only-slot-query-paired-v1",
        "experiment": "five_seed_paired_hidden_plus_role_query_vs_role_only_slot_query",
        "environment": runtime_metadata(),
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "model_config": {
            "vocab_size": 64, "d_model": 32, "n_layers": 1, "n_heads": 4,
            "n_kv_heads": 2, "d_ff": 64, "max_seq_len": 8,
            "dropout": 0.0, "context_types": 6, "tie_embeddings": False,
            "enable_lcsi": True, "enable_lcsi_role_conditioning": True,
            "enable_lcsi_role_only_queries": True, "enable_lcsi_role_output_readout": False,
        },
        "parameter_counts": paired_integrity[0]["role_only_slot_query_parameter_counts"],
        "hidden_plus_role_query_parameter_counts": paired_integrity[0]["hidden_plus_role_query_parameter_counts"],
        "parameter_count_scope": "paired hidden-plus-role-query and role-only-slot-query arms have identical architecture and parameter count; only output-role positions replace hidden-state queries with role-only queries",
        "optimizer_config": {"name": "AdamW", "learning_rate": 0.006, "weight_decay": 0.0, "gradient_clip_norm": 1.0},
        "seeds": list(SEEDS),
        "factor_values": [0, 1, 2, 3],
        "heldout_combinations": [[list(pair) for pair in matching] for matching in HELDOUT_BY_SEED],
        "training_steps_per_seed_per_arm": STEPS,
        "training_pairs_per_seed": 12,
        "training_examples_per_pair_per_step": REPEATS_PER_PAIR,
        "training_permutation_counts_per_pair": {"0": REPEATS_PER_PAIR // 2, "1": REPEATS_PER_PAIR // 2},
        "heldout_pairs_per_seed": 4,
        "heldout_probes_per_seed": 8,
        "heldout_gate_interpretation": "0.95 over 8 deterministic heldout pair/order probes requires 8/8 correct; these are structural probes, not independent statistical samples or a confidence interval",
        "shared_input_value_token_ids": list(VALUE_CONTEXT_IDS),
        "shared_output_value_token_ids": list(OUTPUT_VALUE_IDS),
        "output_schema": ["content", "channel"],
        "output_role_schedule": list(ROLE_SCHEDULE),
        "hidden_plus_role_query_control": True,
        "role_only_slot_query": True,
        "output_role_embedding": {"rows": 3, "neutral_row": 0, "content_row": 1, "channel_row": 2, "initialization": "all-zero"},
        "output_role_id_mapping": {"0": "neutral", "1": "content slot", "2": "channel slot"},
        "aggregate": {
            "heldout_content_accuracy_mean": statistics.mean(heldout_content),
            "heldout_content_accuracy_min": min(heldout_content),
            "heldout_channel_accuracy_mean": statistics.mean(heldout_channel),
            "heldout_channel_accuracy_min": min(heldout_channel),
            "heldout_joint_accuracy_mean": statistics.mean(heldout_joint),
            "heldout_joint_accuracy_min": min(heldout_joint),
            "seen_joint_accuracy_mean": statistics.mean(seen_joint),
            "seen_joint_accuracy_min": min(seen_joint),
            "hidden_plus_role_query_heldout_joint_accuracy_mean": statistics.mean(hidden_role_joint),
            "hidden_plus_role_query_heldout_joint_accuracy_min": min(hidden_role_joint),
            "paired_joint_accuracy_delta_mean": statistics.mean(paired_joint_delta),
            "paired_joint_accuracy_delta_min": min(paired_joint_delta),
        },
        "acceptance_threshold": MIN_ACCURACY,
        "acceptance_gates": gates,
        "failed_acceptance_gates": [key for key, passed in gates.items() if not passed],
        "paired_integrity": paired_integrity,
        "per_seed": rows,
        "per_pair_across_seeds": {
            f"{content}{channel}": [
                {
                    "seed": row["seed"],
                    "heldout": f"{content}{channel}" in row["role_only_slot_query"]["heldout_pair_permutation_results"],
                    "hidden_plus_role_query_results": row["hidden_plus_role_query"]["heldout_pair_permutation_results"].get(f"{content}{channel}", {}),
                    "role_only_slot_query_results": row["role_only_slot_query"]["heldout_pair_permutation_results"].get(f"{content}{channel}", {}),
                }
                for row in rows
            ]
            for content, channel in COMBINATIONS
        },
        "interpretation": (
            "Paired synthetic typed-record mechanism experiment. Each seed uses one shared initial state and "
            "identical deterministic training batches for hidden-plus-role-query and role-only-slot-query arms. "
            "This isolates role-only evidence retrieval at content/channel output positions under the stated training protocol; it does not "
            "establish natural-language generalization or production readiness."
        ),
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({
        "accepted": all(gates.values()),
        "failed_gates": report["failed_acceptance_gates"],
        "aggregate": report["aggregate"],
        "output": str(output),
    }, indent=2))
    return 0 if all(gates.values()) else 1

if __name__ == "__main__":
    raise SystemExit(main())
