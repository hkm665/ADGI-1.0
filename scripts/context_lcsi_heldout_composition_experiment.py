"""Held-out composition experiment through ADGI's actual LCSI record path.

Unlike the raw typed-prefix baseline, this experiment encodes typed records with
encode_cognitive_state_records and supplies them through cross-attention.
Synthetic mechanism evidence only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
from pathlib import Path

import torch

from adgi.native_transformer import NativeTransformerConfig, build_model
from scripts.context_heldout_composition_experiment import (
    BOS_ID, PROMPT, SEEDS, HELDOUT_BY_SEED, STEPS, REPEATS_PER_PAIR,
    MIN_ACCURACY, TASK_RECORD_CHANNEL_ID, EVIDENCE_RECORD_CHANNEL_ID,
    split_factor_combinations, make_training_batch, encode_context_records,
    score_generated_sequence,
)

def fingerprint(model):
    h = hashlib.sha256()
    for name, parameter in sorted(model.named_parameters()):
        h.update(name.encode())
        h.update(bytes(parameter.detach().cpu().contiguous().view(torch.uint8).reshape(-1).tolist()))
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

def train_seed(seed, heldout):
    torch.manual_seed(seed)
    config = NativeTransformerConfig(
        vocab_size=64, d_model=32, n_layers=1, n_heads=4, n_kv_heads=2,
        d_ff=64, max_seq_len=8, dropout=0.0, context_types=6,
        tie_embeddings=False, enable_lcsi=True,
    )
    model = build_model(config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.006, weight_decay=0.0)
    initial = fingerprint(model)
    generator = torch.Generator().manual_seed(seed + 1)
    last_grad = None
    final_permutation_counts = {}
    for _ in range(STEPS):
        (x, labels, context_ids, context_types), rows, permutations = make_training_batch(
            heldout, generator,
        )
        state_vectors, state_mask = encode_state(model, context_ids, context_types)
        model.train()
        output = model(
            x, labels=labels, cognitive_state_vectors=state_vectors,
            cognitive_state_mask=state_mask, cognitive_state_mode="cross_attention",
        )
        optimizer.zero_grad(set_to_none=True)
        output["loss"].backward()
        last_grad = {
            "shared_value_embedding": bool(torch.count_nonzero(model.token_embedding.weight.grad[40:42]).item()),
            "task_type_embedding": bool(torch.count_nonzero(model.context_type_embedding.weight.grad[TASK_RECORD_CHANNEL_ID]).item()),
            "evidence_type_embedding": bool(torch.count_nonzero(model.context_type_embedding.weight.grad[EVIDENCE_RECORD_CHANNEL_ID]).item()),
            "lcsi_record_encoder": bool(torch.count_nonzero(model.cognitive_state_record_mlp[2].weight.grad).item()),
            "cross_attention_gate": bool(model.layers[0].cognitive_state_cross_gate.grad is not None
                                          and torch.count_nonzero(model.layers[0].cognitive_state_cross_gate.grad).item()),
        }
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        final_permutation_counts = {}
        for pair, permutation in zip(rows, permutations):
            key = f"{pair[0]}{pair[1]}"
            counts = final_permutation_counts.setdefault(key, {"0": 0, "1": 0})
            counts[str(permutation)] += 1
    return model, {
        "seed": seed, "heldout": list(heldout),
        "train_combinations": [list(x) for x in split_factor_combinations(heldout)[0]],
        "steps": STEPS, "parameters_changed": initial != fingerprint(model),
        "gradient_paths": last_grad, "training_permutation_counts": final_permutation_counts,
    }

@torch.no_grad()
def evaluate_pair(model, pair):
    content, channel = pair
    result = {}
    model.eval()
    for permutation in (0, 1):
        ids, types = encode_context_records(content, channel, permutation)
        state_ids = torch.tensor(ids, dtype=torch.long).view(1, 2, 1)
        state_types = torch.tensor(types, dtype=torch.long).view(1, 2, 1)
        state_mask = torch.ones_like(state_ids)
        generated = model.generate(
            torch.tensor([PROMPT], dtype=torch.long), max_new_tokens=2,
            cognitive_state_input_ids=state_ids,
            cognitive_state_type_ids=state_types,
            cognitive_state_attention_mask=state_mask,
            cognitive_state_mode="cross_attention",
        )
        tokens = generated[0, len(PROMPT):].tolist()
        scored = score_generated_sequence(tokens, content, channel)
        result[str(permutation)] = {
            "tokens": tokens, **scored,
        }
    return result

def summarize(permutations):
    flat = [item for item in permutations.values()]
    n = len(flat)
    content_correct = sum(int(x["first_correct"]) for x in flat)
    channel_correct = sum(int(x["second_correct"]) for x in flat)
    joint_correct = sum(int(x["joint_correct"]) for x in flat)
    invalid = sum(int(not x["length_ok"] or not x["first_valid"] or not x["second_valid"]) for x in flat)
    return {
        "content_accuracy": content_correct / n,
        "channel_accuracy": channel_correct / n,
        "joint_accuracy": joint_correct / n,
        "format_accuracy": 1.0 - invalid / n,
        "invalid_output_count": invalid,
    }

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="artifacts/context_lcsi_heldout_composition_experiment.json")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    if hasattr(torch.backends, "mkldnn"):
        torch.backends.mkldnn.deterministic = True
        torch.backends.mkldnn.enabled = False
    rows = []
    for seed, heldout in zip(SEEDS, HELDOUT_BY_SEED):
        model, training = train_seed(seed, heldout)
        seen = {}
        for pair in split_factor_combinations(heldout)[0]:
            key = f"{pair[0]}{pair[1]}"
            seen[key] = summarize(evaluate_pair(model, pair))
        heldout_key = f"{heldout[0]}{heldout[1]}"
        heldout_permutations = evaluate_pair(model, heldout)
        heldout_eval = summarize(heldout_permutations)
        rows.append({
            "seed": seed, "heldout_combination": list(heldout),
            "training": training, "seen": seen,
            "heldout_permutation_results": heldout_permutations,
            "heldout": heldout_eval,
        })
    content = [r["heldout"]["content_accuracy"] for r in rows]
    channel = [r["heldout"]["channel_accuracy"] for r in rows]
    joint = [r["heldout"]["joint_accuracy"] for r in rows]
    gates = {
        "actual_lcsi_record_encoder_enabled": True,
        "cross_attention_state_path_used": True,
        "raw_context_prefix_not_used": True,
        "all_seed_parameters_updated": all(r["training"]["parameters_changed"] for r in rows),
        "all_required_gradient_paths_present": all(
            all(r["training"]["gradient_paths"].values()) for r in rows
        ),
        "training_permutations_balanced": all(
            all(v == {"0": REPEATS_PER_PAIR // 2, "1": REPEATS_PER_PAIR // 2}
                for v in r["training"]["training_permutation_counts"].values())
            for r in rows
        ),
        "heldout_content_generalizes": min(content) >= MIN_ACCURACY,
        "heldout_channel_generalizes": min(channel) >= MIN_ACCURACY,
        "heldout_joint_generation_generalizes": min(joint) >= MIN_ACCURACY,
        "all_outputs_well_formed": all(r["heldout"]["format_accuracy"] == 1.0 for r in rows),
        "all_four_combinations_held_out_across_seeds": set(map(tuple, HELDOUT_BY_SEED)) == {(0,0),(0,1),(1,0),(1,1)},
    }
    report = {
        "schema_version": "adgi-lcsi-heldout-composition-v1",
        "experiment": "five_seed_shared_value_typed_records_lcsi_cross_attention_autoregressive",
        "environment": {
            "torch_version": str(torch.__version__),
            "github_sha": os.environ.get("GITHUB_SHA"),
            "github_event_pull_request_head_sha": json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text()).get("pull_request", {}).get("head", {}).get("sha") if os.environ.get("GITHUB_EVENT_PATH") else None,
            "github_run_id": os.environ.get("GITHUB_RUN_ID"),
        },
        "seeds": list(SEEDS), "heldout_combinations": [list(x) for x in HELDOUT_BY_SEED],
        "acceptance_threshold": MIN_ACCURACY,
        "aggregate": {
            "heldout_content_accuracy_mean": statistics.mean(content),
            "heldout_content_accuracy_min": min(content),
            "heldout_channel_accuracy_mean": statistics.mean(channel),
            "heldout_channel_accuracy_min": min(channel),
            "heldout_joint_accuracy_mean": statistics.mean(joint),
            "heldout_joint_accuracy_min": min(joint),
        },
        "acceptance_gates": gates,
        "failed_acceptance_gates": [k for k, v in gates.items() if not v],
        "per_seed": rows,
        "interpretation": "Synthetic mechanism evidence only; this experiment exercises ADGI's LCSI record encoder and cross-attention path, unlike the raw typed-prefix baseline.",
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"accepted": all(gates.values()), "failed_gates": report["failed_acceptance_gates"], "aggregate": report["aggregate"], "output": str(output)}, indent=2))
    return 0 if all(gates.values()) else 1

if __name__ == "__main__":
    raise SystemExit(main())
