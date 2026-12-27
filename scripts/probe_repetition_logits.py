#!/usr/bin/env python3
"""Trace baseline next-token probabilities and cached-vs-full logits equivalence."""
from __future__ import annotations

import argparse
import io
import json
import math
import sys
import zipfile
from pathlib import Path

# Direct script execution sets sys.path[0] to scripts/, not the repository root.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from adgi.native_tokenizer import ByteBPETokenizer
from adgi.native_transformer import NativeTransformerConfig, build_model


def _read_records(archive):
    rows = [
        json.loads(line)
        for line in archive.read("heldout-generations.jsonl").decode("utf-8").splitlines()
        if line.strip()
    ]
    return [row for row in rows if row.get("record_type") != "evaluation_summary"]


def _distribution_metrics(logits, chosen_token):
    log_probs = torch.log_softmax(logits.float(), dim=-1)
    probs = log_probs.exp()
    top = torch.topk(probs, k=2)
    return {
        "top1_token_id": int(top.indices[0].item()),
        "top1_probability": float(top.values[0].item()),
        "top2_probability": float(top.values[1].item()),
        "top1_top2_margin": float((top.values[0] - top.values[1]).item()),
        "entropy_nats": float((-(probs * log_probs).sum()).item()),
        "eos_probability": float(probs[2].item()),
        "chosen_token_id": int(chosen_token),
        "chosen_token_probability": float(probs[chosen_token].item()),
        "chosen_token_log_probability": float(log_probs[chosen_token].item()),
    }


@torch.inference_mode()
def trace_prompt(model, tokenizer, prompt, expected_ids, max_new_tokens):
    prompt_ids = tokenizer.encode(prompt, add_bos=True, add_eos=False)
    if len(prompt_ids) > model.config.max_seq_len:
        raise ValueError("prompt exceeds model context window")
    input_ids = torch.tensor([prompt_ids], dtype=torch.long)
    result = input_ids
    cache = None
    cache_mask = None
    steps = []
    for step_index in range(max_new_tokens):
        if cache is None:
            window = result[:, -model.config.max_seq_len:]
            output = model(window, use_cache=True)
            cache = output["past_key_values"]
            cache_mask = torch.ones(window.shape, dtype=torch.long)
            cached_logits = output["logits"][:, -1, :].float()
        else:
            cached_logits = output["logits"][:, -1, :].float()

        full_window = result[:, -model.config.max_seq_len:]
        full_output = model(full_window, use_cache=False)
        full_logits = full_output["logits"][:, -1, :].float()
        delta = (cached_logits - full_logits).abs()
        metrics = _distribution_metrics(cached_logits[0], int(cached_logits[0].argmax().item()))
        metrics.update({
            "step": step_index + 1,
            "cache_full_max_abs_logit_diff": float(delta.max().item()),
            "cache_full_mean_abs_logit_diff": float(delta.mean().item()),
            "cache_full_argmax_equal": bool(cached_logits.argmax(-1).item() == full_logits.argmax(-1).item()),
        })
        next_token = int(cached_logits.argmax(-1).item())
        metrics["chosen_token_id"] = next_token
        metrics["chosen_token_probability"] = float(torch.softmax(cached_logits[0], dim=-1)[next_token].item())
        metrics["chosen_token_log_probability"] = float(torch.log_softmax(cached_logits[0], dim=-1)[next_token].item())
        steps.append(metrics)
        token_tensor = torch.tensor([[next_token]], dtype=torch.long)
        result = torch.cat((result, token_tensor), dim=1)
        if next_token == 2:
            break
        if step_index + 1 >= max_new_tokens:
            break
        cache_len = cache[0][0].shape[2]
        if cache_len >= model.config.max_seq_len:
            cache = None
            cache_mask = None
            output = None
        else:
            cache_mask = torch.cat((cache_mask, torch.ones((1, 1), dtype=torch.long)), dim=1)
            output = model(
                token_tensor,
                past_key_values=cache,
                attention_mask=cache_mask,
                use_cache=True,
            )
            cache = output["past_key_values"]
    generated = result[0, len(prompt_ids):].tolist()
    mismatches = None
    if expected_ids is not None:
        common = min(len(generated), len(expected_ids))
        first = next((i for i in range(common) if generated[i] != expected_ids[i]), None)
        mismatches = {
            "exact_match": generated == expected_ids,
            "first_mismatch_zero_based": first,
            "generated_count": len(generated),
            "baseline_count": len(expected_ids),
        }
    max_diff = max((row["cache_full_max_abs_logit_diff"] for row in steps), default=0.0)
    return {
        "prompt_token_count": len(prompt_ids),
        "generated_token_ids": generated,
        "baseline_generation_comparison": mismatches,
        "step_count": len(steps),
        "mean_entropy_nats": sum(x["entropy_nats"] for x in steps) / max(len(steps), 1),
        "mean_top1_probability": sum(x["top1_probability"] for x in steps) / max(len(steps), 1),
        "mean_top1_top2_margin": sum(x["top1_top2_margin"] for x in steps) / max(len(steps), 1),
        "mean_eos_probability": sum(x["eos_probability"] for x in steps) / max(len(steps), 1),
        "max_cache_full_logit_diff": max_diff,
        "cache_full_argmax_mismatch_count": sum(not x["cache_full_argmax_equal"] for x in steps),
        "steps": steps,
    }


def run_probe(artifact_zip: str | Path, sample_indices: list[int], max_new_tokens: int):
    with zipfile.ZipFile(artifact_zip) as archive:
        report = json.loads(archive.read("training-report.json"))
        checkpoint_path = Path(report["best_checkpoint"]).name
        payload = torch.load(io.BytesIO(archive.read(checkpoint_path)), map_location="cpu", weights_only=True)
        records = _read_records(archive)
    config = NativeTransformerConfig(**payload["model_config"])
    tokenizer = ByteBPETokenizer.from_metadata(payload["tokenizer_metadata"])
    if tokenizer.vocab_size != config.vocab_size:
        raise ValueError("checkpoint tokenizer/model vocabulary mismatch")
    model = build_model(config)
    model.load_state_dict(payload["model_state"], strict=True)
    model.eval()
    selected = []
    for index in sample_indices:
        if index < 1 or index > len(records):
            raise ValueError(f"sample index {index} outside 1..{len(records)}")
        row = records[index - 1]
        trace = trace_prompt(
            model, tokenizer, row["prompt"], row["greedy_raw_token_ids"], max_new_tokens
        )
        selected.append({
            "sample_index": index,
            "language": row.get("language_bucket"),
            "prompt": row["prompt"],
            "baseline_greedy_termination": row.get("greedy_termination"),
            **trace,
        })
    diffs = [row["max_cache_full_logit_diff"] for row in selected]
    return {
        "schema": "adgi-repetition-logit-probe-v1",
        "checkpoint": checkpoint_path,
        "checkpoint_best_validation_epoch": report.get("best_validation_epoch"),
        "sample_indices": sample_indices,
        "max_new_tokens": max_new_tokens,
        "cache_full_logit_tolerance_reference": 1e-4,
        "overall_max_cache_full_logit_diff": max(diffs, default=0.0),
        "overall_cache_full_argmax_mismatch_count": sum(row["cache_full_argmax_mismatch_count"] for row in selected),
        "samples": selected,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifact_zip", type=Path)
    parser.add_argument("--samples", default="2,7,8,9,11,12")
    parser.add_argument("--max-new-tokens", type=int, default=80)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    indices = [int(value) for value in args.samples.split(",") if value.strip()]
    if not indices or args.max_new_tokens <= 0:
        parser.error("samples must be non-empty and max-new-tokens must be positive")
    result = run_probe(args.artifact_zip, indices, args.max_new_tokens)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "output": str(args.output),
        "sample_count": len(result["samples"]),
        "overall_max_cache_full_logit_diff": result["overall_max_cache_full_logit_diff"],
        "overall_cache_full_argmax_mismatch_count": result["overall_cache_full_argmax_mismatch_count"],
        "baseline_exact_match_count": sum(
            row["baseline_generation_comparison"]["exact_match"] for row in result["samples"]
        ),
    }, ensure_ascii=False, indent=2))


    if result["overall_max_cache_full_logit_diff"] > 1e-4:
        raise SystemExit("cached/full logits diverged beyond 1e-4; inspect the saved report")
    if result["overall_cache_full_argmax_mismatch_count"]:
        raise SystemExit("cached/full argmax mismatch; inspect the saved report")
    if any(not row["baseline_generation_comparison"]["exact_match"] for row in result["samples"]):
        raise SystemExit("reproduced greedy tokens differ from saved baseline; inspect the saved report")


if __name__ == "__main__":
    main()
