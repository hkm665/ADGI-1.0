#!/usr/bin/env python3
"""Causal layer-attention ablation on controlled dialogue relation contrasts.

Cases are JSONL objects with: case_id, language (zh/en), context, question,
positive, negative. The script compares mean candidate-token NLL with normal
inference and with one block's self-attention output ablated at a time.
This is a diagnostic, not a training objective or proof of a semantic role.
"""
import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import torch

from adgi.native_training import load_native_checkpoint
from adgi.native_transformer import NativeTransformerConfig, build_model
from adgi.native_tokenizer import ByteBPETokenizer


REQUIRED = ("case_id", "language", "relation_family", "context", "question", "positive", "negative")


def load_cases(path):
    cases = []
    for line_number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row, dict) or any(not isinstance(row.get(key), str) or not row[key].strip() for key in REQUIRED):
            raise ValueError(f"case line {line_number} must contain non-empty string fields: {', '.join(REQUIRED)}")
        if row["language"] not in ("zh", "en"):
            raise ValueError(f"case line {line_number}: language must be zh or en")
        if not row["relation_family"].strip():
            raise ValueError(f"case line {line_number}: relation_family must be non-empty")
        if row["positive"] == row["negative"]:
            raise ValueError(f"case line {line_number}: positive and negative candidates must differ")
        cases.append(row)
    if not cases:
        raise ValueError("diagnostic case file is empty")
    ids = [row["case_id"] for row in cases]
    if len(ids) != len(set(ids)):
        raise ValueError("case_id values must be unique")
    return cases


@torch.inference_mode()
def candidate_nll(model, tokenizer, prompt, candidate, device):
    prefix = tokenizer.encode(prompt, add_bos=True, add_eos=False)
    target = tokenizer.encode(candidate, add_bos=False, add_eos=False)
    if not target:
        raise ValueError("candidate encodes to an empty token sequence")
    if len(prefix) + len(target) > model.config.max_seq_len:
        raise ValueError("diagnostic prompt plus candidate exceeds max_seq_len")
    tokens = torch.tensor([prefix + target], dtype=torch.long, device=device)
    logits = model(tokens)["logits"][0].float()
    start = len(prefix) - 1
    selected = logits[start:start + len(target)]
    labels = torch.tensor(target, dtype=torch.long, device=device)
    return float(torch.nn.functional.cross_entropy(selected, labels, reduction="mean").item())


def score_case(model, tokenizer, row, device):
    prompt = row["context"] + "\nuser: " + row["question"] + "\nassistant:"
    positive = candidate_nll(model, tokenizer, prompt, row["positive"], device)
    negative = candidate_nll(model, tokenizer, prompt, row["negative"], device)
    return {"positive_nll": positive, "negative_nll": negative,
            "preference_margin": negative - positive,
            "preferred_positive": positive < negative}



def random_direction_hook(seed, device):
    generator = torch.Generator(device=device)
    generator.manual_seed(seed)

    def replace(_module, _inputs, output):
        if not isinstance(output, torch.Tensor):
            raise TypeError("attention module must return a tensor when KV cache is disabled")
        random_values = torch.randn(output.shape, dtype=output.dtype, device=output.device, generator=generator)
        original_norm = output.float().norm(dim=-1, keepdim=True)
        random_norm = random_values.float().norm(dim=-1, keepdim=True).clamp_min(1e-8)
        return (random_values.float() * (original_norm / random_norm)).to(output.dtype)

    return replace


def summarize_scores(scores, cases):
    by_language = {}
    by_family = {}
    for language in ("zh", "en"):
        indices = [i for i, row in enumerate(cases) if row["language"] == language]
        if indices:
            by_language[language] = {
                "case_count": len(indices),
                "positive_preference_rate": sum(scores[i]["preferred_positive"] for i in indices) / len(indices),
                "mean_margin": sum(scores[i]["preference_margin"] for i in indices) / len(indices),
            }
    for family in sorted({row["relation_family"] for row in cases}):
        indices = [i for i, row in enumerate(cases) if row["relation_family"] == family]
        by_family[family] = {
            "case_count": len(indices),
            "positive_preference_rate": sum(scores[i]["preferred_positive"] for i in indices) / len(indices),
            "mean_margin": sum(scores[i]["preference_margin"] for i in indices) / len(indices),
        }
    return {
        "positive_preference_rate": sum(item["preferred_positive"] for item in scores) / len(scores),
        "mean_margin": sum(item["preference_margin"] for item in scores) / len(scores),
        "per_language": by_language,
        "per_relation_family": by_family,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--cases", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--control-seed", type=int, default=20261226)
    args = parser.parse_args()

    payload = torch.load(args.checkpoint, map_location=args.device, weights_only=True)
    if not isinstance(payload, dict) or not isinstance(payload.get("model_config"), dict):
        raise ValueError("checkpoint is missing model_config")
    config = NativeTransformerConfig(**payload["model_config"])
    model = build_model(config)
    restored = load_native_checkpoint(args.checkpoint, model, map_location=args.device)
    tokenizer = ByteBPETokenizer.from_metadata(restored.get("tokenizer_metadata") or {})
    if tokenizer.vocab_size != config.vocab_size:
        raise ValueError("checkpoint tokenizer/model vocabulary mismatch")
    model.to(args.device).eval()
    cases = load_cases(args.cases)

    baseline = [score_case(model, tokenizer, row, args.device) for row in cases]
    results = []
    for layer_index, layer in enumerate(model.layers):
        def zero_attention_output(_module, _inputs, output):
            if not isinstance(output, torch.Tensor):
                raise TypeError("attention module must return a tensor when KV cache is disabled")
            return torch.zeros_like(output)

        handle = layer.attention.register_forward_hook(zero_attention_output)
        try:
            ablated = [score_case(model, tokenizer, row, args.device) for row in cases]
        finally:
            handle.remove()

        per_language = {}
        per_family = {}
        for family in sorted({row["relation_family"] for row in cases}):
            indices = [i for i, row in enumerate(cases) if row["relation_family"] == family]
            margins = [ablated[i]["preference_margin"] for i in indices]
            baseline_margins = [baseline[i]["preference_margin"] for i in indices]
            per_family[family] = {
                "case_count": len(indices),
                "positive_preference_rate": sum(ablated[i]["preferred_positive"] for i in indices) / len(indices),
                "mean_margin": sum(margins) / len(margins),
                "mean_margin_change_vs_baseline": sum(a - b for a, b in zip(margins, baseline_margins)) / len(indices),
            }
        for language in ("zh", "en"):
            indices = [i for i, row in enumerate(cases) if row["language"] == language]
            if not indices:
                continue
            margins = [ablated[i]["preference_margin"] for i in indices]
            baseline_margins = [baseline[i]["preference_margin"] for i in indices]
            per_language[language] = {
                "case_count": len(indices),
                "positive_preference_rate": sum(ablated[i]["preferred_positive"] for i in indices) / len(indices),
                "mean_margin": sum(margins) / len(margins),
                "mean_margin_change_vs_baseline": sum(a - b for a, b in zip(margins, baseline_margins)) / len(indices),
            }
        changes = [ablated[i]["preference_margin"] - baseline[i]["preference_margin"] for i in range(len(cases))]
        results.append({
            "layer": layer_index + 1,
            "case_count": len(cases),
            "positive_preference_rate": sum(item["preferred_positive"] for item in ablated) / len(ablated),
            "mean_margin": sum(item["preference_margin"] for item in ablated) / len(ablated),
            "mean_margin_change_vs_baseline": sum(changes) / len(changes),
            "per_language": per_language,
            "per_relation_family": per_family,
            "interpretation_limit": "Ablation sensitivity indicates contribution, not a fixed semantic role or proof of understanding.",
        })


    random_controls = []
    for layer_index, layer in enumerate(model.layers):
        handle = layer.attention.register_forward_hook(
            random_direction_hook(args.control_seed + layer_index, torch.device(args.device))
        )
        try:
            controlled = [score_case(model, tokenizer, row, args.device) for row in cases]
        finally:
            handle.remove()
        random_controls.append({
            "layer": layer_index + 1,
            **summarize_scores(controlled, cases),
            "mean_margin_change_vs_baseline": sum(
                controlled[i]["preference_margin"] - baseline[i]["preference_margin"]
                for i in range(len(cases))
            ) / len(cases),
            "control": "deterministic random direction, rescaled to preserve each token's original attention-output norm",
        })

    baseline_summary = summarize_scores(baseline, cases)
    report = {
        "schema": "adgi-layer-attention-ablation-v1",
        "status": "completed",
        "checkpoint_model_config": config.to_dict(),
        "case_count": len(cases),
        "case_languages": {language: sum(row["language"] == language for row in cases) for language in ("zh", "en")},
        "case_relation_families": {family: sum(row["relation_family"] == family for row in cases) for family in sorted({row["relation_family"] for row in cases})},
        "baseline": baseline_summary,
        "layer_attention_output_ablations": results,
        "matched_random_direction_controls": random_controls,
        "control_seed": args.control_seed,
        "method": "For each block independently, zero its self-attention module output while leaving residual and FFN paths intact; compare positive-vs-negative candidate mean token NLL.",
        "limitations": [
            "This tests block-level attention contribution, not individual query-head roles.",
            "Results are only as valid as the controlled contrast cases and do not establish general language competence.",
            "Ablation may cause distribution shift; compare with the included deterministic random-direction, per-token-norm-matched controls before causal claims.",
            "The suite must be held out from training and report sufficient cases per language and relation family.",
        ],
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": report["status"], "case_count": len(cases),
                      "baseline_margin": report["baseline"]["mean_margin"],
                      "relation_families": len(report["case_relation_families"]),
                      "layer_count": len(results), "random_control_count": len(random_controls), "output": args.output}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
