"""Development-only ablation of redundant content/channel signal reliance.

The original robust task exposes two perfectly correlated signals. This script
changes corruption reliability, measures neutral-signal fallback, and optionally
unties token/output embeddings to diagnose conflict resolution between signals.

Synthetic mechanism diagnostic only; it is not an NLP benchmark and defines no
acceptance gate.
"""
from __future__ import annotations

import json
import random
import statistics
from pathlib import Path

import torch

from adgi.native_transformer import NativeTransformerConfig, build_model
from scripts import context_conditioning_experiment as conditioning

DEV_SEEDS = (101, 202, 303)
STEPS = 1200
BATCH_SIZE = conditioning.BATCH_SIZE
NEUTRAL_TOKEN = conditioning.NEUTRAL_TOKEN

CONDITIONS = {
    # Reproduces the current robust_combined corruption policy.
    "current_equal_noise_tied": {
        "content_rate": 0.10, "channel_rate": 0.10,
        "content_corruption": "erase", "tie_embeddings": True,
    },
    # Content is missing 30%; channel is wrong 10%. Missingness is not a false value.
    "content_missing_30_channel_flip_10": {
        "content_rate": 0.30, "channel_rate": 0.10,
        "content_corruption": "erase", "tie_embeddings": True,
    },
    # Content is missing 10%; channel is wrong 30%.
    "content_missing_10_channel_flip_30": {
        "content_rate": 0.10, "channel_rate": 0.30,
        "content_corruption": "erase", "tie_embeddings": True,
    },
    # Large content missingness with a lower channel flip rate.
    "content_missing_70_channel_flip_10": {
        "content_rate": 0.70, "channel_rate": 0.10,
        "content_corruption": "erase", "tie_embeddings": True,
    },
    "content_missing_10_channel_flip_70": {
        "content_rate": 0.10, "channel_rate": 0.70,
        "content_corruption": "erase", "tie_embeddings": True,
    },
    # Both signals can be wrong: directly compare their error rates.
    "content_flip_30_channel_flip_10": {
        "content_rate": 0.30, "channel_rate": 0.10,
        "content_corruption": "flip", "tie_embeddings": True,
    },
    "content_flip_10_channel_flip_30": {
        "content_rate": 0.10, "channel_rate": 0.30,
        "content_corruption": "flip", "tie_embeddings": True,
    },
    "content_flip_70_channel_flip_10": {
        "content_rate": 0.70, "channel_rate": 0.10,
        "content_corruption": "flip", "tie_embeddings": True,
    },
    "content_flip_10_channel_flip_70": {
        "content_rate": 0.10, "channel_rate": 0.70,
        "content_corruption": "flip", "tie_embeddings": True,
    },
    # Symmetric binary flips avoid the current erase-vs-flip asymmetry.
    "symmetric_flip_tied": {
        "content_rate": 0.10, "channel_rate": 0.10,
        "content_corruption": "flip", "tie_embeddings": True,
    },
    # Isolate possible interference from tied input/output token embeddings.
    "current_equal_noise_untied": {
        "content_rate": 0.10, "channel_rate": 0.10,
        "content_corruption": "erase", "tie_embeddings": False,
    },
}


def corrupt_context(tokens, types, generator, spec):
    tokens = tokens.clone()
    types = types.clone()
    content_mask = torch.rand(tokens.shape, generator=generator) < spec["content_rate"]
    channel_mask = torch.rand(types.shape, generator=generator) < spec["channel_rate"]
    if spec["content_corruption"] == "erase":
        tokens = torch.where(content_mask, torch.full_like(tokens, NEUTRAL_TOKEN), tokens)
    elif spec["content_corruption"] == "flip":
        tokens = torch.where(
            content_mask,
            torch.where(tokens == conditioning.TOKEN_A,
                        conditioning.TOKEN_B, conditioning.TOKEN_A),
            tokens,
        )
    else:
        raise ValueError(f"unknown content corruption: {spec['content_corruption']}")
    types = torch.where(
        channel_mask,
        torch.where(types == conditioning.CHANNEL_A,
                    conditioning.CHANNEL_B, conditioning.CHANNEL_A),
        types,
    )
    return tokens, types


def train_condition(name, seed, spec):
    torch.manual_seed(seed)
    random.seed(seed)
    config = NativeTransformerConfig(
        vocab_size=64, d_model=32, n_layers=1, n_heads=4, n_kv_heads=2,
        d_ff=64, max_seq_len=8, dropout=0.0,
        tie_embeddings=spec["tie_embeddings"],
    )
    model = build_model(config)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=conditioning.LEARNING_RATE, weight_decay=0.0
    )
    generator = torch.Generator().manual_seed(seed + 1)
    for _ in range(STEPS):
        x, y, raw_tokens, raw_types = conditioning.make_batch(BATCH_SIZE, generator)
        tokens, types = corrupt_context(raw_tokens, raw_types, generator, spec)
        labels = y.clone()
        labels[:, 0] = -100
        model.train()
        output = model(
            x, labels=labels, context_input_ids=tokens, context_type_ids=types
        )
        optimizer.zero_grad(set_to_none=True)
        output["loss"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
    interventions = (
        "clean", "content_swap", "channel_swap", "both_swap",
        "neutral_content", "neutral_channel",
    )
    return {
        intervention: conditioning.evaluate(
            model, "robust_combined", seed + 99, intervention
        )
        for intervention in interventions
    }


def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    if hasattr(torch.backends, "mkldnn"):
        torch.backends.mkldnn.deterministic = True
        torch.backends.mkldnn.enabled = False

    rows = []
    for name, spec in CONDITIONS.items():
        for seed in DEV_SEEDS:
            rows.append({
                "condition": name,
                "seed": seed,
                "spec": spec,
                "results": train_condition(name, seed, spec),
            })

    summary = []
    for name in CONDITIONS:
        selected = [row for row in rows if row["condition"] == name]
        summary.append({
            "condition": name,
            "clean_accuracy_mean": statistics.mean(
                row["results"]["clean"]["accuracy"] for row in selected
            ),
            "content_swap_accuracy_mean": statistics.mean(
                row["results"]["content_swap"]["accuracy"] for row in selected
            ),
            "channel_swap_accuracy_mean": statistics.mean(
                row["results"]["channel_swap"]["accuracy"] for row in selected
            ),
            "both_swap_accuracy_mean": statistics.mean(
                row["results"]["both_swap"]["accuracy"] for row in selected
            ),
            "neutral_content_accuracy_mean": statistics.mean(
                row["results"]["neutral_content"]["accuracy"] for row in selected
            ),
            "neutral_channel_accuracy_mean": statistics.mean(
                row["results"]["neutral_channel"]["accuracy"] for row in selected
            ),
            "content_swap_accuracy_min": min(
                row["results"]["content_swap"]["accuracy"] for row in selected
            ),
            "channel_swap_accuracy_min": min(
                row["results"]["channel_swap"]["accuracy"] for row in selected
            ),
        })

    report = {
        "schema_version": "adgi-context-signal-reliance-v1",
        "evaluation_type": "development_only_mechanism_diagnostic",
        "development_seeds": list(DEV_SEEDS),
        "steps_per_fit": STEPS,
        "conditions": CONDITIONS,
        "corruption_semantics": {
            "erase": "missing evidence replaced with a neutral token; not a false signal",
            "flip": "false evidence replaced with the opposite valid value",
            "channel_flip": "false channel-type evidence replaced with the opposite channel",
        },
        "rows": rows,
        "summary": summary,
        "interpretation": (
            "Synthetic diagnostic only. The conditions test corruption asymmetry, "
            "relative signal reliability, neutral-signal fallback, and tied-vs-untied token embeddings. "
            "No acceptance gate or production/NLP claim is made."
        ),
    }
    output = Path("artifacts/context_signal_reliance_experiment.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"summary": summary, "output": str(output)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
