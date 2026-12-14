"""Multi-seed causal ablation for ADGI typed task context.

Synthetic mechanism experiment only; it is not a natural-language benchmark.
"""
from __future__ import annotations
import json
import random
import statistics
from pathlib import Path
import torch
from adgi.native_transformer import NativeTransformerConfig, build_model

SEEDS = (1729, 2718, 31415, 42424, 65537)
DEVICE = torch.device("cpu")
STEPS = 180
BATCH_SIZE = 32

def batch(size: int, generator: torch.Generator):
    task = torch.randint(0, 2, (size,), generator=generator)
    x = torch.tensor([[1, 10, 2]]).repeat(size, 1)
    y = x.clone()
    y[:, 2] = torch.where(task == 0, 20, 30)
    context = torch.where(task == 0, 40, 41).unsqueeze(1)
    type_ids = torch.zeros_like(context)
    return x, y, context, type_ids

def evaluate(model, mode: str, seed: int):
    generator = torch.Generator().manual_seed(seed)
    losses, correct, total = [], 0, 0
    model.eval()
    with torch.no_grad():
        for _ in range(32):
            x, y, context, types = batch(BATCH_SIZE, generator)
            if mode == "swapped":
                context = torch.where(context == 40, 41, 40)
            kwargs = {} if mode == "none" else {
                "context_input_ids": context, "context_type_ids": types
            }
            output = model(x, labels=y, **kwargs)
            offset = context.shape[1] if mode != "none" else 0
            prediction_position = offset + 1
            prediction = output["logits"][:, prediction_position, :].argmax(-1)
            losses.append(float(output["loss"].item()))
            correct += int((prediction == y[:, 2]).sum().item())
            total += y.shape[0]
    return {"loss": sum(losses) / len(losses), "accuracy": correct / total}

def train(with_context: bool, seed: int):
    torch.manual_seed(seed)
    random.seed(seed)
    config = NativeTransformerConfig(
        vocab_size=64, d_model=32, n_layers=1, n_heads=4,
        n_kv_heads=2, d_ff=64, max_seq_len=8, dropout=0.0
    )
    model = build_model(config).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.012, weight_decay=0.0)
    generator = torch.Generator().manual_seed(seed + 1)
    initial = evaluate(model, "correct" if with_context else "none", seed + 99)
    for _ in range(STEPS):
        x, y, context, types = batch(BATCH_SIZE, generator)
        model.train()
        kwargs = {"context_input_ids": context, "context_type_ids": types} if with_context else {}
        output = model(x, labels=y, **kwargs)
        optimizer.zero_grad(set_to_none=True)
        output["loss"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
    final_mode = "correct" if with_context else "none"
    final = evaluate(model, final_mode, seed + 99)
    counterfactual = evaluate(model, "swapped", seed + 99) if with_context else None
    return {"initial": initial, "final": final, "counterfactual_swapped_context": counterfactual}

def mean_metric(rows, group, metric):
    return statistics.mean(row[group][metric] for row in rows)

def main():
    torch.set_num_threads(1)
    results = []
    for seed in SEEDS:
        baseline = train(False, seed)
        treatment = train(True, seed)
        results.append({"seed": seed, "no_context": baseline, "typed_context": treatment})
    base_loss = mean_metric(results, "no_context", "final") if False else statistics.mean(
        row["no_context"]["final"]["loss"] for row in results
    )
    context_loss = statistics.mean(row["typed_context"]["final"]["loss"] for row in results)
    base_accuracy = statistics.mean(row["no_context"]["final"]["accuracy"] for row in results)
    context_accuracy = statistics.mean(row["typed_context"]["final"]["accuracy"] for row in results)
    swapped_accuracy = statistics.mean(
        row["typed_context"]["counterfactual_swapped_context"]["accuracy"] for row in results
    )
    ratio = context_loss / max(base_loss, 1e-9)
    accepted = ratio < 0.65 and context_accuracy >= 0.95 and swapped_accuracy <= 0.10
    result = {
        "schema_version": "adgi-context-conditioning-experiment-v2",
        "experiment": "five_seed_context_causal_ablation",
        "seeds": list(SEEDS),
        "training_steps_per_model": STEPS,
        "batch_size": BATCH_SIZE,
        "paired_results": results,
        "aggregate": {
            "no_context_loss_mean": base_loss,
            "typed_context_loss_mean": context_loss,
            "typed_context_to_baseline_loss_ratio": ratio,
            "no_context_accuracy_mean": base_accuracy,
            "typed_context_accuracy_mean": context_accuracy,
            "swapped_context_accuracy_mean": swapped_accuracy
        },
        "mechanism_acceptance": accepted,
        "interpretation": (
            "Synthetic mechanism test only. Counterfactual context swapping probes "
            "whether predictions causally depend on task context. This does not "
            "establish natural-language understanding or production model quality."
        )
    }
    out = Path("artifacts/context_conditioning_experiment.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if not accepted:
        raise SystemExit("MULTI_SEED_CONTEXT_EXPERIMENT_FAILED")

if __name__ == "__main__":
    main()
