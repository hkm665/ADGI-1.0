"""Controlled synthetic experiment: does typed context disambiguate a task?

This is an architectural mechanism test, NOT a natural-language benchmark.
It compares identical tiny models and training budgets with/without task context.
"""
from __future__ import annotations
import json
import random
from pathlib import Path
import torch
from adgi.native_transformer import NativeTransformerConfig, build_model

SEED = 1729
DEVICE = torch.device("cpu")

def batch(batch_size: int, generator: torch.Generator):
    tasks = torch.randint(0, 2, (batch_size,), generator=generator)
    inputs = torch.tensor([[1, 10, 2]]).repeat(batch_size, 1)
    labels = inputs.clone()
    labels[:, 2] = torch.where(tasks == 0, 20, 30)
    context = torch.where(tasks == 0, 40, 41).unsqueeze(1)
    types = torch.zeros_like(context)
    return inputs.to(DEVICE), labels.to(DEVICE), context.to(DEVICE), types.to(DEVICE), tasks.to(DEVICE)

def evaluate(model, with_context: bool, seed: int = SEED + 99):
    g = torch.Generator().manual_seed(seed)
    losses, correct, total = [], 0, 0
    model.eval()
    with torch.no_grad():
        for _ in range(32):
            x, y, c, t, task = batch(32, g)
            out = model(x, labels=y, **({"context_input_ids": c, "context_type_ids": t} if with_context else {}))
            losses.append(float(out["loss"].item()))
            logits = out["logits"]
            target_logits = logits[:, -2, :] if with_context else logits[:, -2, :]
            pred = target_logits.argmax(-1)
            target = y[:, 2]
            correct += int((pred == target).sum().item())
            total += target.numel()
    return {"loss": sum(losses) / len(losses), "accuracy": correct / total}

def train(with_context: bool, seed: int):
    torch.manual_seed(seed)
    random.seed(seed)
    cfg = NativeTransformerConfig(vocab_size=64, d_model=32, n_layers=1,
        n_heads=4, n_kv_heads=2, d_ff=64, max_seq_len=8, dropout=0.0)
    model = build_model(cfg).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.012, weight_decay=0.0)
    g = torch.Generator().manual_seed(seed + 1)
    initial = evaluate(model, with_context)
    for step in range(180):
        x, y, c, t, _ = batch(32, g)
        model.train()
        out = model(x, labels=y, **({"context_input_ids": c, "context_type_ids": t} if with_context else {}))
        optimizer.zero_grad(set_to_none=True)
        out["loss"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
    final = evaluate(model, with_context)
    return {"initial": initial, "final": final}

def main():
    torch.set_num_threads(1)
    baseline = train(False, SEED)
    conditioned = train(True, SEED)
    improvement = conditioned["final"]["loss"] < baseline["final"]["loss"] * 0.65
    result = {
        "schema_version": "adgi-context-conditioning-experiment-v1",
        "experiment": "two_task_same_prompt_different_target",
        "seed": SEED,
        "training_steps": 180,
        "batch_size": 32,
        "models": {"no_context": baseline, "typed_task_context": conditioned},
        "context_loss_ratio_vs_baseline": round(conditioned["final"]["loss"] / max(baseline["final"]["loss"], 1e-9), 4),
        "mechanism_acceptance": bool(improvement and conditioned["final"]["accuracy"] >= 0.95),
        "interpretation": "Synthetic mechanism test only; does not establish Chinese language understanding or production model quality."
    }
    out = Path("artifacts/context_conditioning_experiment.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if not result["mechanism_acceptance"]:
        raise SystemExit("CONTEXT_CONDITIONING_EXPERIMENT_FAILED")

if __name__ == "__main__":
    main()
