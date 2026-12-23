"""Capture per-example validation transitions for unstable readiness seeds.

This is a diagnostic-only replay of the exact 48-layer parent pilot recipe.
It does not change the fixed 256-update / 90% readiness gate.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import time
from pathlib import Path

import torch

from scripts.native_transformer_trained_parent_growth_pilot import (
    DEFAULT_SEEDS,
    EVALUATION_INTERVAL,
    LEARNING_RATE,
    VALIDATION_SIZE,
    make_batch,
    evaluate_parent,
    make_config,
    state_tree_sha256,
)
from adgi.native_transformer import build_model


DIAGNOSTIC_SEEDS = (20261245, 20261248)
SNAPSHOT_UPDATES = (208, 224, *range(240, 257))


def capture_per_example(model: torch.nn.Module, batch: dict[str, torch.Tensor]) -> dict:
    was_training = model.training
    model.eval()
    with torch.no_grad():
        output = model(**batch)
        # Match evaluate_parent(): logits[:, :-1] are compared with labels[:, 1:].
        logits = output["logits"][:, :-1, :]
        targets = batch["labels"][:, 1:]
        mask = targets.ne(-100)
        selected_logits = logits[mask]
        selected_targets = targets[mask]
        probabilities = torch.softmax(selected_logits, dim=-1)
        predicted = selected_logits.argmax(dim=-1)
        target_logits = selected_logits.gather(1, selected_targets.unsqueeze(1)).squeeze(1)
        max_logits = selected_logits.max(dim=-1).values
        target_probabilities = probabilities.gather(
            1, selected_targets.unsqueeze(1)
        ).squeeze(1)
        rows = []
        for index in range(selected_targets.numel()):
            rows.append({
                "example_index": index,
                "target": int(selected_targets[index].item()),
                "predicted": int(predicted[index].item()),
                "correct": bool(predicted[index].eq(selected_targets[index]).item()),
                "target_logit": float(target_logits[index].item()),
                "max_logit": float(max_logits[index].item()),
                "top1_minus_target_logit": float(
                    (max_logits[index] - target_logits[index]).item()
                ),
                "target_probability": float(target_probabilities[index].item()),
            })
        result = {
            "loss": float(output["loss"].item()),
            "accuracy": float(predicted.eq(selected_targets).float().mean().item()),
            "examples": rows,
        }
    model.train(was_training)
    return result


def evaluate_training_checkpoint(
    model: torch.nn.Module,
    validation: dict[str, torch.Tensor],
    update: int,
    snapshot_updates: tuple[int, ...],
):
    """Mirror the parent pilot's evaluation cadence while capturing dense snapshots."""
    if update in snapshot_updates:
        return capture_per_example(model, validation)
    if update % EVALUATION_INTERVAL == 0:
        return evaluate_parent(model, validation)
    return None


def cpu_hardware_metadata() -> dict:
    """Capture host CPU identity because hosted runners can vary below platform.platform()."""
    metadata = {"model_name": None, "flags": []}
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        for line in cpuinfo.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("model name") and metadata["model_name"] is None:
                metadata["model_name"] = line.split(":", 1)[-1].strip()
            elif line.startswith("flags") and not metadata["flags"]:
                metadata["flags"] = line.split(":", 1)[-1].strip().split()
    return metadata


def run_seed(seed: int, snapshot_updates: tuple[int, ...]) -> dict:
    torch.manual_seed(seed)
    model = build_model(make_config())
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LEARNING_RATE, weight_decay=0.0,
        foreach=False, fused=False,
    )
    validation = make_batch(seed + 900_000, VALIDATION_SIZE)
    snapshots = {}
    train_losses = []
    for update in range(1, max(snapshot_updates) + 1):
        batch = make_batch(seed * 10_000 + update, 32)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss = model(**batch)["loss"]
        if not torch.isfinite(loss).item():
            raise FloatingPointError(f"non-finite loss at update {update}")
        loss.backward()
        gradient_norm_pre_clip = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        parameters_before_step = (
            [parameter.detach().clone() for parameter in model.parameters()]
            if update >= 240 else None
        )
        optimizer.step()
        parameter_update_norm = None
        if parameters_before_step is not None:
            squared_update_norm = sum(
                (parameter.detach() - previous).float().pow(2).sum()
                for parameter, previous in zip(model.parameters(), parameters_before_step)
            )
            parameter_update_norm = float(torch.sqrt(squared_update_norm).item())
        train_losses.append(float(loss.item()))
        validation_result = evaluate_training_checkpoint(
            model, validation, update, snapshot_updates
        )
        if update in snapshot_updates:
            snapshots[str(update)] = {
                **validation_result,
                "model_state_sha256": state_tree_sha256(model.state_dict()),
                "optimizer_state_sha256": state_tree_sha256(optimizer.state_dict()),
                "last_train_loss": train_losses[-1],
                "mean_last_16_train_loss": (
                    sum(train_losses[-16:]) / min(16, len(train_losses))
                ),
                "gradient_norm_pre_clip": float(gradient_norm_pre_clip.item()),
                "parameter_update_norm": parameter_update_norm,
            }
    transitions = {}
    ordered = list(snapshot_updates)
    for left, right in zip(ordered, ordered[1:]):
        a = snapshots[str(left)]["examples"]
        b = snapshots[str(right)]["examples"]
        flipped = [
            {
                "example_index": x["example_index"],
                "target": x["target"],
                "from_prediction": x["predicted"],
                "to_prediction": y["predicted"],
                "from_correct": x["correct"],
                "to_correct": y["correct"],
                "from_margin": x["top1_minus_target_logit"],
                "to_margin": y["top1_minus_target_logit"],
                "from_target_probability": x["target_probability"],
                "to_target_probability": y["target_probability"],
            }
            for x, y in zip(a, b)
            if x["predicted"] != y["predicted"]
        ]
        transitions[f"{left}_to_{right}"] = {
            "prediction_flip_count": len(flipped),
            "correct_to_wrong": sum(x["from_correct"] and not x["to_correct"] for x in flipped),
            "wrong_to_correct": sum(not x["from_correct"] and x["to_correct"] for x in flipped),
            "flips": flipped,
        }
    return {
        "seed": seed,
        "validation_examples": VALIDATION_SIZE,
        "snapshots": snapshots,
        "transitions": transitions,
        "claim_boundary": (
            "Exact-recipe synthetic arithmetic replay; per-example validation diagnostics "
            "only. Does not alter the readiness gate or establish language capability."
        ),
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="artifacts/parent_readiness_instability_diagnostics.json")
    parser.add_argument("--seeds", type=int, nargs="*", default=list(DIAGNOSTIC_SEEDS))
    args = parser.parse_args(argv)
    if not args.seeds or any(seed not in DIAGNOSTIC_SEEDS for seed in args.seeds):
        parser.error(f"--seeds must be a non-empty subset of {DIAGNOSTIC_SEEDS}")

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.mkldnn.enabled = False
    torch.use_deterministic_algorithms(True)
    started = time.perf_counter()
    results = [run_seed(seed, SNAPSHOT_UPDATES) for seed in args.seeds]
    payload = {
        "experiment": "trained-parent readiness per-example instability diagnosis",
        "seeds": args.seeds,
        "snapshot_updates": SNAPSHOT_UPDATES,
        "update_window_diagnostics": "Per-update validation snapshots and pre-clip gradient / parameter-update norms for updates 240 through 256; the parent pilot evaluation cadence is reproduced at every 16 updates.",
        "controls": {
            "architecture": make_config().to_dict(),
            "batch_size": 32,
            "validation_examples": VALIDATION_SIZE,
            "learning_rate": LEARNING_RATE,
            "weight_decay": 0.0,
            "gradient_clip_norm": 1.0,
            "optimizer": "AdamW(foreach=False,fused=False)",
            "threads": torch.get_num_threads(),
            "interop_threads": torch.get_num_interop_threads(),
            "mkldnn_enabled": bool(torch.backends.mkldnn.enabled),
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "torch": torch.__version__,
            "python": platform.python_version(),
            "platform": platform.platform(),
            "processor": platform.processor(),
            "cpu_count": os.cpu_count(),
            "cpu_hardware": cpu_hardware_metadata(),
        },
        "per_seed": results,
        "elapsed_seconds": time.perf_counter() - started,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
