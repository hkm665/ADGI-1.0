"""Pilot: train a 48-layer parent to a declared old-task criterion.

This pilot calibrates the parent-training stage before the paired trained-parent
48->49 growth experiment. It does not test growth or claim language capability.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import random
import statistics
import time
from pathlib import Path

import torch

from adgi.native_training import save_native_checkpoint
from adgi.native_transformer import NativeTransformerConfig, build_model

OPERATIONS = {4: 1, 5: 2, 6: -1, 7: -2}
DEFAULT_SEEDS = (20261241, 20261242, 20261243, 20261244, 20261245, 20261246, 20261247, 20261248)
BATCH_SIZE = 32
VALIDATION_SIZE = 512
LEARNING_RATE = 1e-3
MAX_PARENT_UPDATES = 256
EVALUATION_INTERVAL = 16
PARENT_ACCURACY_THRESHOLD = 0.90


def make_config() -> NativeTransformerConfig:
    config = NativeTransformerConfig(
        vocab_size=64,
        d_model=32,
        n_layers=48,
        n_heads=4,
        n_kv_heads=2,
        d_ff=64,
        max_seq_len=4,
        max_position_embeddings=8,
        dropout=0.0,
        ffn_type="swiglu",
    )
    config.validate()
    return config


def make_batch(seed: int, batch_size: int) -> dict[str, torch.Tensor]:
    rng = random.Random(seed)
    rows, labels = [], []
    operation_tokens = tuple(OPERATIONS)
    for _ in range(batch_size):
        op_token = rng.choice(operation_tokens)
        value = rng.randrange(16, 32)
        target = 16 + ((value - 16 + OPERATIONS[op_token]) % 16)
        rows.append([op_token, value, target])
        labels.append([-100, -100, target])
    return {
        "input_ids": torch.tensor(rows, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
    }


def evaluate_parent(model: torch.nn.Module, batch: dict[str, torch.Tensor]) -> dict[str, float]:
    was_training = model.training
    model.eval()
    with torch.no_grad():
        output = model(**batch)
        targets = batch["labels"][:, 1:]
        mask = targets.ne(-100)
        predictions = output["logits"][:, :-1].argmax(dim=-1)
        accuracy = float((predictions.eq(targets) & mask).sum().item() / mask.sum().item())
        loss = float(output["loss"].item())
    model.train(was_training)
    return {"loss": loss, "accuracy": accuracy}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def state_tree_sha256(value) -> str:
    """Hash nested tensor/scalar state without relying on torch.save archive bytes."""
    digest = hashlib.sha256()

    def update(item) -> None:
        if isinstance(item, torch.Tensor):
            tensor = item.detach().cpu().contiguous()
            digest.update(b"tensor:")
            digest.update(str(tensor.dtype).encode("utf-8"))
            digest.update(repr(tuple(tensor.shape)).encode("utf-8"))
            digest.update(bytes(tensor.reshape(-1).view(torch.uint8).tolist()))
        elif isinstance(item, dict):
            digest.update(b"dict:")
            for key in sorted(item, key=lambda candidate: repr(candidate)):
                update(key)
                update(item[key])
        elif isinstance(item, (list, tuple)):
            digest.update(type(item).__name__.encode("utf-8"))
            for child in item:
                update(child)
        elif item is None or isinstance(item, (bool, int, float, str)):
            digest.update(type(item).__name__.encode("utf-8"))
            digest.update(repr(item).encode("utf-8"))
        else:
            raise TypeError(f"unsupported state fingerprint value: {type(item).__name__}")

    update(value)
    return digest.hexdigest()


def run_seed(
    seed: int, output_dir: Path, max_updates: int, *, save_checkpoint: bool = True
) -> dict:
    torch.manual_seed(seed)
    started = time.perf_counter()
    model = build_model(make_config())
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LEARNING_RATE, weight_decay=0.0,
        foreach=False, fused=False,
    )
    validation = make_batch(seed + 900_000, VALIDATION_SIZE)
    history = []
    best_accuracy = -1.0
    completed_updates = 0

    for update in range(1, max_updates + 1):
        batch = make_batch(seed * 10_000 + update, BATCH_SIZE)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss = model(**batch)["loss"]
        if not torch.isfinite(loss).item():
            raise FloatingPointError(f"non-finite parent loss at update {update}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        completed_updates = update

        if update % EVALUATION_INTERVAL == 0 or update == max_updates:
            metrics = evaluate_parent(model, validation)
            history.append({"update": update, **metrics})
            best_accuracy = max(best_accuracy, metrics["accuracy"])

    final_metrics = evaluate_parent(model, validation)
    model_state_sha256 = state_tree_sha256(model.state_dict())
    optimizer_state_sha256 = state_tree_sha256(optimizer.state_dict())
    checkpoint = None
    if save_checkpoint:
        output_dir.mkdir(parents=True, exist_ok=True)
        checkpoint_path = output_dir / f"trained_parent_seed_{seed}.pt"
        save_native_checkpoint(
            checkpoint_path,
            model,
            optimizer=optimizer,
            training_state={
                "global_step": completed_updates,
                "completed_epochs": 0,
                "resume_supported": True,
                "training_stage": "parent_training_complete",
                "freeze_policy": {"parent": "trainable"},
                "training_config": {
                    "seed": seed,
                    "learning_rate": LEARNING_RATE,
                    "weight_decay": 0.0,
                    "task": "single modular operation",
                },
                "pilot": "trained-parent-growth-parent-readiness-v1",
            },
            tokenizer_metadata={
                "kind": "synthetic-token-task-v1",
                "operations": {str(key): value for key, value in OPERATIONS.items()},
            },
        )

        # Verify the checkpoint is a restricted-loadable native checkpoint and
        # contains both model and optimizer state before it becomes pilot evidence.
        payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        if payload.get("schema") != "adgi-native-transformer-checkpoint-v1":
            raise AssertionError("unexpected native checkpoint schema")
        if payload.get("optimizer_state") is None:
            raise AssertionError("trained parent checkpoint is missing optimizer state")
        if int(payload.get("training_state", {}).get("global_step", -1)) != completed_updates:
            raise AssertionError("checkpoint global_step does not match completed updates")
        checkpoint = {
            "file": checkpoint_path.name,
            "sha256": sha256_file(checkpoint_path),
            "bytes": checkpoint_path.stat().st_size,
            "contains_model_and_optimizer_state": True,
        }

    return {
        "seed": seed,
        "parent_layers": model.config.n_layers,
        "parent_parameters": sum(parameter.numel() for parameter in model.parameters()),
        "updates_completed": completed_updates,
        "accuracy_threshold": PARENT_ACCURACY_THRESHOLD,
        "threshold_reached": final_metrics["accuracy"] >= PARENT_ACCURACY_THRESHOLD,
        "best_observed_validation_accuracy": best_accuracy,
        "final_old_task_validation": final_metrics,
        "validation_examples": VALIDATION_SIZE,
        "history": history,
        "model_state_sha256": model_state_sha256,
        "optimizer_state_sha256": optimizer_state_sha256,
        "checkpoint": checkpoint,
        "elapsed_seconds": time.perf_counter() - started,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="artifacts/trained_parent_growth_pilot.json")
    parser.add_argument("--checkpoint-dir", default="artifacts/trained_parent_growth_pilot_checkpoints")
    parser.add_argument("--max-updates", type=int, default=MAX_PARENT_UPDATES)
    parser.add_argument("--seeds", type=int, nargs="*", default=list(DEFAULT_SEEDS))
    parser.add_argument(
        "--repeats", type=int, default=2,
        help="exact same-seed executions required for bitwise trajectory checks",
    )
    args = parser.parse_args(argv)
    if args.max_updates <= 0:
        parser.error("--max-updates must be positive")
    if not args.seeds:
        parser.error("at least one seed is required")
    if args.repeats < 2:
        parser.error("--repeats must be at least 2 for a reproducibility check")

    # The 48-layer pilot is sensitive to tiny floating-point path differences:
    # a repeated seed previously produced materially different learning curves
    # across CI runs. Use single-threaded CPU kernels and PyTorch deterministic
    # algorithms so seed-paired parent checkpoints are reproducible.
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.mkldnn.enabled = False
    torch.use_deterministic_algorithms(True)
    started = time.perf_counter()
    output_path = Path(args.output)
    checkpoint_dir = Path(args.checkpoint_dir)
    results = []
    for seed in args.seeds:
        reference = run_seed(seed, checkpoint_dir, args.max_updates)
        repeat_checks = []
        for repeat_index in range(1, args.repeats):
            repeated = run_seed(
                seed, checkpoint_dir, args.max_updates, save_checkpoint=False
            )
            exact_match = (
                repeated["history"] == reference["history"]
                and repeated["final_old_task_validation"]
                == reference["final_old_task_validation"]
                and repeated["model_state_sha256"] == reference["model_state_sha256"]
                and repeated["optimizer_state_sha256"] == reference["optimizer_state_sha256"]
            )
            history_mismatch_updates = [
                expected["update"]
                for expected, observed in zip(reference["history"], repeated["history"])
                if expected != observed
            ]
            repeat_checks.append({
                "repeat": repeat_index + 1,
                "exact_match": exact_match,
                "history_match": repeated["history"] == reference["history"],
                "history_mismatch_updates": history_mismatch_updates,
                "final_old_task_validation": repeated["final_old_task_validation"],
                "model_state_match": (
                    repeated["model_state_sha256"] == reference["model_state_sha256"]
                ),
                "repeat_model_state_sha256": repeated["model_state_sha256"],
                "optimizer_state_match": (
                    repeated["optimizer_state_sha256"] == reference["optimizer_state_sha256"]
                ),
                "repeat_optimizer_state_sha256": repeated["optimizer_state_sha256"],
            })
        reference["reproducibility"] = {
            "repeats_requested": args.repeats,
            "all_repeats_exact_match": all(item["exact_match"] for item in repeat_checks),
            "checks": repeat_checks,
        }
        results.append(reference)
    ready = all(
        row["threshold_reached"]
        and row["reproducibility"]["all_repeats_exact_match"]
        for row in results
    )
    payload = {
        "experiment": "48-layer trained-parent readiness confirmatory pilot (8 seeds)",
        "task": {
            "definition": "Given one operation token and a value in [16,31], predict the modular result.",
            "operations": {str(key): value for key, value in OPERATIONS.items()},
            "old_task_validation_is_disjoint_by_examples": True,
        },
        "architecture": make_config().to_dict(),
        "controls": {
            "seeds": args.seeds,
            "repeats_per_seed": args.repeats,
            "reproducibility_rule": "same seed must reproduce every validation metric, model-state digest, and optimizer-state digest exactly within the same CI job",
            "batch_size": BATCH_SIZE,
            "validation_examples": VALIDATION_SIZE,
            "learning_rate": LEARNING_RATE,
            "weight_decay": 0.0,
            "max_parent_updates": args.max_updates,
            "evaluation_interval": EVALUATION_INTERVAL,
            "parent_accuracy_threshold": PARENT_ACCURACY_THRESHOLD,
            "threshold_rule": "train exactly max_parent_updates for every seed; evaluate the threshold only at the fixed endpoint; no early stopping and no mid-run checkpoint selection",
            "optimizer": "AdamW",
            "gradient_clip_norm": 1.0,
        },
        "aggregate": {
            "all_seeds_reached_parent_threshold": ready,
            "mean_final_validation_accuracy": statistics.mean(
                row["final_old_task_validation"]["accuracy"] for row in results
            ),
            "fixed_parent_updates": args.max_updates,
        },
        "per_seed": results,
        "runtime": {
            "torch": torch.__version__,
            "threads": torch.get_num_threads(),
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "interop_threads": torch.get_num_interop_threads(),
            "mkldnn_enabled": bool(torch.backends.mkldnn.enabled),
            "optimizer_foreach": False,
            "optimizer_fused": False,
            "python": platform.python_version(),
            "platform": platform.platform(),
            "processor": platform.processor(),
            "cpu_count": os.cpu_count(),
            "thread_environment": {
                key: os.environ.get(key)
                for key in (
                    "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                    "VECLIB_MAXIMUM_THREADS", "PYTORCH_ENABLE_MPS_FALLBACK",
                )
            },
            "elapsed_seconds": time.perf_counter() - started,
        },
        "decision": (
            "PARENT_READY_FOR_PAIRED_GROWTH_EXPERIMENT"
            if ready else
            "PILOT_NOT_READY: at least one seed missed the fixed-step endpoint threshold or failed exact repeat-run checks; do not run growth comparisons"
        ),
        "claim_boundary": "Synthetic arithmetic task only; eight seeds establish readiness reproducibility and checkpoint integrity, not language ability or growth benefit.",
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2, sort_keys=True))
    if not ready:
        raise SystemExit(2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
