"""Delayed rollback counterfactual for a skipped parent-readiness update.

For each seed, skip update 254, apply update 255, observe its validation response,
then restore the exact model/optimizer/RNG state from immediately before update
255 and continue with update 256. Compare this real rollback branch with the
same-prefix branch that keeps update 255, plus a no-skip control.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import platform
import time
from pathlib import Path

import torch

from scripts.native_transformer_parent_update_ablation_multiseed import (
    BATCH_SIZE, PARENT_UPDATES, apply_training_update, batch_summary,
    make_model_and_optimizer,
)
from scripts.native_transformer_trained_parent_growth_pilot import (
    VALIDATION_SIZE, make_batch, make_config, state_tree_sha256,
)
from scripts.native_transformer_parent_update_predictive_diagnostics import (
    apply_training_update_with_geometry, validation_snapshot, snapshot_fingerprint,
)


def capture_rollback_state(model, optimizer) -> dict:
    """Capture model, optimizer and RNG state needed for an exact rollback."""
    return {
        "model": copy.deepcopy(model.state_dict()),
        "optimizer": copy.deepcopy(optimizer.state_dict()),
        "rng": torch.get_rng_state().clone(),
        "model_sha256": state_tree_sha256(model.state_dict()),
        "optimizer_sha256": state_tree_sha256(optimizer.state_dict()),
    }


def restore_rollback_state(model, optimizer, snapshot: dict) -> None:
    """Restore all mutable training state, not only model weights."""
    model.load_state_dict(copy.deepcopy(snapshot["model"]))
    optimizer.load_state_dict(copy.deepcopy(snapshot["optimizer"]))
    torch.set_rng_state(snapshot["rng"].clone())


def run_no_rollback(seed: int, parent_model, parent_optimizer, parent_rng, validation) -> dict:
    model, optimizer = copy.deepcopy((parent_model, parent_optimizer))
    torch.set_rng_state(parent_rng.clone())
    steps = []
    for update in (254, 255, 256):
        batch = make_batch(seed * 10_000 + update, BATCH_SIZE)
        before = validation_snapshot(model, validation)
        if update == 254:
            after = validation_snapshot(model, validation)
            steps.append({
                "update": update,
                "skipped": True,
                "batch_sha256": batch_summary(batch, update)["batch_sha256"],
                "validation_before": before["aggregate"],
                "validation_after": after["aggregate"],
                "validation_delta": 0.0,
                "validation_before_sha256": snapshot_fingerprint(before),
                "validation_after_sha256": snapshot_fingerprint(after),
            })
            continue
        metrics = apply_training_update_with_geometry(model, optimizer, batch, validation)
        after = validation_snapshot(model, validation)
        steps.append({
            "update": update,
            "skipped": False,
            "batch_sha256": batch_summary(batch, update)["batch_sha256"],
            "validation_before": before["aggregate"],
            "validation_after": after["aggregate"],
            "validation_delta": after["aggregate"]["loss"] - before["aggregate"]["loss"],
            "validation_before_sha256": snapshot_fingerprint(before),
            "validation_after_sha256": snapshot_fingerprint(after),
            **metrics,
        })
    final = validation_snapshot(model, validation)
    return {
        "steps": steps,
        "final_validation": final["aggregate"],
        "final_validation_snapshot_sha256": snapshot_fingerprint(final),
        "model_state_sha256": state_tree_sha256(model.state_dict()),
        "optimizer_state_sha256": state_tree_sha256(optimizer.state_dict()),
    }


def run_delayed_rollback(seed: int, parent_model, parent_optimizer, parent_rng, validation) -> dict:
    model, optimizer = copy.deepcopy((parent_model, parent_optimizer))
    torch.set_rng_state(parent_rng.clone())
    batch254 = make_batch(seed * 10_000 + 254, BATCH_SIZE)
    before254 = validation_snapshot(model, validation)
    # Update 254 is intentionally skipped; this is the common prefix for both arms.
    after254 = validation_snapshot(model, validation)
    if snapshot_fingerprint(before254) != snapshot_fingerprint(after254):
        raise AssertionError("skipped update 254 changed validation state")

    batch255 = make_batch(seed * 10_000 + 255, BATCH_SIZE)
    pre255_validation = validation_snapshot(model, validation)
    rollback_state = capture_rollback_state(model, optimizer)
    post255_metrics = apply_training_update_with_geometry(model, optimizer, batch255, validation)
    post255_validation = validation_snapshot(model, validation)
    applied_model_sha = state_tree_sha256(model.state_dict())
    applied_optimizer_sha = state_tree_sha256(optimizer.state_dict())
    observed_delta = (
        post255_validation["aggregate"]["loss"] - pre255_validation["aggregate"]["loss"]
    )

    # The delayed action: restore model AND AdamW moments/step AND RNG to pre-255.
    restore_rollback_state(model, optimizer, rollback_state)
    restored_model_sha = state_tree_sha256(model.state_dict())
    restored_optimizer_sha = state_tree_sha256(optimizer.state_dict())
    restored_validation = validation_snapshot(model, validation)
    rollback_exact = (
        restored_model_sha == rollback_state["model_sha256"]
        and restored_optimizer_sha == rollback_state["optimizer_sha256"]
        and snapshot_fingerprint(restored_validation) == snapshot_fingerprint(pre255_validation)
    )
    if not rollback_exact:
        raise AssertionError("delayed rollback did not exactly restore the pre-update-255 state")

    # Continue with the same deterministic update-256 batch after rollback.
    batch256 = make_batch(seed * 10_000 + 256, BATCH_SIZE)
    before256 = validation_snapshot(model, validation)
    metrics256 = apply_training_update_with_geometry(model, optimizer, batch256, validation)
    after256 = validation_snapshot(model, validation)
    final = validation_snapshot(model, validation)
    return {
        "skipped_update": 254,
        "rolled_back_update": 255,
        "observed_update_255_validation_loss_delta": observed_delta,
        "update_255_applied_model_sha256": applied_model_sha,
        "update_255_applied_optimizer_sha256": applied_optimizer_sha,
        "rollback_model_sha256": restored_model_sha,
        "rollback_optimizer_sha256": restored_optimizer_sha,
        "rollback_exact": rollback_exact,
        "rollback_checkpoint_model_sha256": rollback_state["model_sha256"],
        "rollback_checkpoint_optimizer_sha256": rollback_state["optimizer_sha256"],
        "update_256": {
            "batch_sha256": batch_summary(batch256, 256)["batch_sha256"],
            "validation_before": before256["aggregate"],
            "validation_after": after256["aggregate"],
            "validation_delta": after256["aggregate"]["loss"] - before256["aggregate"]["loss"],
            **metrics256,
        },
        "final_validation": final["aggregate"],
        "final_validation_snapshot_sha256": snapshot_fingerprint(final),
        "model_state_sha256": state_tree_sha256(model.state_dict()),
        "optimizer_state_sha256": state_tree_sha256(optimizer.state_dict()),
        "update_255_diagnostics": {
            "validation_before": pre255_validation["aggregate"],
            "validation_after": post255_validation["aggregate"],
            "metrics": post255_metrics,
        },
    }


def run_seed(seed: int) -> dict:
    torch.manual_seed(seed)
    model, optimizer = make_model_and_optimizer()
    validation = make_batch(seed + 900_000, VALIDATION_SIZE)
    for update in range(1, PARENT_UPDATES + 1):
        apply_training_update(model, optimizer, make_batch(seed * 10_000 + update, BATCH_SIZE))
    parent_model, parent_optimizer = model, optimizer
    parent_rng = torch.get_rng_state().clone()
    no_rollback = run_no_rollback(seed, parent_model, parent_optimizer, parent_rng, validation)
    rollback = run_delayed_rollback(seed, parent_model, parent_optimizer, parent_rng, validation)
    return {
        "seed": seed,
        "parent_checkpoint_update": PARENT_UPDATES,
        "no_rollback": no_rollback,
        "delayed_rollback": rollback,
        "final_loss_delta_rollback_minus_keep": (
            rollback["final_validation"]["loss"] - no_rollback["final_validation"]["loss"]
        ),
        "final_accuracy_delta_rollback_minus_keep": (
            rollback["final_validation"]["accuracy"] - no_rollback["final_validation"]["accuracy"]
        ),
        "same_update_256_batch": (
            rollback["update_256"]["batch_sha256"] == no_rollback["steps"][-1]["batch_sha256"]
        ),
        "controls": {
            "architecture": make_config().to_dict(),
            "batch_size": BATCH_SIZE,
            "validation_examples": VALIDATION_SIZE,
            "threads": torch.get_num_threads(),
            "torch": torch.__version__,
            "python": platform.python_version(),
            "platform": platform.platform(),
        },
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="artifacts/delayed_update_rollback_24seed.json")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(20261241, 20261249)) + list(range(20261265, 20261281)))
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.mkldnn.enabled = False
    torch.use_deterministic_algorithms(True)
    started = time.perf_counter()
    results = [run_seed(seed) for seed in args.seeds]
    payload = {
        "experiment": "delayed rollback after update 255, following skipped update 254",
        "seeds": results,
        "summary": {
            "seed_count": len(results),
            "rollback_exact_all": all(x["delayed_rollback"]["rollback_exact"] for x in results),
            "same_update_256_batch_all": all(x["same_update_256_batch"] for x in results),
            "rollback_final_loss_better_seeds": sum(x["final_loss_delta_rollback_minus_keep"] < 0 for x in results),
            "rollback_final_accuracy_better_seeds": sum(x["final_accuracy_delta_rollback_minus_keep"] > 0 for x in results),
            "mean_final_loss_delta_rollback_minus_keep": sum(x["final_loss_delta_rollback_minus_keep"] for x in results) / len(results),
            "mean_final_accuracy_delta_rollback_minus_keep": sum(x["final_accuracy_delta_rollback_minus_keep"] for x in results) / len(results),
        },
        "elapsed_seconds": time.perf_counter() - started,
        "claim_boundary": "Synthetic arithmetic task only. This is a retrospective counterfactual action audit, not a validated online rollback policy or a general language-model result.",
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(payload["summary"], indent=2, sort_keys=True))
    if not payload["summary"]["rollback_exact_all"] or not payload["summary"]["same_update_256_batch_all"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
