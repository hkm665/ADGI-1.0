"""Train and calibrate ADGI's adaptive halting controller from leakage-safe JSONL splits.

Each JSONL row:
  {"group_id":"...","features":[11 floats],"halt_target":0|1}

The label means the current stage exit is safe to accept. Generate labels only
from training examples/teacher comparisons; validation is used only for
threshold calibration. A separate untouched test set is required for claims.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

import torch

from adgi.adaptive_controller import AdaptiveHaltingController, halting_controller_objective


FEATURE_COUNT = 11


def load_rows(path: str):
    raw = Path(path).read_bytes()
    rows = []
    for line_no, line in enumerate(raw.decode("utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{line_no}: invalid JSON") from exc
        group = row.get("group_id")
        features = row.get("features")
        target = row.get("halt_target")
        if not isinstance(group, str) or not group.strip():
            raise ValueError(f"{path}:{line_no}: group_id must be non-empty text")
        if not isinstance(features, list) or len(features) != FEATURE_COUNT:
            raise ValueError(f"{path}:{line_no}: features must contain exactly {FEATURE_COUNT} values")
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not torch.isfinite(torch.tensor(float(v))).item() or not 0 <= float(v) <= 1 for v in features):
            raise ValueError(f"{path}:{line_no}: every feature must be finite and in [0, 1]")
        if isinstance(target, bool) or target not in (0, 1):
            raise ValueError(f"{path}:{line_no}: halt_target must be 0 or 1")
        rows.append((group, [float(v) for v in features], float(target)))
    if not rows:
        raise ValueError(f"{path}: no training rows")
    return rows, hashlib.sha256(raw).hexdigest()


def calibrate_threshold(probabilities, targets, minimum_precision: float):
    candidates = sorted(set(float(p) for p in probabilities), reverse=True)
    best = None
    for threshold in candidates:
        selected = [i for i, p in enumerate(probabilities) if p >= threshold]
        if not selected:
            continue
        precision = sum(targets[i] for i in selected) / len(selected)
        coverage = len(selected) / len(targets)
        if precision >= minimum_precision and (best is None or coverage > best["coverage"]):
            best = {
                "threshold": threshold,
                "precision": precision,
                "coverage": coverage,
                "selected": len(selected),
            }
    if best is None:
        return {
            "threshold": 1.0,
            "precision": 0.0,
            "coverage": 0.0,
            "selected": 0,
            "satisfied": False,
        }
    best["satisfied"] = True
    return best


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-jsonl", required=True)
    parser.add_argument("--validation-jsonl", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--hidden-dim", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--ponder-coefficient", type=float, default=0.01)
    parser.add_argument("--minimum-depth-fraction", type=float, default=1.0 / 3.0)
    parser.add_argument("--minimum-halt-precision", type=float, default=0.99)
    parser.add_argument("--seed", type=int, default=20261216)
    args = parser.parse_args(argv)
    if args.epochs <= 0 or args.batch_size <= 0 or args.hidden_dim <= 0:
        parser.error("epochs, batch-size and hidden-dim must be positive")
    if args.learning_rate <= 0:
        parser.error("learning-rate must be positive")
    if not 0 < args.minimum_halt_precision <= 1:
        parser.error("minimum-halt-precision must be in (0, 1]")

    train_rows, train_digest = load_rows(args.train_jsonl)
    validation_rows, validation_digest = load_rows(args.validation_jsonl)
    train_groups = {row[0] for row in train_rows}
    validation_groups = {row[0] for row in validation_rows}
    overlap = train_groups & validation_groups
    if overlap:
        raise ValueError(f"train/validation group leakage: {sorted(overlap)[:5]}")

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AdaptiveHaltingController(args.hidden_dim).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    train_features = torch.tensor([r[1] for r in train_rows], dtype=torch.float32, device=device)
    train_targets = torch.tensor([r[2] for r in train_rows], dtype=torch.float32, device=device)
    val_features = torch.tensor([r[1] for r in validation_rows], dtype=torch.float32, device=device)
    val_targets = torch.tensor([r[2] for r in validation_rows], dtype=torch.float32, device=device)

    history = []
    for epoch in range(args.epochs):
        model.train()
        order = list(range(len(train_rows)))
        random.shuffle(order)
        total_loss = 0.0
        for start in range(0, len(order), args.batch_size):
            indices = torch.tensor(order[start:start + args.batch_size], device=device)
            features = train_features.index_select(0, indices)
            targets = train_targets.index_select(0, indices)
            objective = halting_controller_objective(
                model, features, targets,
                ponder_coefficient=args.ponder_coefficient,
                minimum_depth_fraction=args.minimum_depth_fraction,
            )
            optimizer.zero_grad(set_to_none=True)
            objective["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total_loss += float(objective["loss"].detach()) * len(indices)

        model.eval()
        with torch.no_grad():
            validation_probabilities = torch.sigmoid(model(val_features)).cpu().tolist()
        targets_list = val_targets.cpu().tolist()
        calibration = calibrate_threshold(
            validation_probabilities, targets_list, args.minimum_halt_precision
        )
        history.append({
            "epoch": epoch + 1,
            "train_loss": total_loss / len(train_rows),
            "validation_halt_precision": calibration["precision"],
            "validation_halt_coverage": calibration["coverage"],
        })

    model.eval()
    payload = {
        "schema_version": 1,
        "feature_count": FEATURE_COUNT,
        "feature_order": [
            "task_complexity", "prediction_uncertainty", "prediction_stability",
            "representation_convergence", "evidence_sufficiency", "answerability",
            "budget_remaining_fraction", "source_reliability", "unresolved_conflict",
            "out_of_distribution", "high_stakes_precision",
        ],
        "model_config": {"hidden_dim": args.hidden_dim},
        "model_state_dict": model.cpu().state_dict(),
        "calibration": calibration,
        "training": {
            "epochs": args.epochs,
            "seed": args.seed,
            "train_rows": len(train_rows),
            "validation_rows": len(validation_rows),
            "train_groups": len(train_groups),
            "validation_groups": len(validation_groups),
            "train_sha256": train_digest,
            "validation_sha256": validation_digest,
            "history": history,
            "device": str(device),
        },
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, output)
    print(json.dumps({
        "output": str(output),
        "calibration": calibration,
        "train_rows": len(train_rows),
        "validation_rows": len(validation_rows),
        "device": str(device),
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
