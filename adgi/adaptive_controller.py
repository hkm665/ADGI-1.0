"""Learned halting head and its supervised training objective."""
from __future__ import annotations

import math
from pathlib import Path

try:
    import torch
    from torch import nn
    from torch.nn import functional as F
except ImportError:
    torch = None
    nn = None
    F = None


FEATURE_ORDER = (
    "task_complexity", "prediction_uncertainty", "prediction_stability",
    "representation_convergence", "evidence_sufficiency", "answerability",
    "budget_remaining_fraction", "source_reliability", "unresolved_conflict",
    "out_of_distribution", "high_stakes_precision",
)


if torch is not None:
    class AdaptiveHaltingController(nn.Module):
        """Eleven-signal MLP predicting whether the current exit is safe."""

        def __init__(self, hidden_dim: int = 16):
            super().__init__()
            if isinstance(hidden_dim, bool) or not isinstance(hidden_dim, int) or hidden_dim <= 0:
                raise ValueError("hidden_dim must be a positive integer")
            self.network = nn.Sequential(
                nn.Linear(11, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, 1),
            )

        def forward(self, features):
            if features.ndim != 2 or features.shape[1] != 11:
                raise ValueError("controller features must have shape [batch, 11]")
            if not torch.isfinite(features).all().item():
                raise ValueError("controller features must be finite")
            return self.network(features).squeeze(-1)
else:
    class AdaptiveHaltingController:
        def __init__(self, *args, **kwargs):
            raise RuntimeError("AdaptiveHaltingController requires PyTorch")


def halting_controller_objective(
    controller,
    features,
    halt_targets,
    *,
    ponder_coefficient: float = 0.01,
    minimum_depth_fraction: float = 1.0 / 3.0,
):
    """Supervised halt labels plus expected-compute penalty.

    Halt targets must be generated from training-only teacher/quality labels.
    """
    if torch is None:
        raise RuntimeError("halting_controller_objective requires PyTorch")
    if features.ndim != 2 or features.shape[1] != 11:
        raise ValueError("features must have shape [batch, 11]")
    if halt_targets.shape != (features.shape[0],):
        raise ValueError("halt_targets must have shape [batch]")
    if not torch.isfinite(features).all().item():
        raise ValueError("features must be finite")
    if not torch.all((halt_targets == 0) | (halt_targets == 1)).item():
        raise ValueError("halt_targets must contain only zero/one labels")
    if isinstance(ponder_coefficient, bool) or not math.isfinite(float(ponder_coefficient)) or ponder_coefficient < 0:
        raise ValueError("ponder_coefficient must be finite and non-negative")
    if isinstance(minimum_depth_fraction, bool) or not math.isfinite(float(minimum_depth_fraction)) or not 0 < minimum_depth_fraction <= 1:
        raise ValueError("minimum_depth_fraction must be finite and in (0, 1]")
    logits = controller(features)
    targets = halt_targets.to(device=logits.device, dtype=logits.dtype)
    supervised = F.binary_cross_entropy_with_logits(logits, targets)
    probabilities = torch.sigmoid(logits)
    expected_compute = (
        probabilities * float(minimum_depth_fraction) + (1.0 - probabilities)
    ).mean()
    total = supervised + float(ponder_coefficient) * expected_compute
    return {
        "loss": total,
        "supervised_loss": supervised,
        "expected_compute_fraction": expected_compute,
        "halt_probability": probabilities,
    }


def load_adaptive_halting_controller(checkpoint_path, *, map_location="cpu"):
    """Load a versioned controller checkpoint and its validation calibration."""
    if torch is None:
        raise RuntimeError("load_adaptive_halting_controller requires PyTorch")
    payload = torch.load(Path(checkpoint_path), map_location=map_location, weights_only=False)
    if not isinstance(payload, dict) or payload.get("schema_version") != 1:
        raise ValueError("unsupported adaptive controller checkpoint schema")
    if payload.get("feature_count") != len(FEATURE_ORDER):
        raise ValueError("adaptive controller feature count mismatch")
    if payload.get("feature_order") != list(FEATURE_ORDER):
        raise ValueError("adaptive controller feature order mismatch")
    config = payload.get("model_config")
    if not isinstance(config, dict) or not isinstance(config.get("hidden_dim"), int):
        raise ValueError("adaptive controller model config is missing")
    calibration = payload.get("calibration")
    if not isinstance(calibration, dict):
        raise ValueError("adaptive controller calibration is missing")
    threshold = calibration.get("threshold")
    if (
        isinstance(threshold, bool)
        or not isinstance(threshold, (int, float))
        or not math.isfinite(float(threshold))
        or not 0 <= float(threshold) <= 1
    ):
        raise ValueError("adaptive controller calibration threshold is invalid")
    model = AdaptiveHaltingController(config["hidden_dim"])
    model.load_state_dict(payload["model_state_dict"], strict=True)
    model.to(torch.device(map_location))
    model.eval()
    return model, calibration
