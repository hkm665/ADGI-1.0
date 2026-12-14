"""Low-overhead deterministic training-state fingerprints for experiment diagnosis."""
from __future__ import annotations

import hashlib
import math

import torch

TRACE_STEPS = (1, 2, 5, 10, 20, 50, 100, 200, 400, 800, 1200)


def training_snapshot(model, step: int, loss, grad_norm) -> dict:
    """Capture a post-update parameter digest and pre-clipping gradient norm."""
    digest = hashlib.sha256()
    squared_norm = 0.0
    for parameter in model.parameters():
        tensor = parameter.detach().to(device="cpu").contiguous()
        digest.update(tensor.numpy().tobytes())
        norm = float(torch.linalg.vector_norm(tensor.float()).item())
        squared_norm += norm * norm
    return {
        "step": int(step),
        "loss_before_update": float(loss.detach().cpu().item()),
        "gradient_norm_before_clipping": float(grad_norm.detach().cpu().item()),
        "parameter_l2_norm_after_update": math.sqrt(squared_norm),
        "parameter_sha256_after_update": digest.hexdigest(),
    }
