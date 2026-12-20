"""Versioned runtime identity for native ADGI test-evaluation replay."""
from __future__ import annotations

import torch

EVALUATOR_VERSION = "native-code-test-evaluator-v2"
EVIDENCE_SCHEMA = "adgi-native-code-test-evidence-v2"


def evaluation_runtime(device: torch.device | str) -> dict[str, str]:
    resolved = torch.device(device)
    return {
        "device_type": resolved.type,
        "torch_version": str(torch.__version__),
    }
