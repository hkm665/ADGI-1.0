"""Held-out calibration utilities for staged-exit depth selection.

Calibration must run on a dedicated validation split. The returned report is
not a substitute for a separate untouched test set.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Mapping, Sequence


@dataclass(frozen=True)
class ExitCalibrationReport:
    selected_depth: int
    full_depth: int
    baseline_accuracy: float
    selected_accuracy: float
    allowed_accuracy_drop: float
    relative_layer_savings: float
    sample_count: int
    per_depth_accuracy: dict[int, float]
    baseline_evidence_use_accuracy: float | None = None
    selected_evidence_use_accuracy: float | None = None
    per_depth_evidence_use_accuracy: dict[int, float] | None = None


def select_minimum_noninferior_depth(
    validation_correctness: Sequence[Mapping[int, bool]],
    *,
    validation_evidence_use_correctness: Sequence[Mapping[int, bool]] | None = None,
    allowed_accuracy_drop: float = 0.01,
    allowed_evidence_use_drop: float = 0.01,
) -> ExitCalibrationReport:
    """Choose the shallowest fixed exit whose accuracy is non-inferior.

    Each row maps candidate layer depth to whether that exit prediction is
    correct for the same validation example. All rows must contain the same
    depths, including the full-depth baseline. This deliberately calibrates a
    fixed-depth reference before a signal-conditioned controller is calibrated.
    """
    if not validation_correctness:
        raise ValueError("validation_correctness must not be empty")
    if (
        isinstance(allowed_accuracy_drop, bool)
        or not isinstance(allowed_accuracy_drop, (int, float))
        or not math.isfinite(float(allowed_accuracy_drop))
        or not 0 <= allowed_accuracy_drop < 1
    ):
        raise ValueError("allowed_accuracy_drop must be finite and in [0, 1)")
    if (
        isinstance(allowed_evidence_use_drop, bool)
        or not isinstance(allowed_evidence_use_drop, (int, float))
        or not math.isfinite(float(allowed_evidence_use_drop))
        or not 0 <= allowed_evidence_use_drop < 1
    ):
        raise ValueError("allowed_evidence_use_drop must be finite and in [0, 1)")
    depths = tuple(sorted(validation_correctness[0]))
    if len(depths) < 2 or any(
        isinstance(depth, bool) or not isinstance(depth, int) or depth <= 0
        for depth in depths
    ):
        raise ValueError("each row must contain at least two positive integer depths")
    if any(tuple(sorted(row)) != depths for row in validation_correctness):
        raise ValueError("all validation rows must contain identical exit depths")
    if any(not isinstance(value, bool) for row in validation_correctness for value in row.values()):
        raise ValueError("correctness values must be booleans")
    evidence_accuracies = None
    if validation_evidence_use_correctness is not None:
        if len(validation_evidence_use_correctness) != len(validation_correctness):
            raise ValueError("evidence-use validation rows must align with task validation rows")
        if any(tuple(sorted(row)) != depths for row in validation_evidence_use_correctness):
            raise ValueError("all evidence-use rows must contain identical exit depths")
        if any(not isinstance(value, bool) for row in validation_evidence_use_correctness for value in row.values()):
            raise ValueError("evidence-use correctness values must be booleans")
        evidence_accuracies = {
            depth: sum(1 for row in validation_evidence_use_correctness if row[depth]) / len(validation_evidence_use_correctness)
            for depth in depths
        }

    accuracies = {
        depth: sum(1 for row in validation_correctness if row[depth]) / len(validation_correctness)
        for depth in depths
    }
    full_depth = depths[-1]
    baseline = accuracies[full_depth]
    evidence_baseline = None if evidence_accuracies is None else evidence_accuracies[full_depth]
    eligible = [
        depth for depth in depths
        if accuracies[depth] >= baseline - float(allowed_accuracy_drop)
        and (
            evidence_accuracies is None
            or evidence_accuracies[depth] >= evidence_baseline - float(allowed_evidence_use_drop)
        )
    ]
    selected = min(eligible) if eligible else full_depth
    return ExitCalibrationReport(
        selected_depth=selected,
        full_depth=full_depth,
        baseline_accuracy=baseline,
        selected_accuracy=accuracies[selected],
        allowed_accuracy_drop=float(allowed_accuracy_drop),
        relative_layer_savings=1.0 - selected / full_depth,
        sample_count=len(validation_correctness),
        per_depth_accuracy=accuracies,
        baseline_evidence_use_accuracy=evidence_baseline,
        selected_evidence_use_accuracy=(
            None if evidence_accuracies is None else evidence_accuracies[selected]
        ),
        per_depth_evidence_use_accuracy=evidence_accuracies,
    )
