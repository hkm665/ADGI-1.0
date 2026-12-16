"""Evidence-gated staged compute policy for ADGI's fixed 48-layer base.

This module emits a deterministic plan at layer-stage boundaries. It does not
mutate model architecture or execute/skip layers itself. Early exit is disabled
unless a model-matched calibration artifact is supplied by a trusted loader.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import re
from typing import Mapping

_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_SUPPORTED_DEPTHS = (16, 24, 32, 40, 48)


def _validate_unit(name: str, value: float) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number in [0, 1]")
    if not math.isfinite(float(value)) or not 0.0 <= float(value) <= 1.0:
        raise ValueError(f"{name} must be a finite number in [0, 1]")


def _validate_digest(name: str, value: str) -> None:
    if not isinstance(value, str) or not _SHA256.fullmatch(value):
        raise ValueError(f"{name} must be a lowercase SHA-256 digest")


@dataclass(frozen=True)
class AdaptiveComputeSignals:
    """Measured signals supplied at a stage boundary; scalar values are [0, 1]."""

    task_complexity: float
    prediction_uncertainty: float
    prediction_stability: float
    representation_convergence: float
    evidence_sufficiency: float
    answerability: float
    budget_remaining_fraction: float
    source_reliability: float = 1.0
    unresolved_conflict: bool = False
    out_of_distribution: bool = False
    high_stakes_precision: bool = False

    def validate(self) -> None:
        for name in (
            "task_complexity", "prediction_uncertainty", "prediction_stability",
            "representation_convergence", "evidence_sufficiency", "answerability",
            "budget_remaining_fraction", "source_reliability",
        ):
            _validate_unit(name, getattr(self, name))
        for name in ("unresolved_conflict", "out_of_distribution", "high_stakes_precision"):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"{name} must be a boolean")


@dataclass(frozen=True)
class AdaptiveComputeCalibration:
    """Quality evidence bound to one exact model and frozen benchmark.

    quality_lower_bounds must be conservative lower confidence bounds, not
    point estimates. The caller must load this object from a separately
    authenticated/approved artifact; digest shape validation here is not
    proof of authorship or independent custody.
    """

    model_fingerprint: str
    benchmark_sha256: str
    validation_report_sha256: str
    attestation_sha256: str
    quality_lower_bounds: Mapping[int, float]
    max_quality_regression: float

    def validate(self) -> None:
        for name in (
            "model_fingerprint", "benchmark_sha256",
            "validation_report_sha256", "attestation_sha256",
        ):
            _validate_digest(name, getattr(self, name))
        _validate_unit("max_quality_regression", self.max_quality_regression)
        if not isinstance(self.quality_lower_bounds, Mapping):
            raise ValueError("quality_lower_bounds must be a mapping")
        if 48 not in self.quality_lower_bounds:
            raise ValueError("calibration must include the 48-layer reference")
        if not set(self.quality_lower_bounds).issubset(_SUPPORTED_DEPTHS):
            raise ValueError("calibration contains an unsupported depth")
        for depth, score in self.quality_lower_bounds.items():
            if isinstance(depth, bool) or not isinstance(depth, int):
                raise ValueError("calibration depths must be integers")
            _validate_unit(f"quality_lower_bounds[{depth}]", score)


@dataclass(frozen=True)
class AdaptiveComputeDecision:
    action: str
    current_layer: int
    next_layer_end: int | None
    required_minimum_depth: int
    reason: str
    requires_abstention_or_qualification: bool
    calibration_attestation_sha256: str | None = None


@dataclass(frozen=True)
class AdaptiveComputePolicy:
    """Conservative staged policy; not a learned halting controller."""

    max_layers: int = 48
    stage_size: int = 8
    minimum_layers: int = 16
    max_task_complexity: float = 0.35
    max_prediction_uncertainty: float = 0.20
    min_prediction_stability: float = 0.90
    min_representation_convergence: float = 0.90
    min_evidence_sufficiency: float = 0.80
    min_source_reliability: float = 0.75
    min_answerability: float = 0.90
    # Explicitly opt-in support for small non-canonical smoke/unit-test models.
    allow_noncanonical_depth: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.allow_noncanonical_depth, bool):
            raise ValueError("allow_noncanonical_depth must be a boolean")
        if (isinstance(self.max_layers, bool) or not isinstance(self.max_layers, int)
                or self.max_layers <= 0):
            raise ValueError("max_layers must be a positive integer")
        if self.max_layers != 48 and not self.allow_noncanonical_depth:
            raise ValueError("ADGI canonical physical base is fixed at exactly 48 layers")
        for name in ("stage_size", "minimum_layers"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if self.max_layers % self.stage_size:
            raise ValueError("max_layers must be divisible by stage_size")
        if self.minimum_layers > self.max_layers or self.minimum_layers % self.stage_size:
            raise ValueError("minimum_layers must be a stage boundary within max_layers")
        for name in (
            "max_task_complexity", "max_prediction_uncertainty",
            "min_prediction_stability", "min_representation_convergence",
            "min_evidence_sufficiency", "min_source_reliability", "min_answerability",
        ):
            _validate_unit(name, getattr(self, name))

    def _required_depth(self, signals: AdaptiveComputeSignals) -> int:
        demand = max(signals.task_complexity, signals.prediction_uncertainty)
        if demand <= 0.20:
            return 16
        if demand <= 0.40:
            return 24
        if demand <= 0.60:
            return 32
        if demand <= 0.80:
            return 40
        return 48

    def decide(
        self,
        current_layer: int,
        signals: AdaptiveComputeSignals,
        *,
        model_fingerprint: str | None = None,
        calibration: AdaptiveComputeCalibration | None = None,
    ) -> AdaptiveComputeDecision:
        """Decide at a stage boundary; absent/mismatched calibration means 48 layers."""
        signals.validate()
        if isinstance(current_layer, bool) or not isinstance(current_layer, int):
            raise ValueError("current_layer must be an integer")
        if current_layer <= 0 or current_layer > self.max_layers:
            raise ValueError(f"current_layer must be within (0, {self.max_layers}]")
        if current_layer % self.stage_size:
            raise ValueError("decisions are only valid at configured stage boundaries")

        risky = (
            signals.unresolved_conflict
            or signals.out_of_distribution
            or signals.evidence_sufficiency < self.min_evidence_sufficiency
            or signals.source_reliability < self.min_source_reliability
            or signals.answerability < self.min_answerability
            or signals.high_stakes_precision
        )
        if risky:
            required_depth = self.max_layers
        elif self.max_layers == 48:
            required_depth = max(self.minimum_layers, self._required_depth(signals))
        else:
            demand = max(signals.task_complexity, signals.prediction_uncertainty)
            fraction = (
                1.0 / 3.0 if demand <= 0.20 else
                0.5 if demand <= 0.40 else
                2.0 / 3.0 if demand <= 0.60 else
                5.0 / 6.0 if demand <= 0.80 else 1.0
            )
            scaled = int(self.max_layers * fraction + 0.999999)
            aligned = ((scaled + self.stage_size - 1) // self.stage_size) * self.stage_size
            required_depth = min(self.max_layers, max(self.minimum_layers, aligned))
        attestation = None
        calibrated = False
        if calibration is not None and self.max_layers == 48:
            calibration.validate()
            if model_fingerprint is not None:
                _validate_digest("model_fingerprint", model_fingerprint)
            if model_fingerprint == calibration.model_fingerprint:
                attestation = calibration.attestation_sha256
                reference = float(calibration.quality_lower_bounds[48])
                score = calibration.quality_lower_bounds.get(current_layer)
                calibrated = (
                    score is not None
                    and reference - float(score) <= calibration.max_quality_regression
                )

        if current_layer >= self.max_layers:
            return AdaptiveComputeDecision(
                "halt_max_depth", current_layer, None, required_depth,
                "maximum_depth_reached", risky, attestation,
            )

        if signals.budget_remaining_fraction <= 0.0:
            return AdaptiveComputeDecision(
                "halt_budget", current_layer, None, required_depth,
                "hard_compute_budget_exhausted",
                True, attestation,
            )

        if risky:
            reason = "safety_or_evidence_gate_requires_full_depth"
        elif current_layer < required_depth:
            reason = "complexity_depth_floor_not_reached"
        elif calibration is None:
            reason = "no_calibration_use_full_depth"
        elif not calibrated:
            reason = "calibration_missing_mismatched_or_quality_regression"
        else:
            stable = (
                signals.task_complexity <= self.max_task_complexity
                and signals.prediction_uncertainty <= self.max_prediction_uncertainty
                and signals.prediction_stability >= self.min_prediction_stability
                and signals.representation_convergence >= self.min_representation_convergence
            )
            if stable:
                return AdaptiveComputeDecision(
                    "halt_early", current_layer, None, required_depth,
                    "stable_state_and_matched_calibration_passed", False, attestation,
                )
            reason = "convergence_signals_not_sufficient"

        return AdaptiveComputeDecision(
            "continue", current_layer, min(current_layer + self.stage_size, self.max_layers),
            required_depth, reason, risky, attestation,
        )
