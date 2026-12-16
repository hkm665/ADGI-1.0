"""Deterministic policy scaffold for adaptive execution over the 48-layer base.

This module decides whether a staged forward pass may halt. It does not train
or calibrate a halting model and is deliberately not wired into serving.
"""
from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class AdaptiveComputeSignals:
    """Measured signals supplied at a stage boundary; all scalar values are [0, 1]."""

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
            "task_complexity",
            "prediction_uncertainty",
            "prediction_stability",
            "representation_convergence",
            "evidence_sufficiency",
            "answerability",
            "budget_remaining_fraction",
            "source_reliability",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{name} must be a finite number in [0, 1]")
            if not math.isfinite(float(value)) or not 0.0 <= float(value) <= 1.0:
                raise ValueError(f"{name} must be a finite number in [0, 1]")
        if not isinstance(self.unresolved_conflict, bool):
            raise ValueError("unresolved_conflict must be a boolean")
        if not isinstance(self.out_of_distribution, bool):
            raise ValueError("out_of_distribution must be a boolean")
        if not isinstance(self.high_stakes_precision, bool):
            raise ValueError("high_stakes_precision must be a boolean")


@dataclass(frozen=True)
class AdaptiveComputeDecision:
    action: str
    current_layer: int
    next_layer_end: int | None
    required_minimum_depth: int
    reason: str
    requires_abstention_or_qualification: bool


@dataclass(frozen=True)
class AdaptiveComputePolicy:
    """Conservative staged halting policy; not a learned controller."""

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

    def __post_init__(self) -> None:
        for name in ("max_layers", "stage_size", "minimum_layers"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if self.max_layers % self.stage_size:
            raise ValueError("max_layers must be divisible by stage_size")
        if self.minimum_layers > self.max_layers or self.minimum_layers % self.stage_size:
            raise ValueError("minimum_layers must be a stage boundary within max_layers")
        for name in (
            "max_task_complexity",
            "max_prediction_uncertainty",
            "min_prediction_stability",
            "min_representation_convergence",
            "min_evidence_sufficiency",
            "min_source_reliability",
            "min_answerability",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{name} must be a finite number in [0, 1]")
            if not math.isfinite(float(value)) or not 0.0 <= float(value) <= 1.0:
                raise ValueError(f"{name} must be a finite number in [0, 1]")

    def decide(
        self,
        current_layer: int,
        signals: AdaptiveComputeSignals,
    ) -> AdaptiveComputeDecision:
        """Decide at a stage boundary; a completed full-depth pass is not incomplete."""
        signals.validate()
        if isinstance(current_layer, bool) or not isinstance(current_layer, int):
            raise ValueError("current_layer must be an integer")
        if current_layer <= 0 or current_layer > self.max_layers:
            raise ValueError("current_layer must be within (0, max_layers]")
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
        required_depth = self.max_layers if risky else self.minimum_layers
        needs_qualification = risky

        if current_layer >= self.max_layers:
            return AdaptiveComputeDecision(
                action="halt_max_depth",
                current_layer=current_layer,
                next_layer_end=None,
                required_minimum_depth=required_depth,
                reason="maximum_depth_reached",
                requires_abstention_or_qualification=needs_qualification,
            )

        if signals.budget_remaining_fraction <= 0.0:
            return AdaptiveComputeDecision(
                action="halt_budget",
                current_layer=current_layer,
                next_layer_end=None,
                required_minimum_depth=required_depth,
                reason="hard_compute_budget_exhausted",
                requires_abstention_or_qualification=(
                    needs_qualification or current_layer < required_depth
                ),
            )

        if current_layer < required_depth:
            return AdaptiveComputeDecision(
                action="continue",
                current_layer=current_layer,
                next_layer_end=min(current_layer + self.stage_size, self.max_layers),
                required_minimum_depth=required_depth,
                reason="minimum_depth_or_safety_floor_not_reached",
                requires_abstention_or_qualification=needs_qualification,
            )

        stable_enough = (
            signals.task_complexity <= self.max_task_complexity
            and signals.prediction_uncertainty <= self.max_prediction_uncertainty
            and signals.prediction_stability >= self.min_prediction_stability
            and signals.representation_convergence >= self.min_representation_convergence
        )
        if stable_enough and not risky:
            return AdaptiveComputeDecision(
                action="halt_early",
                current_layer=current_layer,
                next_layer_end=None,
                required_minimum_depth=required_depth,
                reason="low_complexity_and_stable_converged_state",
                requires_abstention_or_qualification=False,
            )

        return AdaptiveComputeDecision(
            action="continue",
            current_layer=current_layer,
            next_layer_end=min(current_layer + self.stage_size, self.max_layers),
            required_minimum_depth=required_depth,
            reason="signals_not_yet_sufficient_for_safe_early_exit",
            requires_abstention_or_qualification=needs_qualification,
        )
