"""Inference-only adaptive execution over the canonical 48-layer Transformer.

This runner reuses the model's existing layer objects. It never creates a
shallow copy of the network. Early exit is disabled unless an authenticated
model-matched quality calibration, a trained halting controller, and a
runtime signal provider are all supplied by the host.
"""
from __future__ import annotations

from typing import Any, Callable, Mapping

import torch

from .adaptive_compute import (
    AdaptiveComputeCalibration,
    AdaptiveComputePolicy,
    AdaptiveComputeSignals,
)
from .adaptive_controller import FEATURE_ORDER


SignalsProvider = Callable[[torch.Tensor, int], AdaptiveComputeSignals]


class AdaptiveExecutionRunner:
    """Execute real Transformer layer ranges and stop only at calibrated boundaries.

    The first implementation intentionally supports one request at a time.
    Signals must be computed from the actual current hidden state and trusted
    request/evidence metadata by the supplied provider. Missing or invalid
    signals, controller errors, absent calibration, or model mismatch all
    fall back to the full 48-layer path.
    """

    def __init__(
        self,
        *,
        policy: AdaptiveComputePolicy | None = None,
        signals_provider: SignalsProvider | None = None,
        controller: Any = None,
        controller_threshold: float | None = None,
        calibration: AdaptiveComputeCalibration | None = None,
        model_fingerprint: str | None = None,
    ) -> None:
        self.policy = policy or AdaptiveComputePolicy()
        self.signals_provider = signals_provider
        self.controller = controller
        self.controller_threshold = controller_threshold
        self.calibration = calibration
        self.model_fingerprint = model_fingerprint
        if controller is None:
            if controller_threshold is not None:
                raise ValueError("controller_threshold requires a trained controller")
        else:
            if not callable(controller):
                raise TypeError("controller must be callable")
            if (
                isinstance(controller_threshold, bool)
                or not isinstance(controller_threshold, (int, float))
                or not 0.0 < float(controller_threshold) < 1.0
            ):
                raise ValueError("controller_threshold must be in (0, 1)")
        if calibration is not None:
            calibration.validate()

    @staticmethod
    def _neutral_signals() -> AdaptiveComputeSignals:
        """No provider means full-depth only, not an automatic abstention."""
        return AdaptiveComputeSignals(
            task_complexity=0.5,
            prediction_uncertainty=0.5,
            prediction_stability=0.0,
            representation_convergence=0.0,
            evidence_sufficiency=1.0,
            answerability=1.0,
            budget_remaining_fraction=1.0,
            source_reliability=1.0,
        )

    @staticmethod
    def _conservative_signals() -> AdaptiveComputeSignals:
        return AdaptiveComputeSignals(
            task_complexity=1.0,
            prediction_uncertainty=1.0,
            prediction_stability=0.0,
            representation_convergence=0.0,
            evidence_sufficiency=0.0,
            answerability=0.0,
            budget_remaining_fraction=1.0,
            source_reliability=0.0,
            unresolved_conflict=True,
            out_of_distribution=True,
            high_stakes_precision=True,
        )

    def _controller_probability(self, signals: AdaptiveComputeSignals, device: torch.device) -> float:
        values = [float(getattr(signals, name)) for name in FEATURE_ORDER]
        features = torch.tensor([values], dtype=torch.float32, device=device)
        with torch.no_grad():
            logits = self.controller(features)
            if logits.shape != (1,) or not torch.isfinite(logits).all().item():
                raise ValueError("halting controller returned invalid logits")
            return float(torch.sigmoid(logits)[0].item())

    def __call__(
        self,
        model: Any,
        input_ids: torch.Tensor,
        *,
        attention_mask: torch.Tensor | None = None,
        context_input_ids: torch.Tensor | None = None,
        context_type_ids: torch.Tensor | None = None,
        context_attention_mask: torch.Tensor | None = None,
        cognitive_state_vectors: torch.Tensor | None = None,
        cognitive_state_mask: torch.Tensor | None = None,
        cognitive_state_mode: str = "pooled",
        position_ids: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        config = getattr(model, "config", None)
        if config is None or getattr(config, "n_layers", None) != 48:
            raise ValueError("adaptive execution requires the canonical 48-layer model")
        if model.training:
            raise ValueError("adaptive execution is inference-only; call model.eval() first")
        if not hasattr(model, "forward_layer_range") or not hasattr(model, "layers"):
            raise TypeError("model does not expose the native staged layer execution contract")
        if input_ids.ndim != 2 or input_ids.shape[0] != 1 or input_ids.shape[1] <= 0:
            raise ValueError("adaptive execution currently requires one non-empty [1, sequence] request")
        if input_ids.device != model.token_embedding.weight.device:
            raise ValueError("input_ids must be on the model device")
        if input_ids.dtype not in (torch.int32, torch.int64):
            raise ValueError("input_ids must use an integer dtype")

        hidden = model.token_embedding(input_ids)
        combined_mask = attention_mask
        if attention_mask is not None:
            if attention_mask.shape != input_ids.shape or attention_mask.device != input_ids.device:
                raise ValueError("attention_mask must match input_ids")
            if not torch.all((attention_mask == 0) | (attention_mask == 1)).item():
                raise ValueError("attention_mask must contain only zero/one values")

        if context_input_ids is not None:
            if context_type_ids is None:
                raise ValueError("context_type_ids are required with context_input_ids")
            if context_input_ids.ndim != 2 or context_input_ids.shape[0] != 1:
                raise ValueError("context_input_ids must have shape [1, context_sequence]")
            if context_type_ids.shape != context_input_ids.shape:
                raise ValueError("context_type_ids must match context_input_ids")
            if context_input_ids.device != input_ids.device or context_type_ids.device != input_ids.device:
                raise ValueError("context tensors must be on the input device")
            context_hidden = (
                model.token_embedding(context_input_ids)
                + model.context_type_embedding(context_type_ids)
            )
            if context_attention_mask is None:
                context_mask = torch.ones_like(context_input_ids, dtype=torch.long)
            else:
                if context_attention_mask.shape != context_input_ids.shape:
                    raise ValueError("context_attention_mask must match context_input_ids")
                if not torch.all((context_attention_mask == 0) | (context_attention_mask == 1)).item():
                    raise ValueError("context_attention_mask must contain only zero/one values")
                context_mask = context_attention_mask.to(dtype=torch.long)
            input_mask = (
                torch.ones_like(input_ids, dtype=torch.long)
                if attention_mask is None else attention_mask.to(dtype=torch.long)
            )
            combined_mask = torch.cat((context_mask, input_mask), dim=1)
            hidden = torch.cat((context_hidden, hidden), dim=1)
        elif context_type_ids is not None or context_attention_mask is not None:
            raise ValueError("context_type_ids/context_attention_mask require context_input_ids")

        if hidden.shape[1] > config.max_seq_len:
            raise ValueError("combined input/context sequence exceeds model max_seq_len")
        if position_ids is not None:
            expected = hidden.shape[:2]
            if position_ids.ndim == 1:
                valid_shape = position_ids.shape[0] == expected[1]
            elif position_ids.ndim == 2:
                valid_shape = position_ids.shape == expected
            else:
                valid_shape = False
            if not valid_shape or position_ids.device != input_ids.device:
                raise ValueError("position_ids must cover the combined sequence on the input device")

        # Missing prerequisites disable early exit but do not by themselves
        # imply the answer is unsafe. A failed runtime signal provider is treated
        # as high-risk and forces full depth plus qualification.
        early_exit_enabled = (
            self.signals_provider is not None
            and self.controller is not None
            and self.calibration is not None
            and self.model_fingerprint is not None
        )
        fallback_reason = None
        if self.signals_provider is None:
            fallback_reason = "runtime_signal_provider_missing"
        elif self.controller is None:
            fallback_reason = "trained_controller_missing"
        elif self.calibration is None or self.model_fingerprint is None:
            fallback_reason = "quality_calibration_or_model_fingerprint_missing"
        else:
            try:
                self.calibration.validate()
                if self.model_fingerprint != self.calibration.model_fingerprint:
                    early_exit_enabled = False
                    fallback_reason = "model_fingerprint_mismatch"
            except Exception:
                early_exit_enabled = False
                fallback_reason = "invalid_quality_calibration"

        decisions = []
        last_signals = self._neutral_signals()
        controller_probability = None
        last_decision = None
        current = 0
        while current < 48:
            end = min(current + self.policy.stage_size, 48)
            layer_result = model.forward_layer_range(
                hidden,
                layer_start=current,
                layer_end=end,
                attention_mask=combined_mask,
                cognitive_state_vectors=cognitive_state_vectors,
                cognitive_state_mask=cognitive_state_mask,
                cognitive_state_mode=cognitive_state_mode,
                position_ids=position_ids,
                apply_final_norm=(end == 48),
            )
            hidden = layer_result["hidden_states"]
            current = end

            signal_provider_failed = False
            if self.signals_provider is not None:
                try:
                    candidate_signals = self.signals_provider(hidden, current)
                    if not isinstance(candidate_signals, AdaptiveComputeSignals):
                        raise TypeError("signals_provider must return AdaptiveComputeSignals")
                    candidate_signals.validate()
                    last_signals = candidate_signals
                except Exception as exc:
                    signal_provider_failed = True
                    early_exit_enabled = False
                    fallback_reason = f"runtime_signal_provider_failure:{type(exc).__name__}"
                    last_signals = self._conservative_signals()
            else:
                last_signals = self._neutral_signals()

            controller_probability = None
            if early_exit_enabled and not signal_provider_failed:
                try:
                    controller_probability = self._controller_probability(
                        last_signals, hidden.device,
                    )
                except Exception as exc:
                    early_exit_enabled = False
                    fallback_reason = f"trained_controller_failure:{type(exc).__name__}"

            decision = self.policy.decide(
                current,
                last_signals,
                model_fingerprint=self.model_fingerprint if early_exit_enabled else None,
                calibration=self.calibration if early_exit_enabled else None,
            )
            last_decision = decision
            action = decision.action
            reason = decision.reason
            if action == "halt_early":
                if (
                    controller_probability is None
                    or controller_probability < float(self.controller_threshold)
                ):
                    action = "continue"
                    reason = "trained_controller_threshold_not_met"
                else:
                    final_hidden = hidden if layer_result["is_normalized"] else model.final_norm(hidden)
                    logits = model.lm_head(final_hidden)
                    decisions.append({
                        "layer": current, "action": "halt_early",
                        "reason": decision.reason,
                        "controller_halt_probability": controller_probability,
                    })
                    return {
                        "logits": logits,
                        "hidden_states": final_hidden,
                        "executed_layers": current,
                        "requested_depth": 48,
                        "exit_layer": current,
                        "action": "halt_early",
                        "decision_reason": decision.reason,
                        "requires_abstention_or_qualification": decision.requires_abstention_or_qualification,
                        "answer_eligible": not decision.requires_abstention_or_qualification,
                        "controller_halt_probability": controller_probability,
                        "decisions": decisions,
                        "fallback_reason": fallback_reason,
                    }
            if action == "halt_budget":
                decisions.append({
                    "layer": current, "action": action, "reason": decision.reason,
                })
                return {
                    "logits": None,
                    "hidden_states": None,
                    "executed_layers": current,
                    "requested_depth": 48,
                    "exit_layer": current,
                    "action": action,
                    "decision_reason": decision.reason,
                    "requires_abstention_or_qualification": True,
                    "answer_eligible": False,
                    "controller_halt_probability": controller_probability,
                    "decisions": decisions,
                    "fallback_reason": fallback_reason,
                }
            decisions.append({
                "layer": current, "action": action, "reason": reason,
                "controller_halt_probability": controller_probability,
            })

        # The 48-layer range already applied final_norm.
        logits = model.lm_head(hidden)
        return {
            "logits": logits,
            "hidden_states": hidden,
            "executed_layers": 48,
            "requested_depth": 48,
            "exit_layer": 48,
            "action": "halt_max_depth",
            "decision_reason": decisions[-1]["reason"] if decisions else "maximum_depth_reached",
            "requires_abstention_or_qualification": (
                last_decision.requires_abstention_or_qualification if last_decision is not None else False
            ),
            "answer_eligible": not (
                last_decision.requires_abstention_or_qualification if last_decision is not None else False
            ),
            "controller_halt_probability": controller_probability,
            "decisions": decisions,
            "fallback_reason": fallback_reason,
        }
