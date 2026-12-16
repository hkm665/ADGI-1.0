"""Staged adaptive execution and multi-exit training for ADGI's native Transformer.

The executor is opt-in and research-only. It uses existing parameterized blocks;
it does not mutate model depth or change the default forward/generate path.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from typing import Any

from .adaptive_compute import (
    AdaptiveComputeCalibration,
    AdaptiveComputeDecision,
    AdaptiveComputePolicy,
    AdaptiveComputeSignals,
)

try:
    import torch
    from torch.nn import functional as F
except ImportError:  # pragma: no cover - optional dependency
    torch = None
    F = None


@dataclass(frozen=True)
class TrustedRuntimeEvidence:
    """Evidence signals from the trusted retrieval/runtime layer, never model prose."""

    sufficiency: float
    answerability: float
    source_reliability: float = 1.0
    unresolved_conflict: bool = False
    out_of_distribution: bool = False
    high_stakes_precision: bool = False

    def validate(self) -> None:
        for name in ("sufficiency", "answerability", "source_reliability"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{name} must be a finite number in [0, 1]")
            if not math.isfinite(float(value)) or not 0 <= float(value) <= 1:
                raise ValueError(f"{name} must be a finite number in [0, 1]")
        if not isinstance(self.unresolved_conflict, bool):
            raise ValueError("unresolved_conflict must be boolean")
        if not isinstance(self.out_of_distribution, bool):
            raise ValueError("out_of_distribution must be boolean")
        if not isinstance(self.high_stakes_precision, bool):
            raise ValueError("high_stakes_precision must be boolean")


@dataclass(frozen=True)
class AdaptiveStageAudit:
    layer_end: int
    task_complexity: float
    prediction_uncertainty: float
    prediction_stability: float
    representation_convergence: float
    evidence_sufficiency: float
    answerability: float
    budget_remaining_fraction: float
    source_reliability: float
    unresolved_conflict: bool
    out_of_distribution: bool
    high_stakes_precision: bool
    decision: str
    reason: str
    halting_probability: float | None = None


def compute_model_fingerprint(model: Any) -> str:
    """Hash the exact model config and state_dict for calibration binding.

    Compute once when loading a model and pass the result to adaptive_forward;
    do not recompute the full 48-layer hash on every request.
    """
    if torch is None:
        raise RuntimeError("compute_model_fingerprint requires PyTorch")
    config = getattr(model, "config", None)
    if config is None or not hasattr(model, "state_dict"):
        raise TypeError("model must expose config and state_dict()")
    config_data = config.to_dict() if hasattr(config, "to_dict") else vars(config)
    digest = hashlib.sha256()
    digest.update(json.dumps(config_data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8"))
    for name, value in sorted(model.state_dict().items(), key=lambda item: item[0]):
        if not torch.is_tensor(value):
            raise TypeError(f"model state entry {name!r} is not a tensor")
        tensor = value.detach().to(device="cpu").contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(tensor.dtype).encode("ascii"))
        digest.update(json.dumps(list(tensor.shape), separators=(",", ":")).encode("ascii"))
        # Flatten first so scalar parameters (for example LCSI gates) are hashable too.
        raw = tensor.reshape(-1).view(torch.uint8)
        # Stream bounded chunks; NumPy is intentionally not required by CPU CI.
        for offset in range(0, raw.numel(), 1 << 20):
            digest.update(bytes(raw[offset : offset + (1 << 20)].tolist()))
    return digest.hexdigest()


def _normalized_entropy(logits: "torch.Tensor") -> float:
    probs = torch.softmax(logits.detach().float(), dim=-1)
    entropy = -(probs * probs.clamp_min(1e-12).log()).sum(dim=-1)
    denom = math.log(max(int(logits.shape[-1]), 2))
    return float((entropy.mean() / denom).clamp(0, 1).item())


def _prediction_stability(previous: "torch.Tensor | None", current: "torch.Tensor") -> float:
    if previous is None:
        return 0.0
    p = torch.softmax(previous.detach().float(), dim=-1)
    q = torch.softmax(current.detach().float(), dim=-1)
    # Mean total-variation agreement over batch and positions.
    return float((1.0 - 0.5 * (p - q).abs().sum(dim=-1).mean()).clamp(0, 1).item())


def _representation_convergence(
    previous: "torch.Tensor | None", current: "torch.Tensor"
) -> float:
    if previous is None:
        return 0.0
    a = previous.detach().float().reshape(-1, previous.shape[-1])
    b = current.detach().float().reshape(-1, current.shape[-1])
    cosine = F.cosine_similarity(a, b, dim=-1).mean()
    return float(cosine.clamp(0, 1).item())


def _exit_logits(model: Any, hidden: "torch.Tensor") -> "torch.Tensor":
    # The staged executor always requests pre-final-norm states so a bounded
    # refinement pass can reuse the same hidden representation.
    return model.lm_head(model.final_norm(hidden))


def adaptive_forward(
    model: Any,
    input_ids: "torch.Tensor",
    *,
    attention_mask: "torch.Tensor | None" = None,
    context_input_ids: "torch.Tensor | None" = None,
    context_type_ids: "torch.Tensor | None" = None,
    context_attention_mask: "torch.Tensor | None" = None,
    position_ids: "torch.Tensor | None" = None,
    cognitive_state_vectors: "torch.Tensor | None" = None,
    cognitive_state_mask: "torch.Tensor | None" = None,
    cognitive_state_mode: str = "pooled",
    policy: AdaptiveComputePolicy | None = None,
    task_complexity: float = 1.0,
    trusted_evidence: TrustedRuntimeEvidence | None = None,
    budget_remaining_fraction: float = 1.0,
    max_refinement_passes: int = 0,
    refinement_layers: int | None = None,
    max_executed_layers: int | None = None,
    halting_controller: Any | None = None,
    halt_probability_threshold: float = 0.90,
    calibration: AdaptiveComputeCalibration | None = None,
    model_fingerprint: str | None = None,
    allow_early_exit: bool = False,
) -> dict[str, Any]:
    """Run staged inference, returning logits and an auditable decision trace.

    Safety defaults intentionally force full depth: absent trusted evidence is
    treated as insufficient, and absent task analysis is treated as complex.
    """
    if torch is None:
        raise RuntimeError("adaptive_forward requires PyTorch")
    if input_ids.ndim != 2 or input_ids.shape[1] == 0:
        raise ValueError("input_ids must be non-empty [batch, sequence]")
    if not hasattr(model, "forward_layer_range"):
        raise TypeError("model must expose forward_layer_range")
    if model.training:
        raise ValueError("adaptive_forward is inference-only; call model.eval() first")
    cfg = model.config
    # Bound the default refinement pass for small test/research models while
    # preserving strict validation for explicit caller-provided depths.
    if refinement_layers is None:
        refinement_layers = min(8, cfg.n_layers)
    active_policy = policy or AdaptiveComputePolicy(
        max_layers=cfg.n_layers,
        stage_size=8 if cfg.n_layers % 8 == 0 else 1,
        minimum_layers=min(cfg.n_layers, 16 if cfg.n_layers % 8 == 0 else cfg.n_layers),
        allow_noncanonical_depth=(cfg.n_layers != 48),
    )
    if active_policy.max_layers != cfg.n_layers:
        raise ValueError("policy max_layers must equal model.config.n_layers")
    if isinstance(task_complexity, bool) or not math.isfinite(float(task_complexity)) or not 0 <= task_complexity <= 1:
        raise ValueError("task_complexity must be finite and in [0, 1]")
    if not isinstance(allow_early_exit, bool):
        raise ValueError("allow_early_exit must be a boolean")
    if allow_early_exit and halting_controller is not None and getattr(halting_controller, "training", False):
        raise ValueError("halting controller must be in eval mode for calibrated inference")
    if (
        isinstance(halt_probability_threshold, bool)
        or not math.isfinite(float(halt_probability_threshold))
        or not 0 <= halt_probability_threshold <= 1
    ):
        raise ValueError("halt_probability_threshold must be finite and in [0, 1]")
    if isinstance(budget_remaining_fraction, bool) or not math.isfinite(float(budget_remaining_fraction)) or not 0 <= budget_remaining_fraction <= 1:
        raise ValueError("budget_remaining_fraction must be finite and in [0, 1]")
    if max_executed_layers is not None and (
        isinstance(max_executed_layers, bool)
        or not isinstance(max_executed_layers, int)
        or max_executed_layers <= 0
    ):
        raise ValueError("max_executed_layers must be a positive integer when set")
    evidence = trusted_evidence or TrustedRuntimeEvidence(
        sufficiency=0.0, answerability=0.0, source_reliability=0.0,
        unresolved_conflict=False, out_of_distribution=True,
    )
    evidence.validate()

    calibrated = None
    if calibration is not None and isinstance(model_fingerprint, str):
        try:
            calibration.validate()
            if model_fingerprint == calibration.model_fingerprint:
                calibrated = calibration
        except (TypeError, ValueError):
            calibrated = None

    if isinstance(max_refinement_passes, bool) or not isinstance(max_refinement_passes, int) or not 0 <= max_refinement_passes <= 2:
        raise ValueError("max_refinement_passes must be an integer in [0, 2]")
    if isinstance(refinement_layers, bool) or not isinstance(refinement_layers, int) or not 1 <= refinement_layers <= cfg.n_layers:
        raise ValueError("refinement_layers must be an integer within model depth")
    if cognitive_state_vectors is None and cognitive_state_mode != "pooled":
        raise ValueError("non-default cognitive_state_mode requires cognitive state vectors")
    if input_ids.device != model.token_embedding.weight.device:
        raise ValueError("input_ids must be on the model device")
    if attention_mask is not None and attention_mask.shape != input_ids.shape:
        raise ValueError("attention_mask must match input_ids")
    if context_input_ids is None:
        if context_type_ids is not None or context_attention_mask is not None:
            raise ValueError("context_type_ids/context_attention_mask require context_input_ids")
        hidden = model.token_embedding(input_ids)
    else:
        if context_input_ids.ndim != 2 or context_input_ids.shape[0] != input_ids.shape[0]:
            raise ValueError("context_input_ids must be [batch, context_sequence]")
        if context_type_ids is None or context_type_ids.shape != context_input_ids.shape:
            raise ValueError("context_type_ids must match context_input_ids")
        if context_input_ids.device != input_ids.device or context_type_ids.device != input_ids.device:
            raise ValueError("context tensors must be on the input device")
        if context_input_ids.numel() and (
            context_input_ids.min() < 0 or context_input_ids.max() >= cfg.vocab_size
        ):
            raise ValueError("context token ID outside vocabulary")
        if context_type_ids.numel() and (
            context_type_ids.min() < 0 or context_type_ids.max() >= cfg.context_types
        ):
            raise ValueError("context type ID outside configured channels")
        context = model.token_embedding(context_input_ids) + model.context_type_embedding(context_type_ids)
        hidden = torch.cat((context, model.token_embedding(input_ids)), dim=1)
        if context_attention_mask is not None and context_attention_mask.shape != context_input_ids.shape:
            raise ValueError("context_attention_mask must match context_input_ids")
        if context_attention_mask is not None and context_attention_mask.device != input_ids.device:
            raise ValueError("context_attention_mask must be on the input device")
        if attention_mask is not None:
            context_mask = context_attention_mask if context_attention_mask is not None else torch.ones(
                context_input_ids.shape, device=input_ids.device, dtype=attention_mask.dtype
            )
            attention_mask = torch.cat((context_mask.to(attention_mask.dtype), attention_mask), dim=1)
        elif context_attention_mask is not None:
            attention_mask = torch.cat((
                context_attention_mask.to(torch.long),
                torch.ones(input_ids.shape, device=input_ids.device, dtype=torch.long),
            ), dim=1)
    if hidden.shape[1] > cfg.max_seq_len:
        raise ValueError("combined context/input sequence exceeds max_seq_len")
    if position_ids is not None:
        if position_ids.ndim == 1 and position_ids.shape[0] != hidden.shape[1]:
            raise ValueError("position_ids must cover combined context/input sequence")
        if position_ids.ndim == 2 and position_ids.shape != hidden.shape[:2]:
            raise ValueError("batched position_ids must cover combined context/input sequence")
    total_layer_budget = (
        cfg.n_layers + max_refinement_passes * refinement_layers
        if max_executed_layers is None
        else max_executed_layers
    )
    fraction_cap = int(cfg.n_layers * budget_remaining_fraction)
    budget_cap = min(total_layer_budget, fraction_cap, cfg.n_layers)
    budget_cap = (budget_cap // active_policy.stage_size) * active_policy.stage_size
    if budget_cap < active_policy.stage_size:
        decision = AdaptiveComputeDecision(
            action="halt_budget",
            current_layer=0,
            next_layer_end=None,
            required_minimum_depth=active_policy.minimum_layers,
            reason="compute_budget_below_one_complete_stage",
            requires_abstention_or_qualification=True,
        )
        return {
            "logits": None,
            "executed_layers": 0,
            "base_executed_layers": 0,
            "total_layers": cfg.n_layers,
            "configured_base_layer_budget": budget_cap,
            "configured_total_layer_budget": total_layer_budget,
            "early_exit": False,
            "incomplete": True,
            "requires_abstention_or_qualification": True,
            "decision": decision,
            "audit": (),
            "refinement_passes": 0,
            "refinement_audit": (),
        }
    previous_logits = None
    previous_hidden = None
    audit: list[AdaptiveStageAudit] = []
    decisions: list[AdaptiveComputeDecision] = []
    last_logits = None
    executed = 0

    for layer_end in range(active_policy.stage_size, budget_cap + 1, active_policy.stage_size):
        result = model.forward_layer_range(
            hidden,
            layer_start=executed,
            layer_end=layer_end,
            attention_mask=attention_mask,
            cognitive_state_vectors=cognitive_state_vectors,
            cognitive_state_mask=cognitive_state_mask,
            cognitive_state_mode=cognitive_state_mode,
            position_ids=position_ids,
            apply_final_norm=False,
        )
        hidden = result["hidden_states"]
        is_final = bool(result["is_final_range"])
        logits = _exit_logits(model, hidden)
        signals = AdaptiveComputeSignals(
            task_complexity=float(task_complexity),
            prediction_uncertainty=_normalized_entropy(logits[:, -1:, :]),
            prediction_stability=_prediction_stability(
                None if previous_logits is None else previous_logits[:, -1:, :],
                logits[:, -1:, :],
            ),
            representation_convergence=_representation_convergence(
                None if previous_hidden is None else previous_hidden[:, -1:, :],
                hidden[:, -1:, :],
            ),
            evidence_sufficiency=float(evidence.sufficiency),
            answerability=float(evidence.answerability),
            source_reliability=float(evidence.source_reliability),
            budget_remaining_fraction=(
                max(0.0, (budget_cap - layer_end) / cfg.n_layers)
            ),
            unresolved_conflict=evidence.unresolved_conflict,
            out_of_distribution=evidence.out_of_distribution,
            high_stakes_precision=evidence.high_stakes_precision,
        )
        decision = active_policy.decide(
            layer_end, signals,
            model_fingerprint=model_fingerprint if calibrated is not None else None,
            calibration=calibrated,
        )
        halt_probability = None
        if decision.action == "halt_early" and (
            not allow_early_exit or halting_controller is None or calibrated is None
        ):
            decision = AdaptiveComputeDecision(
                action="continue",
                current_layer=layer_end,
                next_layer_end=min(layer_end + active_policy.stage_size, budget_cap),
                required_minimum_depth=decision.required_minimum_depth,
                reason="early_exit_disabled_until_calibration_gate",
                requires_abstention_or_qualification=False,
            )
        if decision.action == "halt_early" and allow_early_exit and halting_controller is not None:
            features = torch.tensor([[
                signals.task_complexity,
                signals.prediction_uncertainty,
                signals.prediction_stability,
                signals.representation_convergence,
                signals.evidence_sufficiency,
                signals.answerability,
                signals.budget_remaining_fraction,
                signals.source_reliability,
                float(signals.unresolved_conflict),
                float(signals.out_of_distribution),
                float(signals.high_stakes_precision),
            ]], device=input_ids.device, dtype=model.token_embedding.weight.dtype)
            try:
                parameter = next(halting_controller.parameters())
                with torch.no_grad():
                    controller_logits = halting_controller(
                        features.to(device=parameter.device, dtype=parameter.dtype)
                    )
                if controller_logits.numel() == 1 and torch.isfinite(controller_logits).all().item():
                    halt_probability = float(torch.sigmoid(controller_logits.reshape(-1)[0]).item())
            except (StopIteration, RuntimeError, TypeError, ValueError):
                halt_probability = None
            if halt_probability is None or halt_probability < halt_probability_threshold:
                decision = AdaptiveComputeDecision(
                    action="continue",
                    current_layer=layer_end,
                    next_layer_end=min(layer_end + active_policy.stage_size, budget_cap),
                    required_minimum_depth=decision.required_minimum_depth,
                    reason="learned_halting_gate_not_calibrated_or_below_threshold",
                    requires_abstention_or_qualification=False,
                )
        if (
            layer_end == budget_cap
            and budget_cap < cfg.n_layers
            and decision.action == "continue"
        ):
            decision = AdaptiveComputeDecision(
                action="halt_budget",
                current_layer=layer_end,
                next_layer_end=None,
                required_minimum_depth=decision.required_minimum_depth,
                reason="configured_layer_budget_exhausted",
                requires_abstention_or_qualification=True,
            )
        decisions.append(decision)
        audit.append(AdaptiveStageAudit(
            layer_end=layer_end,
            task_complexity=signals.task_complexity,
            prediction_uncertainty=signals.prediction_uncertainty,
            prediction_stability=signals.prediction_stability,
            representation_convergence=signals.representation_convergence,
            evidence_sufficiency=signals.evidence_sufficiency,
            answerability=signals.answerability,
            budget_remaining_fraction=signals.budget_remaining_fraction,
            source_reliability=signals.source_reliability,
            unresolved_conflict=signals.unresolved_conflict,
            out_of_distribution=signals.out_of_distribution,
            high_stakes_precision=signals.high_stakes_precision,
            decision=decision.action,
            reason=decision.reason,
            halting_probability=halt_probability,
        ))
        last_logits = logits
        executed = layer_end
        if decision.action in ("halt_early", "halt_budget", "halt_max_depth"):
            break
        previous_logits = logits
        previous_hidden = hidden

    final_decision = decisions[-1]
    refinement_count = 0
    refinement_audit = []
    should_refine = (
        max_refinement_passes > 0
        and (
            evidence.unresolved_conflict
            or evidence.out_of_distribution
            or evidence.sufficiency < active_policy.min_evidence_sufficiency
            or evidence.source_reliability < active_policy.min_source_reliability
            or evidence.answerability < active_policy.min_answerability
            or evidence.high_stakes_precision
        )
        and final_decision.action == "halt_max_depth"
        and total_layer_budget - executed >= refinement_layers
    )
    while (
        should_refine
        and refinement_count < max_refinement_passes
        and total_layer_budget - executed - refinement_count * refinement_layers >= refinement_layers
    ):
        refine_start = cfg.n_layers - refinement_layers
        refined = model.forward_layer_range(
            hidden,
            layer_start=refine_start,
            layer_end=cfg.n_layers,
            attention_mask=attention_mask,
            cognitive_state_vectors=cognitive_state_vectors,
            cognitive_state_mask=cognitive_state_mask,
            cognitive_state_mode=cognitive_state_mode,
            position_ids=position_ids,
            apply_final_norm=False,
        )
        hidden = refined["hidden_states"]
        last_logits = _exit_logits(model, hidden)
        refinement_count += 1
        refinement_audit.append({
            "pass": refinement_count,
            "reused_layer_start": refine_start,
            "reused_layer_end": cfg.n_layers,
            "reason": "trusted_evidence_risk_or_conflict",
        })
    return {
        # Partial-depth logits are never exposed as an answer when the hard
        # budget ended before a complete calibrated exit/full-depth result.
        "logits": None if final_decision.action == "halt_budget" else last_logits,
        "executed_layers": executed + refinement_count * refinement_layers,
        "base_executed_layers": executed,
        "total_layers": cfg.n_layers,
        "configured_base_layer_budget": budget_cap,
        "configured_total_layer_budget": total_layer_budget,
        "early_exit": final_decision.action == "halt_early",
        "incomplete": final_decision.action == "halt_budget",
        "requires_abstention_or_qualification": (
            final_decision.requires_abstention_or_qualification
        ),
        "decision": final_decision,
        "audit": tuple(audit),
        "refinement_passes": refinement_count,
        "refinement_audit": tuple(refinement_audit),
    }


def multi_exit_training_forward(
    model: Any,
    input_ids: "torch.Tensor",
    labels: "torch.Tensor",
    *,
    attention_mask: "torch.Tensor | None" = None,
    stage_size: int = 8,
    exit_loss_weights: tuple[float, ...] | None = None,
    distillation_coefficient: float = 0.0,
    cognitive_state_vectors: "torch.Tensor | None" = None,
    cognitive_state_mask: "torch.Tensor | None" = None,
    cognitive_state_mode: str = "pooled",
    context_input_ids: "torch.Tensor | None" = None,
    context_type_ids: "torch.Tensor | None" = None,
    context_attention_mask: "torch.Tensor | None" = None,
    position_ids: "torch.Tensor | None" = None,
) -> dict[str, Any]:
    """Compute deep-supervision losses at every stage boundary.

    All exits share final_norm and lm_head, avoiding six independent large
    vocabulary heads. The full-depth exit is always included.
    """
    if torch is None:
        raise RuntimeError("multi_exit_training_forward requires PyTorch")
    if input_ids.ndim != 2 or labels.shape != input_ids.shape:
        raise ValueError("input_ids and labels must share [batch, sequence] shape")
    if isinstance(stage_size, bool) or not isinstance(stage_size, int) or stage_size <= 0:
        raise ValueError("stage_size must be a positive integer")
    if (
        isinstance(distillation_coefficient, bool)
        or not math.isfinite(float(distillation_coefficient))
        or distillation_coefficient < 0
    ):
        raise ValueError("distillation_coefficient must be finite and non-negative")
    cfg = model.config
    if cfg.n_layers % stage_size:
        raise ValueError("stage_size must divide model layer count")
    if cognitive_state_vectors is None and cognitive_state_mode != "pooled":
        raise ValueError("non-default cognitive_state_mode requires cognitive state vectors")
    if attention_mask is not None and attention_mask.shape != input_ids.shape:
        raise ValueError("attention_mask must match input_ids")
    if context_input_ids is None:
        if context_type_ids is not None or context_attention_mask is not None:
            raise ValueError("context_type_ids/context_attention_mask require context_input_ids")
        hidden = model.token_embedding(input_ids)
        combined_labels = labels
    else:
        if context_input_ids.ndim != 2 or context_input_ids.shape[0] != input_ids.shape[0]:
            raise ValueError("context_input_ids must be [batch, context_sequence]")
        if context_type_ids is None or context_type_ids.shape != context_input_ids.shape:
            raise ValueError("context_type_ids must match context_input_ids")
        if context_input_ids.device != input_ids.device or context_type_ids.device != input_ids.device:
            raise ValueError("context tensors must be on the input device")
        if context_input_ids.numel() and (
            context_input_ids.min() < 0 or context_input_ids.max() >= cfg.vocab_size
        ):
            raise ValueError("context token ID outside vocabulary")
        if context_type_ids.numel() and (
            context_type_ids.min() < 0 or context_type_ids.max() >= cfg.context_types
        ):
            raise ValueError("context type ID outside configured channels")
        context = model.token_embedding(context_input_ids) + model.context_type_embedding(context_type_ids)
        hidden = torch.cat((context, model.token_embedding(input_ids)), dim=1)
        combined_labels = torch.cat((
            torch.full(
                context_input_ids.shape, -100, device=labels.device, dtype=labels.dtype
            ),
            labels,
        ), dim=1)
        if context_attention_mask is not None and context_attention_mask.shape != context_input_ids.shape:
            raise ValueError("context_attention_mask must match context_input_ids")
        if context_attention_mask is not None and context_attention_mask.device != input_ids.device:
            raise ValueError("context_attention_mask must be on the input device")
        if attention_mask is not None:
            context_mask = context_attention_mask if context_attention_mask is not None else torch.ones(
                context_input_ids.shape, device=input_ids.device, dtype=attention_mask.dtype
            )
            attention_mask = torch.cat((context_mask.to(attention_mask.dtype), attention_mask), dim=1)
        elif context_attention_mask is not None:
            attention_mask = torch.cat((
                context_attention_mask.to(torch.long),
                torch.ones(input_ids.shape, device=input_ids.device, dtype=torch.long),
            ), dim=1)
    if hidden.shape[1] > cfg.max_seq_len:
        raise ValueError("combined context/input sequence exceeds max_seq_len")
    if position_ids is not None:
        if position_ids.ndim == 1 and position_ids.shape[0] != hidden.shape[1]:
            raise ValueError("position_ids must cover combined context/input sequence")
        if position_ids.ndim == 2 and position_ids.shape != hidden.shape[:2]:
            raise ValueError("batched position_ids must cover combined context/input sequence")
    exits = []
    start = 0
    for end in range(stage_size, cfg.n_layers + 1, stage_size):
        result = model.forward_layer_range(
            hidden, layer_start=start, layer_end=end, attention_mask=attention_mask,
            cognitive_state_vectors=cognitive_state_vectors,
            cognitive_state_mask=cognitive_state_mask,
            cognitive_state_mode=cognitive_state_mode,
            position_ids=position_ids,
            apply_final_norm=False,
        )
        hidden = result["hidden_states"]
        logits = _exit_logits(model, hidden)
        shifted_logits = logits[:, :-1, :].contiguous().reshape(-1, logits.shape[-1])
        shifted_labels = combined_labels[:, 1:].contiguous().reshape(-1)
        if attention_mask is not None:
            shifted_mask = attention_mask[:, 1:].contiguous().reshape(-1).bool()
            shifted_labels = shifted_labels.masked_fill(~shifted_mask, -100)
        if not torch.any(shifted_labels != -100):
            raise ValueError("each exit must have at least one valid next-token target")
        loss = F.cross_entropy(shifted_logits, shifted_labels, ignore_index=-100)
        exits.append({"layer_end": end, "logits": logits, "loss": loss})
        start = end

    teacher_logits = exits[-1]["logits"].detach()
    for item in exits[:-1]:
        student_log_probs = F.log_softmax(
            item["logits"][:, :-1, :].float(), dim=-1
        )
        teacher_probs = F.softmax(teacher_logits[:, :-1, :].float(), dim=-1)
        per_token_kl = F.kl_div(
            student_log_probs, teacher_probs, reduction="none"
        ).sum(dim=-1)
        valid_targets = combined_labels[:, 1:] != -100
        if attention_mask is not None:
            valid_targets = valid_targets & attention_mask[:, 1:].bool()
        per_token_kl = per_token_kl.masked_select(valid_targets)
        item["distillation_loss"] = per_token_kl.mean()
    if exit_loss_weights is None:
        weights = tuple(1.0 / len(exits) for _ in exits)
    else:
        if len(exit_loss_weights) != len(exits):
            raise ValueError("exit_loss_weights must have one value per stage exit")
        if any(not math.isfinite(float(w)) or w < 0 for w in exit_loss_weights):
            raise ValueError("exit_loss_weights must be finite and non-negative")
        if sum(exit_loss_weights) <= 0:
            raise ValueError("exit_loss_weights must have positive sum")
        total = float(sum(exit_loss_weights))
        weights = tuple(float(w) / total for w in exit_loss_weights)
    supervised_loss = sum(w * item["loss"] for w, item in zip(weights, exits))
    distillation_loss = sum(
        w * item.get("distillation_loss", torch.zeros_like(item["loss"]))
        for w, item in zip(weights, exits)
    )
    expected_depth = sum(
        w * item["layer_end"] for w, item in zip(weights, exits)
    )
    total_loss = supervised_loss + float(distillation_coefficient) * distillation_loss
    return {
        "loss": total_loss,
        "supervised_loss": supervised_loss,
        "distillation_loss": distillation_loss,
        "expected_depth_fraction": expected_depth / cfg.n_layers,
        "exits": tuple(exits),
        "exit_loss_weights": weights,
    }
