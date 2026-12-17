"""Pure, deterministic resource planning from explicit memory estimates.

This module performs no device discovery, tensor allocation, model loading or
training-state mutation. A separate adapter must supply fresh hardware budgets
and conservative/measured workload estimates.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass
from typing import Any


RESOURCE_PLAN_SCHEMA = "adgi-resource-plan-v1"


class ResourcePlannerError(ValueError):
    """Invalid hardware budget or workload memory estimate."""


def _require_int(name: str, value: Any, *, minimum: int = 0) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ResourcePlannerError(f"{name} must be an integer >= {minimum}")


def _require_bool(name: str, value: Any) -> None:
    if not isinstance(value, bool):
        raise ResourcePlannerError(f"{name} must be a boolean")


@dataclass(frozen=True)
class HardwareBudget:
    """Fresh resource snapshot; physical capacity is not the admission budget."""

    backend: str
    device_count: int
    total_vram_bytes: int
    free_vram_bytes: int
    host_total_bytes: int
    host_available_bytes: int
    vram_reserve_bytes: int = 0
    vram_reserve_fraction: float = 0.10
    host_reserve_bytes: int = 0
    host_reserve_fraction: float = 0.10

    def validate(self) -> None:
        if not isinstance(self.backend, str) or not self.backend.strip():
            raise ResourcePlannerError("backend must be a non-empty string")
        _require_int("device_count", self.device_count, minimum=1)
        for field in (
            "total_vram_bytes", "free_vram_bytes", "host_total_bytes",
            "host_available_bytes", "vram_reserve_bytes", "host_reserve_bytes",
        ):
            _require_int(field, getattr(self, field))
        if self.total_vram_bytes <= 0:
            raise ResourcePlannerError("total_vram_bytes must be positive")
        if self.free_vram_bytes > self.total_vram_bytes:
            raise ResourcePlannerError("free_vram_bytes cannot exceed total_vram_bytes")
        if self.host_available_bytes > self.host_total_bytes:
            raise ResourcePlannerError("host_available_bytes cannot exceed host_total_bytes")
        for field in ("vram_reserve_fraction", "host_reserve_fraction"):
            value = getattr(self, field)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ResourcePlannerError(f"{field} must be numeric")
            if not math.isfinite(float(value)) or not 0 <= float(value) < 1:
                raise ResourcePlannerError(f"{field} must be finite and in [0, 1)")

    @property
    def available_for_adgi_bytes(self) -> int:
        reserve = max(
            self.vram_reserve_bytes,
            math.ceil(self.total_vram_bytes * float(self.vram_reserve_fraction)),
        )
        return max(0, self.free_vram_bytes - reserve)

    @property
    def available_host_for_offload_bytes(self) -> int:
        reserve = max(
            self.host_reserve_bytes,
            math.ceil(self.host_total_bytes * float(self.host_reserve_fraction)),
        )
        return max(0, self.host_available_bytes - reserve)


@dataclass(frozen=True)
class WorkloadMemoryEstimate:
    """Explicit, workload-specific memory estimates for one active window.

    Per-sequence activation/KV estimates are for active_window_tokens. Offload
    byte counts are caller-selected policies; the planner never enables offload
    or changes precision by itself.
    """

    workload_type: str
    parameter_bytes: int
    gradient_bytes: int
    optimizer_state_bytes: int
    activation_bytes_per_sequence: int
    active_window_tokens: int
    requested_micro_batch: int
    requested_gradient_accumulation_steps: int = 1
    kv_cache_bytes_per_token_per_sequence: int = 0
    workspace_bytes: int = 0
    workspace_bytes_per_sequence: int = 0
    fragmentation_allowance_bytes: int = 0
    activation_checkpointing_enabled: bool = False
    allow_activation_checkpointing: bool = False
    activation_checkpointed_bytes_per_sequence: int | None = None
    parameter_offload_bytes: int = 0
    gradient_offload_bytes: int = 0
    optimizer_state_offload_bytes: int = 0
    host_staging_bytes: int = 0
    max_host_offload_bytes: int | None = None
    parameter_transfer_bytes_per_step: int = 0
    gradient_transfer_bytes_per_step: int = 0
    optimizer_transfer_bytes_per_step: int = 0
    target_tokens_per_update: int | None = None
    precision_policy: str = "fp32"

    def validate(self) -> None:
        if self.workload_type not in {"inference", "full_pretraining", "adapter_finetuning"}:
            raise ResourcePlannerError("unsupported workload_type")
        integer_fields = (
            "parameter_bytes", "gradient_bytes", "optimizer_state_bytes",
            "activation_bytes_per_sequence", "active_window_tokens",
            "requested_micro_batch", "requested_gradient_accumulation_steps",
            "kv_cache_bytes_per_token_per_sequence", "workspace_bytes",
            "workspace_bytes_per_sequence", "fragmentation_allowance_bytes",
            "parameter_offload_bytes", "gradient_offload_bytes",
            "optimizer_state_offload_bytes", "host_staging_bytes",
            "parameter_transfer_bytes_per_step", "gradient_transfer_bytes_per_step",
            "optimizer_transfer_bytes_per_step",
        )
        for field in integer_fields:
            _require_int(field, getattr(self, field))
        _require_int("active_window_tokens", self.active_window_tokens, minimum=1)
        _require_int("requested_micro_batch", self.requested_micro_batch, minimum=1)
        _require_int(
            "requested_gradient_accumulation_steps",
            self.requested_gradient_accumulation_steps,
            minimum=1,
        )
        if self.parameter_bytes <= 0:
            raise ResourcePlannerError("parameter_bytes must be positive")
        if self.parameter_offload_bytes > self.parameter_bytes:
            raise ResourcePlannerError("parameter_offload_bytes exceeds parameter_bytes")
        if self.gradient_offload_bytes > self.gradient_bytes:
            raise ResourcePlannerError("gradient_offload_bytes exceeds gradient_bytes")
        if self.optimizer_state_offload_bytes > self.optimizer_state_bytes:
            raise ResourcePlannerError("optimizer_state_offload_bytes exceeds optimizer_state_bytes")
        _require_bool("activation_checkpointing_enabled", self.activation_checkpointing_enabled)
        _require_bool("allow_activation_checkpointing", self.allow_activation_checkpointing)
        if self.activation_checkpointing_enabled or self.allow_activation_checkpointing:
            if self.activation_checkpointed_bytes_per_sequence is None:
                raise ResourcePlannerError(
                    "activation-checkpointed memory estimate is required when checkpointing is enabled or allowed"
                )
        if self.activation_checkpointed_bytes_per_sequence is not None:
            _require_int(
                "activation_checkpointed_bytes_per_sequence",
                self.activation_checkpointed_bytes_per_sequence,
            )
            if self.activation_checkpointed_bytes_per_sequence > self.activation_bytes_per_sequence:
                raise ResourcePlannerError(
                    "checkpointed activation estimate cannot exceed the baseline activation estimate"
                )
        if self.workload_type == "inference" and (
            self.gradient_bytes or self.optimizer_state_bytes
            or self.gradient_offload_bytes or self.optimizer_state_offload_bytes
        ):
            raise ResourcePlannerError("inference workload cannot reserve gradient or optimizer-state memory")
        if self.max_host_offload_bytes is not None:
            _require_int("max_host_offload_bytes", self.max_host_offload_bytes)
        if self.target_tokens_per_update is not None:
            _require_int("target_tokens_per_update", self.target_tokens_per_update, minimum=1)
        if not isinstance(self.precision_policy, str) or not self.precision_policy.strip():
            raise ResourcePlannerError("precision_policy must be a non-empty string")


@dataclass(frozen=True)
class ResourcePlan:
    schema: str
    plan_id: str
    feasible: bool
    workload_type: str
    backend: str
    device_count: int
    micro_batch: int | None
    gradient_accumulation_steps: int | None
    effective_sequences_per_optimizer_step: int
    activation_checkpointing: bool
    precision_policy: str
    available_for_adgi_bytes: int
    estimated_peak_vram_bytes: int
    available_host_for_offload_bytes: int
    estimated_host_bytes: int
    parameter_offload_bytes: int
    gradient_offload_bytes: int
    optimizer_state_offload_bytes: int
    estimated_transfer_bytes_per_step: int
    target_tokens_per_update: int | None
    memory_breakdown: tuple[tuple[str, int], ...]
    reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def plan_resource_usage(
    hardware: HardwareBudget,
    workload: WorkloadMemoryEstimate,
) -> ResourcePlan:
    """Return a deterministic plan using only the supplied budget/estimates.

    The planner preserves requested effective sequence batch by trading
    micro-batch for gradient accumulation. It tries the existing checkpoint
    policy first, then an explicitly permitted activation-checkpoint policy.
    Offload values are never silently selected: only caller-declared offload
    amounts are included and checked against host budget. Precision is unchanged.
    """
    if not isinstance(hardware, HardwareBudget) or not isinstance(workload, WorkloadMemoryEstimate):
        raise TypeError("hardware and workload must use the immutable planner dataclasses")
    hardware.validate()
    workload.validate()

    effective_sequences = (
        workload.requested_micro_batch * workload.requested_gradient_accumulation_steps
    )
    available_vram = hardware.available_for_adgi_bytes
    available_host = hardware.available_host_for_offload_bytes
    host_offload = (
        workload.parameter_offload_bytes
        + workload.gradient_offload_bytes
        + workload.optimizer_state_offload_bytes
        + workload.host_staging_bytes
    )
    reasons: list[str] = []
    if workload.max_host_offload_bytes is not None and host_offload > workload.max_host_offload_bytes:
        reasons.append("explicit host-offload amount exceeds max_host_offload_bytes")
    if host_offload > available_host:
        reasons.append("host offload/staging exceeds available host-memory budget")

    parameter_device = workload.parameter_bytes - workload.parameter_offload_bytes
    gradient_device = workload.gradient_bytes - workload.gradient_offload_bytes
    optimizer_device = workload.optimizer_state_bytes - workload.optimizer_state_offload_bytes
    activation_modes = [workload.activation_checkpointing_enabled]
    if (
        not workload.activation_checkpointing_enabled
        and workload.allow_activation_checkpointing
    ):
        activation_modes.append(True)

    candidates = [
        micro_batch
        for micro_batch in range(workload.requested_micro_batch, 0, -1)
        if effective_sequences % micro_batch == 0
    ]
    chosen = None
    minimum_candidate = None
    for use_checkpointing in activation_modes:
        activation_per_sequence = (
            workload.activation_checkpointed_bytes_per_sequence
            if use_checkpointing else workload.activation_bytes_per_sequence
        )
        for micro_batch in candidates:
            activation = int(activation_per_sequence) * micro_batch
            kv_cache = (
                workload.kv_cache_bytes_per_token_per_sequence
                * workload.active_window_tokens * micro_batch
            )
            workspace = (
                workload.workspace_bytes
                + workload.workspace_bytes_per_sequence * micro_batch
            )
            breakdown = {
                "parameter_on_device": parameter_device,
                "gradient_on_device": gradient_device,
                "optimizer_state_on_device": optimizer_device,
                "activation": activation,
                "kv_cache_or_recurrent_cache": kv_cache,
                "workspace": workspace,
                "fragmentation_allowance": workload.fragmentation_allowance_bytes,
            }
            peak = sum(breakdown.values())
            candidate = {
                "micro_batch": micro_batch,
                "gradient_accumulation_steps": effective_sequences // micro_batch,
                "activation_checkpointing": bool(use_checkpointing),
                "peak": peak,
                "breakdown": breakdown,
            }
            if minimum_candidate is None or peak < minimum_candidate["peak"]:
                minimum_candidate = candidate
            if peak <= available_vram:
                chosen = candidate
                break
        if chosen is not None:
            break

    if reasons:
        chosen = None
    if chosen is None:
        if minimum_candidate is None:
            raise ResourcePlannerError("planner produced no candidate execution plan")
        selected = minimum_candidate
        reasons.extend(
            reason for reason in (
                "minimum estimated peak exceeds available accelerator memory"
                if selected["peak"] > available_vram else None,
            ) if reason is not None
        )
        feasible = False
    else:
        selected = chosen
        feasible = True
        if selected["micro_batch"] < workload.requested_micro_batch:
            reasons.append("micro-batch reduced while preserving effective sequence batch")
        if selected["activation_checkpointing"] and not workload.activation_checkpointing_enabled:
            reasons.append("activation checkpointing enabled under explicit caller permission")
        if host_offload:
            reasons.append("caller-declared offload is included; planner did not enable or change it")
        if workload.target_tokens_per_update is not None:
            reasons.append(
                "target_tokens_per_update is carried unchanged; the data loader must enforce and report actual target-token counts"
            )

    transfer_bytes = (
        workload.parameter_transfer_bytes_per_step
        + workload.gradient_transfer_bytes_per_step
        + workload.optimizer_transfer_bytes_per_step
    )
    identity = {
        "schema": RESOURCE_PLAN_SCHEMA,
        "hardware": asdict(hardware),
        "workload": asdict(workload),
        "selection": {
            "feasible": feasible,
            "micro_batch": selected["micro_batch"] if feasible else None,
            "gradient_accumulation_steps": (
                selected["gradient_accumulation_steps"] if feasible else None
            ),
            "activation_checkpointing": selected["activation_checkpointing"],
            "estimated_peak_vram_bytes": selected["peak"],
            "memory_breakdown": selected["breakdown"],
            "estimated_host_bytes": host_offload,
            "estimated_transfer_bytes_per_step": transfer_bytes,
            "reasons": reasons,
        },
    }
    plan_id = hashlib.sha256(
        json.dumps(identity, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    ).hexdigest()
    return ResourcePlan(
        schema=RESOURCE_PLAN_SCHEMA,
        plan_id=plan_id,
        feasible=feasible,
        workload_type=workload.workload_type,
        backend=hardware.backend,
        device_count=hardware.device_count,
        micro_batch=selected["micro_batch"] if feasible else None,
        gradient_accumulation_steps=(
            selected["gradient_accumulation_steps"] if feasible else None
        ),
        effective_sequences_per_optimizer_step=effective_sequences,
        activation_checkpointing=selected["activation_checkpointing"],
        precision_policy=workload.precision_policy,
        available_for_adgi_bytes=available_vram,
        estimated_peak_vram_bytes=selected["peak"],
        available_host_for_offload_bytes=available_host,
        estimated_host_bytes=host_offload,
        parameter_offload_bytes=workload.parameter_offload_bytes,
        gradient_offload_bytes=workload.gradient_offload_bytes,
        optimizer_state_offload_bytes=workload.optimizer_state_offload_bytes,
        estimated_transfer_bytes_per_step=transfer_bytes,
        target_tokens_per_update=workload.target_tokens_per_update,
        memory_breakdown=tuple(sorted(selected["breakdown"].items())),
        reasons=tuple(reasons),
    )
