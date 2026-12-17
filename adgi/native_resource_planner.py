"""Pure, deterministic hardware resource planning for ADGI.

This module performs no device discovery and allocates no tensors. Runtime
adapters must measure resources and provide conservative candidate estimates.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable, Optional


@dataclass(frozen=True)
class ResourceBudget:
    total_vram_bytes: int
    free_vram_bytes: int
    absolute_reserve_bytes: int
    fragmentation_margin: float = 0.10
    allocator_allocated_bytes: int = 0
    allocator_reserved_bytes: int = 0
    transient_workspace_reserve_bytes: int = 0
    host_total_bytes: Optional[int] = None
    host_free_bytes: Optional[int] = None
    host_absolute_reserve_bytes: int = 0
    host_fragmentation_margin: float = 0.10

    def __post_init__(self) -> None:
        integer_fields = (
            self.total_vram_bytes, self.free_vram_bytes,
            self.absolute_reserve_bytes, self.allocator_allocated_bytes,
            self.allocator_reserved_bytes, self.transient_workspace_reserve_bytes,
            self.host_absolute_reserve_bytes,
        )
        if any(isinstance(value, bool) or not isinstance(value, int) or value < 0 for value in integer_fields):
            raise ValueError("memory byte fields must be non-negative integers")
        if self.total_vram_bytes <= 0 or self.free_vram_bytes > self.total_vram_bytes:
            raise ValueError("free VRAM must be between zero and total VRAM")
        for name, margin in (
            ("fragmentation_margin", self.fragmentation_margin),
            ("host_fragmentation_margin", self.host_fragmentation_margin),
        ):
            if (
                isinstance(margin, bool) or not isinstance(margin, (int, float))
                or not math.isfinite(margin) or not 0.0 <= margin < 1.0
            ):
                raise ValueError(f"{name} must be a finite number in [0, 1)")
        if (self.host_total_bytes is None) != (self.host_free_bytes is None):
            raise ValueError("host total and free memory must be supplied together")
        if self.host_total_bytes is not None:
            if (
                isinstance(self.host_total_bytes, bool) or not isinstance(self.host_total_bytes, int)
                or isinstance(self.host_free_bytes, bool) or not isinstance(self.host_free_bytes, int)
                or self.host_total_bytes <= 0 or self.host_free_bytes < 0
                or self.host_free_bytes > self.host_total_bytes
            ):
                raise ValueError("host free memory must be an integer between zero and host total memory")
        if self.allocator_allocated_bytes > self.allocator_reserved_bytes:
            raise ValueError("allocator allocated bytes cannot exceed reserved bytes")


@dataclass(frozen=True)
class ResourceCandidate:
    name: str
    micro_batch_size: int
    active_window_tokens: int
    concurrency: int
    precision_policy: str
    parameter_bytes: int
    gradient_bytes: int
    optimizer_state_bytes: int
    activation_bytes: int
    kv_cache_bytes: int = 0
    workspace_bytes: int = 0
    data_staging_bytes: int = 0
    parameter_offload_bytes: int = 0
    gradient_offload_bytes: int = 0
    optimizer_state_offload_bytes: int = 0
    host_staging_bytes: int = 0

    def __post_init__(self) -> None:
        if not self.name or not self.precision_policy:
            raise ValueError("candidate name and precision_policy are required")
        dimensions = (self.micro_batch_size, self.active_window_tokens, self.concurrency)
        if any(isinstance(value, bool) or not isinstance(value, int) or value <= 0 for value in dimensions):
            raise ValueError("micro-batch, active window and concurrency must be positive integers")
        byte_fields = (
            self.parameter_bytes, self.gradient_bytes, self.optimizer_state_bytes,
            self.activation_bytes, self.kv_cache_bytes, self.workspace_bytes,
            self.data_staging_bytes, self.parameter_offload_bytes,
            self.gradient_offload_bytes, self.optimizer_state_offload_bytes,
            self.host_staging_bytes,
        )
        if any(isinstance(value, bool) or not isinstance(value, int) or value < 0 for value in byte_fields):
            raise ValueError("candidate memory estimates must be non-negative integers")
        if self.parameter_offload_bytes > self.parameter_bytes:
            raise ValueError("parameter offload cannot exceed parameter bytes")
        if self.gradient_offload_bytes > self.gradient_bytes:
            raise ValueError("gradient offload cannot exceed gradient bytes")
        if self.optimizer_state_offload_bytes > self.optimizer_state_bytes:
            raise ValueError("optimizer-state offload cannot exceed optimizer-state bytes")

    @property
    def host_resident_bytes(self) -> int:
        return (self.parameter_offload_bytes + self.gradient_offload_bytes
                + self.optimizer_state_offload_bytes + self.host_staging_bytes)

    @property
    def effective_tokens_per_step(self) -> int:
        """Capacity proxy only; measured throughput remains a runtime metric."""
        return self.micro_batch_size * self.active_window_tokens * self.concurrency

    @property
    def device_resident_bytes(self) -> int:
        return (
            self.parameter_bytes + self.gradient_bytes + self.optimizer_state_bytes
            + self.activation_bytes + self.kv_cache_bytes + self.workspace_bytes
            + self.data_staging_bytes
            - self.parameter_offload_bytes - self.gradient_offload_bytes
            - self.optimizer_state_offload_bytes
        )


@dataclass(frozen=True)
class ResourcePlan:
    candidate: ResourceCandidate
    usable_vram_bytes: int
    estimated_device_bytes: int
    safety_margin_bytes: int
    estimated_host_bytes: int = 0
    usable_host_bytes: Optional[int] = None
    plan_status: str = "feasible_estimate_requires_runtime_validation"


def usable_vram_budget(budget: ResourceBudget) -> int:
    """Free VRAM less absolute reserve, fragmentation margin and transient reserve."""
    margin = int(budget.free_vram_bytes * budget.fragmentation_margin + 0.999999999)
    return max(
        0,
        budget.free_vram_bytes - budget.absolute_reserve_bytes
        - margin - budget.transient_workspace_reserve_bytes,
    )


def select_resource_plan(
    budget: ResourceBudget,
    candidates: Iterable[ResourceCandidate],
    *,
    requested_precision_policy: str,
) -> ResourcePlan:
    """Select the most capable feasible candidate without silently changing precision.

    Candidates are estimates, not hardware proof. The caller must run a bounded
    warm-up/preflight and record observed peaks before mutating a checkpoint.
    """
    if not requested_precision_policy:
        raise ValueError("requested_precision_policy is required")
    choices = tuple(candidates)
    if not choices:
        raise ValueError("at least one resource candidate is required")
    if any(item.precision_policy != requested_precision_policy for item in choices):
        raise ValueError("candidate precision differs from requested policy; no implicit downgrade")
    usable = usable_vram_budget(budget)
    uses_host = any(item.host_resident_bytes > 0 for item in choices)
    if budget.host_free_bytes is None:
        # A missing host-memory snapshot invalidates only candidates that rely
        # on CPU residency. Preserve feasible device-resident alternatives
        # rather than failing the entire candidate set because one option
        # happens to require offload.
        host_choices = tuple(item for item in choices if item.host_resident_bytes == 0)
        if uses_host and not host_choices:
            raise ValueError("host memory budget is required when all candidates use CPU offload")
        usable_host = None
    else:
        host_margin = int(
            budget.host_free_bytes * budget.host_fragmentation_margin + 0.999999999
        )
        usable_host = max(
            0, budget.host_free_bytes - budget.host_absolute_reserve_bytes - host_margin
        )
        host_choices = choices
    feasible = [
        item for item in host_choices
        if item.device_resident_bytes >= 0 and item.device_resident_bytes <= usable
        and (usable_host is None or item.host_resident_bytes <= usable_host)
    ]
    if not feasible:
        smallest = min(max(0, item.device_resident_bytes) for item in choices)
        raise MemoryError(
            f"no candidate fits usable VRAM budget ({usable} bytes); "
            f"smallest estimated candidate requires {smallest} bytes"
        )
    selected = max(
        feasible,
        key=lambda item: (
            item.effective_tokens_per_step,
            item.micro_batch_size,
            item.active_window_tokens,
            item.concurrency,
            -item.device_resident_bytes,
            item.name,
        ),
    )
    return ResourcePlan(
        candidate=selected,
        usable_vram_bytes=usable,
        estimated_device_bytes=selected.device_resident_bytes,
        safety_margin_bytes=budget.free_vram_bytes - usable,
        estimated_host_bytes=selected.host_resident_bytes,
        usable_host_bytes=usable_host,
    )
