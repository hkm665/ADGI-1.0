"""Runtime device discovery and bounded pre-training admission for Native ADGI.

The pure planner estimates persistent model/gradient/AdamW storage. This module
adds live CUDA discovery and a one-batch forward/backward preflight. It never
writes checkpoints and restores sampler/RNG state before handing control to the
real training loop.
"""
from __future__ import annotations

import copy
import math
import sys
from collections.abc import Mapping
from typing import Any

import torch

from .native_resource_planner import ResourceBudget, ResourceCandidate, select_resource_plan
from .native_training import _prepare_batch


def _host_memory_snapshot() -> tuple[int | None, int | None]:
    """Return (total, available) host RAM where the platform exposes sysconf."""
    try:
        page_size = int(__import__("os").sysconf("SC_PAGE_SIZE"))
        total_pages = int(__import__("os").sysconf("SC_PHYS_PAGES"))
        available_pages = int(__import__("os").sysconf("SC_AVPHYS_PAGES"))
        if min(page_size, total_pages, available_pages) <= 0:
            return None, None
        return page_size * total_pages, page_size * available_pages
    except (AttributeError, OSError, TypeError, ValueError):
        return None, None


def _sampler_snapshot(loader: Any) -> tuple[Any, Any, Any]:
    sampler = getattr(loader, "sampler", None)
    state_fn = getattr(sampler, "state_dict", None)
    load_fn = getattr(sampler, "load_state_dict", None)
    sampler_state = copy.deepcopy(state_fn()) if callable(state_fn) else None
    generator = getattr(loader, "generator", None)
    generator_state = generator.get_state() if isinstance(generator, torch.Generator) else None
    return sampler, sampler_state, (generator, generator_state)


def _restore_sampler(snapshot: tuple[Any, Any, Any]) -> None:
    sampler, sampler_state, generator_snapshot = snapshot
    load_fn = getattr(sampler, "load_state_dict", None)
    if sampler_state is not None and callable(load_fn):
        load_fn(sampler_state)
    generator, generator_state = generator_snapshot
    if generator_state is not None:
        generator.set_state(generator_state)


def _pad_batch_to_sequence_length(batch: Mapping[str, Any], max_sequence_length: int) -> dict[str, Any]:
    """Pad a collated causal-LM batch to the model's configured sequence limit.

    DataLoader batches can have different padded widths. Profiling only the
    first batch can therefore underestimate later activation peaks. Padding
    preserves the real tokens while masking added positions from attention and
    loss, so the preflight exercises the maximum supported sequence shape.
    """
    if isinstance(max_sequence_length, bool) or not isinstance(max_sequence_length, int) or max_sequence_length <= 0:
        raise ValueError("max_sequence_length must be a positive integer")
    input_ids = batch.get("input_ids")
    if not isinstance(input_ids, torch.Tensor) or input_ids.ndim != 2:
        raise ValueError("preflight batch input_ids must have [batch, sequence] shape")
    current = int(input_ids.shape[1])
    context_ids = batch.get("context_input_ids")
    context_width = 0
    if context_ids is not None:
        if (
            not isinstance(context_ids, torch.Tensor)
            or context_ids.ndim != 2
            or context_ids.shape[0] != input_ids.shape[0]
        ):
            raise ValueError("preflight context_input_ids must match the input batch")
        context_width = int(context_ids.shape[1])
    text_limit = max_sequence_length - context_width
    if text_limit <= 0:
        raise ValueError("preflight cognitive prefix leaves no room for text tokens")
    if current > text_limit:
        raise ValueError("preflight batch plus cognitive prefix exceeds model max_sequence_length")
    if current == text_limit:
        return dict(batch)
    padded = dict(batch)
    pad = text_limit - current
    padded["input_ids"] = torch.nn.functional.pad(input_ids, (0, pad), value=0)
    labels = batch.get("labels")
    if labels is None:
        labels = input_ids
    padded["labels"] = torch.nn.functional.pad(labels, (0, pad), value=-100)
    mask = batch.get("attention_mask")
    if mask is None:
        mask = torch.ones_like(input_ids, dtype=torch.long)
    padded["attention_mask"] = torch.nn.functional.pad(mask, (0, pad), value=0)
    for key in ("segment_ids", "position_ids"):
        value = batch.get(key)
        if value is not None:
            fill_value = -1 if key == "segment_ids" else 0
            padded[key] = torch.nn.functional.pad(value, (0, pad), value=fill_value)
    return padded


def _rollback_model_to_cpu(model: Any) -> None:
    """Attempt CPU rollback and identify an unrecoverable device-state failure."""
    try:
        model.to("cpu")
    except Exception as cleanup_error:
        raise RuntimeError(
            "model CPU rollback failed; device state is unknown"
        ) from cleanup_error


def _move_model_to_device_with_rollback(model: Any, device: Any) -> None:
    """Move a model atomically from the caller's perspective.

    Module.to() can fail part-way through recursively moving parameters/buffers
    (for example on CUDA OOM). Always attempt to return the module to CPU before
    propagating that original failure.
    """
    try:
        model.to(device)
    except Exception as transfer_error:
        try:
            _rollback_model_to_cpu(model)
        except Exception as cleanup_error:
            raise RuntimeError(
                "model device transfer failed and CPU rollback also failed; "
                "device state is unknown"
            ) from transfer_error
        raise


def run_native_pretraining_preflight(
    model: Any,
    train_batches: Any,
    *,
    device: Any,
    profile_id: str,
    micro_batch_size: int,
    absolute_vram_reserve_bytes: int | None = None,
    fragmentation_margin: float = 0.10,
    max_sequence_length: int | None = None,
) -> dict[str, Any]:
    """Discover CUDA resources, plan the run, then measure one bounded train batch.

    CPU runs return a clear not-applicable status. CUDA runs fail closed if the
    static estimate or measured forward/backward peak plus lazy AdamW state do
    not fit. The model remains on the requested device only after a successful
    preflight; on failure it is returned to CPU before the exception propagates.
    """
    target = torch.device(device)
    if target.type != "cuda":
        return {"status": "not_applicable", "reason": "non_cuda_device", "device": str(target)}
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA preflight requested but CUDA is unavailable")
    if iter(train_batches) is train_batches:
        raise TypeError("CUDA preflight requires a re-iterable training loader")
    if isinstance(micro_batch_size, bool) or not isinstance(micro_batch_size, int) or micro_batch_size <= 0:
        raise ValueError("micro_batch_size must be a positive integer")
    if max_sequence_length is None:
        max_sequence_length = getattr(getattr(model, "config", None), "max_seq_len", None)
    if isinstance(max_sequence_length, bool) or not isinstance(max_sequence_length, int) or max_sequence_length <= 0:
        raise ValueError("max_sequence_length must be supplied or available on model.config")
    if not 0.0 <= fragmentation_margin < 1.0:
        raise ValueError("fragmentation_margin must be in [0, 1)")

    parameter_list = list(model.parameters())
    if not parameter_list:
        raise ValueError("preflight model has no parameters")
    dtypes = {parameter.dtype for parameter in parameter_list}
    if dtypes != {torch.float32}:
        raise ValueError("resource preflight currently qualifies the FP32 AdamW baseline only")
    parameter_count = sum(parameter.numel() for parameter in parameter_list)
    trainable_count = sum(parameter.numel() for parameter in parameter_list if parameter.requires_grad)
    parameter_bytes = sum(parameter.numel() * parameter.element_size() for parameter in parameter_list)
    gradient_bytes = sum(
        parameter.numel() * parameter.element_size()
        for parameter in parameter_list if parameter.requires_grad
    )
    # torch.optim.AdamW creates exp_avg and exp_avg_sq lazily, both matching
    # FP32 parameter dtype in this baseline.
    optimizer_state_bytes = trainable_count * 2 * 4

    torch.cuda.init()
    torch.cuda.synchronize(target)
    free_vram, total_vram = torch.cuda.mem_get_info(target)
    props = torch.cuda.get_device_properties(target)
    allocated_before = torch.cuda.memory_allocated(target)
    reserved_before = torch.cuda.memory_reserved(target)
    host_total, host_available = _host_memory_snapshot()
    if absolute_vram_reserve_bytes is None:
        absolute_vram_reserve_bytes = max(512 * 1024**2, int(total_vram * 0.10))
    if isinstance(absolute_vram_reserve_bytes, bool) or not isinstance(absolute_vram_reserve_bytes, int) or absolute_vram_reserve_bytes < 0:
        raise ValueError("absolute_vram_reserve_bytes must be a non-negative integer")

    budget = ResourceBudget(
        total_vram_bytes=int(total_vram),
        free_vram_bytes=int(free_vram),
        absolute_reserve_bytes=absolute_vram_reserve_bytes,
        fragmentation_margin=fragmentation_margin,
        allocator_allocated_bytes=int(allocated_before),
        allocator_reserved_bytes=int(reserved_before),
        host_total_bytes=host_total,
        host_free_bytes=host_available,
    )
    loader_snapshot = _sampler_snapshot(train_batches)
    cpu_rng_before_loader = torch.get_rng_state()
    try:
        batch = next(iter(train_batches), None)
    finally:
        # The probe must not consume the deterministic training order or
        # advance the global CPU RNG through DataLoader iterator construction.
        _restore_sampler(loader_snapshot)
        torch.set_rng_state(cpu_rng_before_loader)
    if batch is None:
        raise ValueError("preflight training loader is empty")
    input_ids = batch.get("input_ids") if isinstance(batch, Mapping) else None
    if not isinstance(input_ids, torch.Tensor) or input_ids.ndim != 2:
        raise ValueError("preflight batch input_ids must have [batch, sequence] shape")
    actual_batch, observed_sequence_length = map(int, input_ids.shape)
    if actual_batch <= 0 or observed_sequence_length <= 0:
        raise ValueError("preflight batch dimensions must be positive")
    if actual_batch > micro_batch_size:
        raise ValueError("preflight batch exceeds the requested micro_batch_size")
    batch = _pad_batch_to_sequence_length(batch, max_sequence_length)
    sequence_length = max_sequence_length

    candidate = ResourceCandidate(
        name=f"{profile_id}-fp32-adamw",
        micro_batch_size=actual_batch,
        active_window_tokens=sequence_length,
        concurrency=1,
        precision_policy="fp32",
        parameter_bytes=parameter_bytes,
        gradient_bytes=gradient_bytes,
        optimizer_state_bytes=optimizer_state_bytes,
        activation_bytes=0,
    )
    plan = select_resource_plan(
        budget, [candidate], requested_precision_policy="fp32",
    )

    cpu_rng = torch.get_rng_state()
    cuda_rng = torch.cuda.get_rng_state(target)
    was_training = model.training
    moved_to_device = False
    try:
        _move_model_to_device_with_rollback(model, target)
        moved_to_device = True
        model.train()
        model.zero_grad(set_to_none=True)
        torch.cuda.reset_peak_memory_stats(target)
        prepared = _prepare_batch(batch, target)
        output = model(**prepared)
        loss = output.get("loss") if isinstance(output, dict) else None
        if loss is None or not torch.isfinite(loss).item():
            raise FloatingPointError("preflight forward pass produced a missing or non-finite loss")
        loss.backward()
        torch.cuda.synchronize(target)
        peak_allocated = int(torch.cuda.max_memory_allocated(target))
        peak_reserved = int(torch.cuda.max_memory_reserved(target))
        free_after, _ = torch.cuda.mem_get_info(target)
        # mem_get_info() already excludes allocations that existed before this
        # probe. Compare only this probe's incremental allocator peak to that
        # free-memory snapshot to avoid counting the baseline twice.
        peak_incremental = max(0, peak_allocated - int(allocated_before))
        measured_required = peak_incremental + optimizer_state_bytes
        if measured_required > plan.usable_vram_bytes:
            raise MemoryError(
                "measured preflight peak plus lazy AdamW state exceeds usable VRAM "
                f"({measured_required} > {plan.usable_vram_bytes} bytes)"
            )
        reserve_after = absolute_vram_reserve_bytes + math.ceil(
            int(free_vram) * fragmentation_margin
        )
        if int(free_after) < reserve_after + optimizer_state_bytes:
            raise MemoryError(
                "CUDA driver free memory after preflight cannot cover lazy AdamW state "
                "and the required reserve"
            )
        return {
            "status": "passed",
            "device": str(target),
            "device_name": props.name,
            "device_total_vram_bytes": int(total_vram),
            "device_free_vram_before_bytes": int(free_vram),
            "device_free_vram_after_bytes": int(free_after),
            "allocator_allocated_before_bytes": int(allocated_before),
            "allocator_reserved_before_bytes": int(reserved_before),
            "peak_allocated_bytes": peak_allocated,
            "peak_incremental_allocated_bytes": peak_incremental,
            "peak_reserved_bytes": peak_reserved,
            "estimated_parameter_bytes": parameter_bytes,
            "estimated_gradient_bytes": gradient_bytes,
            "estimated_adamw_state_bytes": optimizer_state_bytes,
            "measured_peak_plus_adamw_bytes": measured_required,
            "usable_vram_bytes": plan.usable_vram_bytes,
            "host_total_bytes": host_total,
            "host_available_bytes": host_available,
            "parameter_count": parameter_count,
            "trainable_parameter_count": trainable_count,
            "micro_batch_size": actual_batch,
            "sequence_length": sequence_length,
            "observed_batch_sequence_length": observed_sequence_length,
            "profile_id": profile_id,
            "precision_policy": "fp32",
            "optimizer": "torch.optim.AdamW",
            "checkpoint_write_started": False,
            "plan_status": plan.plan_status,
        }
    except Exception as preflight_error:
        rollback_error = None
        if moved_to_device:
            try:
                _rollback_model_to_cpu(model)
            except Exception as exc:
                rollback_error = exc
        try:
            torch.cuda.empty_cache()
        except Exception as exc:
            rollback_error = rollback_error or exc
        if rollback_error is not None:
            raise RuntimeError(
                "CUDA preflight failed and cleanup also failed; model/device state "
                f"may be unsafe: {rollback_error}"
            ) from preflight_error
        raise
    finally:
        # Cleanup is best-effort but never masks the original preflight error.
        # On an otherwise successful probe, cleanup failures remain fatal.
        active_error = sys.exc_info()[1]
        cleanup_errors = []
        for cleanup in (
            lambda: model.zero_grad(set_to_none=True),
            lambda: model.train(was_training),
            lambda: torch.set_rng_state(cpu_rng),
            lambda: torch.cuda.set_rng_state(cuda_rng, target),
            lambda: _restore_sampler(loader_snapshot),
        ):
            try:
                cleanup()
            except Exception as exc:
                cleanup_errors.append(exc)
        if cleanup_errors:
            detail = "; ".join(
                f"{type(exc).__name__}: {exc}" for exc in cleanup_errors
            )
            if active_error is not None and hasattr(active_error, "add_note"):
                active_error.add_note(f"CUDA preflight cleanup failures: {detail}")
            else:
                raise RuntimeError(
                    f"CUDA preflight cleanup failed: {detail}"
                ) from cleanup_errors[0]
