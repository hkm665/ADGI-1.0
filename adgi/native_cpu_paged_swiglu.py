"""Opt-in Native Transformer adapter for CPU-paged dynamic-capacity SwiGLU.

This module is experimental and never enabled by the default model config.
Call replace_native_swiglu_with_cpu_paged() explicitly before training. The
adapter keeps its three FFN master matrices on CPU while leaving the learned
capacity router on the model's compute device.
"""
from __future__ import annotations

try:
    import torch
    from torch import nn
except ImportError as exc:  # pragma: no cover
    torch = nn = None
    _TORCH_IMPORT_ERROR = exc

from .cpu_paged_dynamic_capacity_ffn import cpu_paged_dynamic_capacity_swiglu_residual
from .experimental_capacity_router import route_capacity_levels
from .adaptive_gpu_dimension_scheduler import autotune_dimension_windows


if torch is not None:
    class CPUPagedDynamicCapacitySwiGLU(nn.Module):
        """SwiGLU-compatible module with CPU master matrices and GPU router."""

        def __init__(self, source, *, hidden_chunk_size: int = 128):
            super().__init__()
            if not all(hasattr(source, name) for name in ("gate_proj", "up_proj", "down_proj")):
                raise TypeError("source must expose gate_proj, up_proj and down_proj")
            if source.gate_proj.weight.ndim != 2:
                raise ValueError("source gate projection must be a matrix")
            width = source.gate_proj.weight.shape[1]
            hidden = source.gate_proj.weight.shape[0]
            if width % 4:
                raise ValueError("d_model must be divisible by four for capacity routing")
            if source.up_proj.weight.shape != (hidden, width):
                raise ValueError("source up projection shape mismatch")
            if source.down_proj.weight.shape != (width, hidden):
                raise ValueError("source down projection shape mismatch")
            if isinstance(hidden_chunk_size, bool) or not isinstance(hidden_chunk_size, int) or hidden_chunk_size <= 0:
                raise ValueError("hidden_chunk_size must be a positive integer")
            self.supports_attention_mask = True
            self.d_model = width
            self.d_ff = hidden
            self.hidden_chunk_size = hidden_chunk_size
            self.gate_weight = nn.Parameter(source.gate_proj.weight.detach().to("cpu").clone())
            self.up_weight = nn.Parameter(source.up_proj.weight.detach().to("cpu").clone())
            self.down_weight = nn.Parameter(source.down_proj.weight.detach().to("cpu").clone())
            self.router = nn.Linear(width, 3, bias=True).to(
                device=source.gate_proj.weight.device,
                dtype=source.gate_proj.weight.dtype,
            )
            nn.init.zeros_(self.router.weight)
            nn.init.zeros_(self.router.bias)

        def _apply(self, fn, recurse=True):
            # Apply requested dtype conversions without moving large master
            # matrices to the accelerator as model.to(device) traverses modules.
            self.router._apply(fn, recurse=recurse)
            for parameter in (self.gate_weight, self.up_weight, self.down_weight):
                probe = fn(torch.empty(0, device='cpu', dtype=parameter.dtype))
                if not isinstance(probe, torch.Tensor):
                    raise TypeError('module conversion function must return a tensor')
                if parameter.dtype != probe.dtype:
                    parameter.data = parameter.data.to(dtype=probe.dtype, device='cpu')
                    if parameter.grad is not None:
                        parameter.grad.data = parameter.grad.data.to(dtype=probe.dtype, device='cpu')
            return self

        def forward(self, x, attention_mask=None):
            if x.ndim != 3 or x.shape[-1] != self.d_model:
                raise ValueError("input must have shape [batch, sequence, d_model]")
            if self.router.weight.device != x.device:
                raise ValueError("capacity router and hidden states must share a device")
            if self.router.weight.dtype != x.dtype:
                raise ValueError("capacity router and hidden states must share a dtype")
            if attention_mask is None:
                valid = torch.ones(x.shape[:2], device=x.device, dtype=torch.bool)
            else:
                if attention_mask.shape != x.shape[:2] or attention_mask.device != x.device:
                    raise ValueError("attention_mask must match input batch/sequence and device")
                if not torch.all((attention_mask == 0) | (attention_mask == 1)).item():
                    raise ValueError("attention_mask must contain only zero/one values")
                valid = attention_mask.bool()
            logits = self.router(x)
            _, hard_mask, _, probabilities = route_capacity_levels(
                logits, valid, representation_width=self.d_model
            )
            # Native Transformer adds the FFN residual outside this module.
            zero_residual = torch.zeros_like(x)
            return cpu_paged_dynamic_capacity_swiglu_residual(
                zero_residual, x, self.gate_weight, self.up_weight, self.down_weight,
                hard_mask, probabilities,
                hidden_chunk_size=self.hidden_chunk_size,
            )



def autotune_native_cpu_paged_swiglu(
    model,
    run_trial,
    *,
    base_window_size: int = 32,
    candidates=None,
    device="cuda",
    warmup: int = 1,
    repeats: int = 3,
    reserve_fraction: float = 0.15,
    minimum_free_bytes: int = 256 * 1024 * 1024,
):
    """Tune paged FFN hidden chunk width using a caller-supplied training trial.

    run_trial(model, chunk_size) must execute an equivalent representative
    forward/backward/update workload and restore model, optimizer, gradients,
    and RNG state between calls. This function never steps an optimizer itself.
    Candidate values are multiples of base_window_size; the final selected
    width is applied to every CPU-paged SwiGLU adapter in the model.
    """
    if isinstance(base_window_size, bool) or not isinstance(base_window_size, int) or base_window_size <= 0:
        raise ValueError("base_window_size must be a positive integer")
    adapters = [
        layer.feed_forward
        for layer in getattr(model, "layers", ())
        if isinstance(getattr(layer, "feed_forward", None), CPUPagedDynamicCapacitySwiGLU)
    ]
    if not adapters:
        raise ValueError("model has no CPU-paged SwiGLU adapters")
    max_hidden = max(module.d_ff for module in adapters)
    logical_windows = (max_hidden + base_window_size - 1) // base_window_size
    candidate_windows = candidates
    if candidate_windows is None:
        candidate_windows = tuple(sorted({1, 2, 4, 8, logical_windows}))
    candidate_windows = tuple(
        sorted({int(value) for value in candidate_windows if 0 < int(value) <= logical_windows})
    )
    if not candidate_windows:
        raise ValueError("candidates must contain a valid positive window count")

    def trial(parallel_windows):
        chunk_size = min(max_hidden, parallel_windows * base_window_size)
        for module in adapters:
            module.hidden_chunk_size = chunk_size
        run_trial(model, chunk_size)

    plan = autotune_dimension_windows(
        logical_windows,
        trial,
        candidates=candidate_windows,
        device=device,
        warmup=warmup,
        repeats=repeats,
        reserve_fraction=reserve_fraction,
        minimum_free_bytes=minimum_free_bytes,
        # Every candidate runs the same full logical FFN workload; only the
        # hidden paging chunk size changes. Do not reward larger chunks twice.
        work_windows_per_trial=logical_windows,
    )
    selected_chunk_size = min(
        max_hidden, plan.selected_parallel_windows * base_window_size
    )
    for module in adapters:
        module.hidden_chunk_size = selected_chunk_size
    return {"plan": plan, "selected_hidden_chunk_size": selected_chunk_size}



def replace_native_swiglu_with_cpu_paged(model, *, hidden_chunk_size: int = 128):
    """Explicitly replace dense SwiGLU modules in a Native model.

    This is opt-in and mutates only the supplied in-memory model. MoE layers
    are untouched. Call before train_native_transformer(); its model.to(device)
    preserves CPU FFN masters through the adapter's _apply implementation.
    """
    if torch is None:
        raise RuntimeError("PyTorch is required") from _TORCH_IMPORT_ERROR
    layers = getattr(model, "layers", None)
    if layers is None:
        raise TypeError("model must expose Native Transformer layers")
    replaced = []
    for index, layer in enumerate(layers):
        source = getattr(layer, "feed_forward", None)
        if source is None or getattr(layer, "uses_moe", False):
            continue
        if not all(hasattr(source, name) for name in ("gate_proj", "up_proj", "down_proj")):
            continue
        device = source.gate_proj.weight.device
        dtype = source.gate_proj.weight.dtype
        adapter = CPUPagedDynamicCapacitySwiGLU(
            source, hidden_chunk_size=hidden_chunk_size
        )
        adapter.to(device=device, dtype=dtype)
        layer.feed_forward = adapter
        replaced.append(index)
    if not replaced:
        raise ValueError("no dense Native SwiGLU layers were found to replace")
    return {"replaced_layer_indices": replaced, "hidden_chunk_size": hidden_chunk_size}


__all__ = [
    "CPUPagedDynamicCapacitySwiGLU",
    "replace_native_swiglu_with_cpu_paged",
    "autotune_native_cpu_paged_swiglu",
]
