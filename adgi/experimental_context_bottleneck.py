"""Research-only learned bottleneck for compressing contextual hidden states.

The module accepts only a context span. Callers are responsible for ensuring
that the span ends strictly before any continuation target being predicted.
It does not accept continuation tokens, raw text, or side-channel payloads.
"""
from __future__ import annotations

try:
    import torch
    from torch import nn
except ImportError as exc:  # pragma: no cover
    torch = nn = None
    _TORCH_IMPORT_ERROR = exc
else:
    _TORCH_IMPORT_ERROR = None


def _require_torch() -> None:
    if torch is None:
        raise RuntimeError(
            "PyTorch is required for the experimental context bottleneck"
        ) from _TORCH_IMPORT_ERROR


if torch is not None:
    class LearnedContextBottleneck(nn.Module):
        """Compress each batch row's context into a fixed number of learned slots.

        Args:
            d_model: Width of the contextual hidden states.
            num_slots: Number of output memory vectors per example.
            n_heads: Number of cross-attention heads.

        Input:
            context_states: Floating tensor [batch, context_length, d_model].
            valid_mask: Optional bool tensor [batch, context_length], True for
                context positions that may be read by the compressor.

        Output:
            Compressed memory [batch, num_slots, d_model].

        Important:
            This module cannot determine whether a caller has included future
            information. The caller must construct context spans causally.
            Masked positions are never attended to. Batch rows are compressed
            independently; no state or attention is shared across examples.
        """

        def __init__(self, d_model: int, num_slots: int, n_heads: int = 4):
            super().__init__()
            for name, value in (
                ("d_model", d_model),
                ("num_slots", num_slots),
                ("n_heads", n_heads),
            ):
                if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                    raise ValueError(f"{name} must be a positive integer")
            if d_model % n_heads:
                raise ValueError("d_model must be divisible by n_heads")
            self.d_model = d_model
            self.num_slots = num_slots
            self.n_heads = n_heads
            self.slot_queries = nn.Parameter(torch.empty(1, num_slots, d_model))
            nn.init.normal_(self.slot_queries, mean=0.0, std=d_model ** -0.5)
            self.input_norm = nn.LayerNorm(d_model)
            self.query_norm = nn.LayerNorm(d_model)
            self.cross_attention = nn.MultiheadAttention(
                d_model, n_heads, batch_first=True
            )
            self.output_norm = nn.LayerNorm(d_model)
            self.feed_forward = nn.Sequential(
                nn.Linear(d_model, 4 * d_model),
                nn.GELU(),
                nn.Linear(4 * d_model, d_model),
            )

        def forward(self, context_states, *, valid_mask=None):
            if not isinstance(context_states, torch.Tensor):
                raise TypeError("context_states must be a torch.Tensor")
            if context_states.ndim != 3:
                raise ValueError("context_states must have [batch, length, width] shape")
            batch, length, width = context_states.shape
            if batch <= 0 or length <= 0:
                raise ValueError("context batch and length dimensions must be non-empty")
            if width != self.d_model:
                raise ValueError(f"context width must equal d_model={self.d_model}")
            if not context_states.is_floating_point():
                raise TypeError("context_states must use a floating-point dtype")
            if valid_mask is None:
                valid = torch.ones(
                    (batch, length), dtype=torch.bool, device=context_states.device
                )
            else:
                if not isinstance(valid_mask, torch.Tensor) or valid_mask.dtype != torch.bool:
                    raise TypeError("valid_mask must be a boolean tensor")
                if tuple(valid_mask.shape) != (batch, length):
                    raise ValueError("valid_mask shape must match context batch and length")
                if valid_mask.device != context_states.device:
                    raise ValueError("valid_mask and context_states must share a device")
                valid = valid_mask
            if not bool(valid.any(dim=1).all().item()):
                raise ValueError("each context row must contain at least one readable position")

            memory_queries = self.slot_queries.expand(batch, -1, -1)
            memory, _ = self.cross_attention(
                query=self.query_norm(memory_queries),
                key=self.input_norm(context_states),
                value=self.input_norm(context_states),
                key_padding_mask=~valid,
                need_weights=False,
            )
            memory = self.output_norm(memory + memory_queries)
            return memory + self.feed_forward(memory)
else:  # pragma: no cover
    class LearnedContextBottleneck:  # noqa: D101
        def __init__(self, *args, **kwargs):
            _require_torch()
