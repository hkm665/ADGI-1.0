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
            # Present in every mode so parameter counts remain identical across
            # static, memory-conditioned, and gated update-rule ablations.
            self.memory_update_gate = nn.Linear(2 * d_model, d_model)

        def forward(self, context_states, *, valid_mask=None, query_states=None):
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

            if query_states is None:
                memory_queries = self.slot_queries.expand(batch, -1, -1)
            else:
                if not isinstance(query_states, torch.Tensor):
                    raise TypeError("query_states must be a torch.Tensor")
                if tuple(query_states.shape) != (batch, self.num_slots, self.d_model):
                    raise ValueError("query_states must match [batch, num_slots, d_model]")
                if query_states.device != context_states.device:
                    raise ValueError("query_states and context_states must share a device")
                if query_states.dtype != context_states.dtype:
                    raise ValueError("query_states and context_states must share a dtype")
                if not query_states.is_floating_point():
                    raise TypeError("query_states must use a floating-point dtype")
                memory_queries = query_states
            normalized_context = self.input_norm(context_states)
            memory, _ = self.cross_attention(
                query=self.query_norm(memory_queries),
                key=normalized_context,
                value=normalized_context,
                key_padding_mask=~valid,
                need_weights=False,
            )
            memory = self.output_norm(memory + memory_queries)
            return memory + self.feed_forward(memory)

        def update_memory(
            self, previous_memory, new_context_states, *, valid_mask=None, query_mode="static"
        ):
            """Update a fixed-size memory using only prior memory and new context.

            The previous memory is treated as readable state, concatenated with
            the newly available contextual states, then compressed back to the
            same number of slots. query_mode="static" uses learned global slot
            queries. query_mode="memory_conditioned" uses previous memory slots
            as queries. query_mode="memory_gated" also uses previous-memory
            queries, then blends old memory and candidate memory with a learned
            elementwise gate. All modes have identical parameter counts; the
            gate parameters exist in every mode but are only active in
            memory_gated. This is an architectural ablation, not a claim that
            any mode retains facts better. Callers must ensure new_context_states contain
            no information from the continuation target being predicted.

            This is a functional update: inputs are not mutated. Repeated
            updates are supported, but information retention over many updates
            is not guaranteed and must be measured separately.
            """
            if not isinstance(previous_memory, torch.Tensor):
                raise TypeError("previous_memory must be a torch.Tensor")
            if previous_memory.ndim != 3:
                raise ValueError("previous_memory must have [batch, slots, width] shape")
            if tuple(previous_memory.shape[1:]) != (self.num_slots, self.d_model):
                raise ValueError(
                    "previous_memory slot count and width must match this bottleneck"
                )
            if not isinstance(new_context_states, torch.Tensor):
                raise TypeError("new_context_states must be a torch.Tensor")
            if new_context_states.ndim != 3:
                raise ValueError(
                    "new_context_states must have [batch, length, width] shape"
                )
            if new_context_states.shape[0] != previous_memory.shape[0]:
                raise ValueError("previous_memory and new context batch sizes must match")
            if new_context_states.shape[1] <= 0:
                raise ValueError("new context length must be non-empty")
            if new_context_states.shape[2] != self.d_model:
                raise ValueError(f"new context width must equal d_model={self.d_model}")
            if previous_memory.device != new_context_states.device:
                raise ValueError("previous_memory and new context must share a device")
            if previous_memory.dtype != new_context_states.dtype:
                raise ValueError("previous_memory and new context must share a dtype")
            if not previous_memory.is_floating_point():
                raise TypeError("previous_memory must use a floating-point dtype")

            if query_mode not in ("static", "memory_conditioned", "memory_gated"):
                raise ValueError(
                    "query_mode must be 'static', 'memory_conditioned', or 'memory_gated'"
                )

            batch = previous_memory.shape[0]
            old_mask = torch.ones(
                (batch, self.num_slots),
                dtype=torch.bool,
                device=previous_memory.device,
            )
            if valid_mask is None:
                new_mask = torch.ones(
                    new_context_states.shape[:2],
                    dtype=torch.bool,
                    device=new_context_states.device,
                )
            else:
                if not isinstance(valid_mask, torch.Tensor) or valid_mask.dtype != torch.bool:
                    raise TypeError("valid_mask must be a boolean tensor")
                if tuple(valid_mask.shape) != tuple(new_context_states.shape[:2]):
                    raise ValueError("valid_mask shape must match new context batch and length")
                if valid_mask.device != new_context_states.device:
                    raise ValueError("valid_mask and new context must share a device")
                new_mask = valid_mask

            combined_states = torch.cat((previous_memory, new_context_states), dim=1)
            combined_mask = torch.cat((old_mask, new_mask), dim=1)
            recurrent_query = query_mode in ("memory_conditioned", "memory_gated")
            query_states = previous_memory if recurrent_query else None
            candidate = self.forward(
                combined_states, valid_mask=combined_mask, query_states=query_states
            )
            if query_mode == "memory_gated":
                gate = torch.sigmoid(
                    self.memory_update_gate(torch.cat((previous_memory, candidate), dim=-1))
                )
                return gate * previous_memory + (1.0 - gate) * candidate
            return candidate
else:  # pragma: no cover
    class LearnedContextBottleneck:  # noqa: D101
        def __init__(self, *args, **kwargs):
            _require_torch()
