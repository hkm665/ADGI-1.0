"""Request-local latent exchange primitives for staged long-context execution."""
from __future__ import annotations

import sys

if __name__ == "__main__" and "--help" in sys.argv:
    print((__doc__ or "").strip())
    print("\nThis is a native library component, not a standalone CLI.")
    print("Install native support with: pip install 'adgi[native]'")
    raise SystemExit(0)

import torch
from torch import nn


class RequestLocalLatentReducer(nn.Module):
    """Update a bounded latent memory from position-aware chunk summaries.

    Batch rows are independent requests. The module never flattens request and
    chunk dimensions together, and invalid chunk rows are excluded as keys.
    This is the reducer primitive for PICE; it does not schedule Transformer
    layer ranges by itself.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        latent_count: int,
        *,
        gate_init: float = 0.1,
    ) -> None:
        super().__init__()
        for name, value in (
            ("d_model", d_model),
            ("n_heads", n_heads),
            ("latent_count", latent_count),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if d_model % n_heads:
            raise ValueError("d_model must be divisible by n_heads")
        if not isinstance(gate_init, (int, float)) or not torch.isfinite(torch.tensor(float(gate_init))):
            raise ValueError("gate_init must be finite")
        self.d_model = d_model
        self.latent_count = latent_count
        self.latent_queries = nn.Parameter(torch.empty(1, latent_count, d_model))
        nn.init.normal_(self.latent_queries, mean=0.0, std=0.02)
        self.reducer = nn.MultiheadAttention(
            d_model, n_heads, batch_first=True, dropout=0.0,
        )
        self.norm = nn.LayerNorm(d_model)
        self.update_gate = nn.Parameter(torch.tensor(float(gate_init)))

    def forward(
        self,
        chunk_summaries: torch.Tensor,
        chunk_mask: torch.Tensor,
        *,
        previous_latents: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if chunk_summaries.ndim != 3 or chunk_summaries.shape[0] <= 0 or chunk_summaries.shape[1] <= 0:
            raise ValueError("chunk_summaries must be non-empty [batch, chunks, d_model]")
        if chunk_summaries.shape[2] != self.d_model:
            raise ValueError("chunk_summaries width must match d_model")
        if not torch.is_floating_point(chunk_summaries) or not torch.isfinite(chunk_summaries).all().item():
            raise ValueError("chunk_summaries must be finite floating-point values")
        if chunk_mask.shape != chunk_summaries.shape[:2] or chunk_mask.device != chunk_summaries.device:
            raise ValueError("chunk_mask must match chunk summaries and device")
        if not torch.all((chunk_mask == 0) | (chunk_mask == 1)).item():
            raise ValueError("chunk_mask must contain only zero/one values")
        valid = chunk_mask.bool()
        if not valid.any(dim=1).all().item():
            raise ValueError("every request must contain at least one valid chunk")
        if chunk_summaries.device != self.latent_queries.device:
            raise ValueError("chunk_summaries must be on the reducer device")
        if chunk_summaries.dtype != self.latent_queries.dtype:
            raise ValueError("chunk_summaries dtype must match reducer parameters")

        batch_size = chunk_summaries.shape[0]
        if previous_latents is None:
            queries = self.latent_queries.expand(batch_size, -1, -1)
        else:
            if previous_latents.shape != (batch_size, self.latent_count, self.d_model):
                raise ValueError("previous_latents must be [batch, latent_count, d_model]")
            if previous_latents.device != chunk_summaries.device or previous_latents.dtype != chunk_summaries.dtype:
                raise ValueError("previous_latents must match chunk summary device and dtype")
            if not torch.isfinite(previous_latents).all().item():
                raise ValueError("previous_latents must be finite")
            queries = previous_latents

        update, _ = self.reducer(
            queries,
            chunk_summaries,
            chunk_summaries,
            key_padding_mask=~valid,
            need_weights=False,
        )
        return self.norm(queries + torch.tanh(self.update_gate) * update)
