"""Mask-safe fixed-block sequence compressor for HCCP research.

This is an opt-in pre-Transformer embedding compressor. It does not modify the
native Transformer or silently replace the full-resolution token path.
"""
from __future__ import annotations

import math
from typing import Any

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
        raise RuntimeError("PyTorch is required for HCCP sequence compression") from _TORCH_IMPORT_ERROR


if torch is not None:
    class RMSNorm(nn.Module):
        def __init__(self, width: int, eps: float = 1e-6) -> None:
            super().__init__()
            if isinstance(width, bool) or not isinstance(width, int) or width <= 0:
                raise ValueError("width must be a positive integer")
            if isinstance(eps, bool) or not isinstance(eps, (int, float)) or not math.isfinite(eps) or eps <= 0:
                raise ValueError("eps must be finite and positive")
            self.weight = nn.Parameter(torch.ones(width))
            self.eps = eps

        def forward(self, value: torch.Tensor) -> torch.Tensor:
            scale = torch.rsqrt(value.float().pow(2).mean(dim=-1, keepdim=True) + self.eps)
            return value * scale.to(value.dtype) * self.weight.to(value.dtype)


    class FixedBlockSequenceCompressor(nn.Module):
        """Map X consecutive token embeddings to one mask-aware super-embedding.

        IMPORTANT: this operation is bidirectional *within each block*. A slot
        includes every valid token in its source block, so it must only condition
        targets strictly after that block (or be paired with a separately trained
        partial-block causal state). Using it to predict a token inside its own
        block leaks future-token information.

        Layout contract: valid tokens must form a contiguous prefix in each row;
        padding is right-sided only. Left padding and interior mask holes are
        rejected because fixed block boundaries are defined in source-token order.
        Per-sample valid-token compaction is a future extension, not implicit here.
        """

        def __init__(self, d_model: int, compression_factor: int = 2, eps: float = 1e-6):
            super().__init__()
            if isinstance(d_model, bool) or not isinstance(d_model, int) or d_model <= 0:
                raise ValueError("d_model must be a positive integer")
            if (
                isinstance(compression_factor, bool)
                or not isinstance(compression_factor, int)
                or compression_factor <= 0
            ):
                raise ValueError("compression_factor must be a positive integer")
            if isinstance(eps, bool) or not isinstance(eps, (int, float)) or not math.isfinite(eps) or eps <= 0:
                raise ValueError("eps must be finite and positive")
            self.d_model = d_model
            self.compression_factor = compression_factor
            self.pre_norm = RMSNorm(d_model, eps)
            self.projection = nn.Linear(compression_factor * d_model, d_model, bias=False)
            self.post_norm = RMSNorm(d_model, eps)
            self.reset_parameters()

        def reset_parameters(self) -> None:
            with torch.no_grad():
                self.projection.weight.zero_()
                identity = torch.eye(
                    self.d_model,
                    device=self.projection.weight.device,
                    dtype=self.projection.weight.dtype,
                ) / math.sqrt(self.compression_factor)
                for block_index in range(self.compression_factor):
                    start = block_index * self.d_model
                    end = start + self.d_model
                    self.projection.weight[:, start:end].copy_(identity)
                self.pre_norm.weight.fill_(1.0)
                self.post_norm.weight.fill_(1.0)

        def forward(
            self,
            token_embeddings: torch.Tensor,
            *,
            attention_mask: torch.Tensor | None = None,
            token_byte_offsets: torch.Tensor | None = None,
            source_byte_length: int | None = None,
        ) -> dict[str, Any]:
            _require_torch()
            if token_embeddings.ndim != 3:
                raise ValueError("token_embeddings must have shape [batch, sequence, d_model]")
            batch, sequence, width = token_embeddings.shape
            if batch <= 0 or sequence <= 0 or width != self.d_model:
                raise ValueError("token_embeddings have an invalid batch, sequence or width")
            if not token_embeddings.is_floating_point():
                raise ValueError("token_embeddings must use a floating-point dtype")
            if not torch.isfinite(token_embeddings).all().item():
                raise ValueError("token_embeddings must be finite")

            if attention_mask is None:
                valid = torch.ones(
                    (batch, sequence), device=token_embeddings.device, dtype=torch.bool
                )
            else:
                if attention_mask.shape != (batch, sequence):
                    raise ValueError("attention_mask must match [batch, sequence]")
                if attention_mask.device != token_embeddings.device:
                    raise ValueError("attention_mask must be on the embedding device")
                if attention_mask.is_floating_point() and not torch.isfinite(attention_mask).all().item():
                    raise ValueError("attention_mask must be finite")
                if not torch.all((attention_mask == 0) | (attention_mask == 1)).item():
                    raise ValueError("attention_mask must contain only zero/one values")
                valid = attention_mask.bool()

            # Empty rows are not valid source sequences. Reject them before
            # block construction so mixed batches cannot silently carry empty samples.
            if torch.any(~valid.any(dim=1)).item():
                raise ValueError("each batch row must contain at least one valid source token")

            # Block boundaries are physical sequence positions. Until explicit
            # per-sample compaction is implemented, accept only right-padded
            # contiguous prefixes; otherwise identical content can be regrouped
            # into different blocks by left padding or mask holes.
            if sequence > 1 and torch.any(valid[:, 1:] & ~valid[:, :-1]).item():
                raise ValueError(
                    "attention_mask must be right-padded contiguous prefixes; "
                    "left padding and interior mask holes are unsupported"
                )

            if source_byte_length is not None:
                if (
                    isinstance(source_byte_length, bool)
                    or not isinstance(source_byte_length, int)
                    or source_byte_length < 0
                ):
                    raise ValueError("source_byte_length must be a non-negative integer")
                if token_byte_offsets is None:
                    raise ValueError("source_byte_length requires token_byte_offsets")

            if token_byte_offsets is not None:
                if token_byte_offsets.shape != (batch, sequence, 2):
                    raise ValueError("token_byte_offsets must have shape [batch, sequence, 2]")
                if token_byte_offsets.device != token_embeddings.device:
                    raise ValueError("token_byte_offsets must be on the embedding device")
                if token_byte_offsets.is_floating_point() or token_byte_offsets.is_complex():
                    raise ValueError("token_byte_offsets must use an integer dtype")
                if token_byte_offsets.dtype == torch.bool:
                    raise ValueError("token_byte_offsets must use an integer dtype")
                starts, ends = token_byte_offsets[..., 0], token_byte_offsets[..., 1]
                if torch.any(valid & ((starts < 0) | (ends <= starts))).item():
                    raise ValueError("valid token byte offsets must be non-empty non-negative spans")
                if source_byte_length is not None and torch.any(
                    valid & (ends > source_byte_length)
                ).item():
                    raise ValueError("valid token byte offsets exceed source_byte_length")
                for batch_index in range(batch):
                    row_starts = starts[batch_index][valid[batch_index]]
                    row_ends = ends[batch_index][valid[batch_index]]
                    if row_starts.numel() > 1 and torch.any(
                        row_starts[1:] < row_ends[:-1]
                    ).item():
                        raise ValueError(
                            "valid token byte offsets must be monotonic and non-overlapping"
                        )

            factor = self.compression_factor
            slots = (sequence + factor - 1) // factor
            padded_length = slots * factor
            padding = padded_length - sequence
            if padding:
                padded_embeddings = torch.nn.functional.pad(token_embeddings, (0, 0, 0, padding))
                padded_valid = torch.nn.functional.pad(valid, (0, padding), value=False)
            else:
                padded_embeddings = token_embeddings
                padded_valid = valid

            if factor == 1:
                compressed = token_embeddings * valid.unsqueeze(-1).to(token_embeddings.dtype)
                slot_mask = valid
            else:
                normalized = self.pre_norm(padded_embeddings)
                normalized = normalized * padded_valid.unsqueeze(-1).to(normalized.dtype)
                grouped = normalized.reshape(batch, slots, factor, width)
                compressed = self.projection(grouped.reshape(batch, slots, factor * width))
                compressed = self.post_norm(compressed)
                slot_mask = padded_valid.reshape(batch, slots, factor).any(dim=-1)
                compressed = compressed * slot_mask.unsqueeze(-1).to(compressed.dtype)

            grouped_valid = padded_valid.reshape(batch, slots, factor)
            slot_token_counts = grouped_valid.sum(dim=-1)
            source_positions = torch.arange(sequence, device=token_embeddings.device)
            token_to_slot = torch.where(
                valid,
                source_positions.unsqueeze(0) // factor,
                torch.full((batch, sequence), -1, device=token_embeddings.device, dtype=torch.long),
            )
            result: dict[str, Any] = {
                "compressed_embeddings": compressed,
                "slot_mask": slot_mask,
                "slot_token_counts": slot_token_counts,
                "token_to_slot": token_to_slot,
                "source_token_count": valid.sum(dim=1),
                "compressed_slot_count": slot_mask.sum(dim=1),
                "compression_factor": factor,
                "slot_source_token_ranges": torch.stack(
                    (
                        torch.arange(slots, device=token_embeddings.device) * factor,
                        torch.clamp(
                            (torch.arange(slots, device=token_embeddings.device) + 1) * factor,
                            max=sequence,
                        ),
                    ),
                    dim=-1,
                ),
                "causal_contract": "slot_is_safe_only_for_targets_after_its_source_block",
            }
            if token_byte_offsets is not None:
                spans = torch.zeros(
                    (batch, slots, 2), device=token_embeddings.device,
                    dtype=token_byte_offsets.dtype,
                )
                for batch_index in range(batch):
                    for slot_index in range(slots):
                        source_indices = torch.nonzero(
                            grouped_valid[batch_index, slot_index], as_tuple=False
                        ).flatten()
                        if source_indices.numel() == 0:
                            continue
                        absolute = slot_index * factor + source_indices
                        spans[batch_index, slot_index, 0] = token_byte_offsets[
                            batch_index, absolute, 0
                        ].min()
                        spans[batch_index, slot_index, 1] = token_byte_offsets[
                            batch_index, absolute, 1
                        ].max()
                result["slot_byte_spans"] = spans
                if source_byte_length is not None:
                    result["source_byte_length"] = source_byte_length
            return result
else:  # pragma: no cover
    class FixedBlockSequenceCompressor:
        def __init__(self, *args, **kwargs):
            _require_torch()
