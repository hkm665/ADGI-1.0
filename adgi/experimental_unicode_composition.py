"""Research-only interaction-aware composition for factorized Unicode codes.

This module is deliberately not wired into the default ADGI model. It tests
whether pairwise and joint three-field interactions add useful representational
capacity beyond the current additive high + middle + low embedding.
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

from .natural_language_codec import RAW_UNICODE_BASE


def _require_torch() -> None:
    if torch is None:
        raise RuntimeError("PyTorch is required for Unicode composition research") from _TORCH_IMPORT_ERROR


if torch is not None:
    class InteractionAwareUnicodeEmbedding(nn.Module):
        """Compose Unicode 5/8/8 fields with bounded-rank interactions.

        The additive path exactly mirrors FixedWidthCodeEmbedding's Unicode
        fallback. Three pairwise products and one joint triple product are
        projected back as residuals. Rank bounds the interaction capacity;
        no dense Unicode table or Cartesian pair/triple table is allocated.
        """

        def __init__(self, d_model: int, interaction_rank: int = 16):
            super().__init__()
            for name, value in (("d_model", d_model), ("interaction_rank", interaction_rank)):
                if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                    raise ValueError(f"{name} must be a positive integer")
            self.d_model = d_model
            self.interaction_rank = interaction_rank
            self.high_embedding = nn.Embedding(17, d_model)
            self.middle_embedding = nn.Embedding(256, d_model)
            self.low_embedding = nn.Embedding(256, d_model)
            self.high_projection = nn.Linear(d_model, interaction_rank, bias=False)
            self.middle_projection = nn.Linear(d_model, interaction_rank, bias=False)
            self.low_projection = nn.Linear(d_model, interaction_rank, bias=False)
            self.pairwise_output = nn.Linear(3 * interaction_rank, d_model, bias=False)
            self.triple_output = nn.Linear(interaction_rank, d_model, bias=False)
            self.pairwise_scale = nn.Parameter(torch.tensor(0.1))
            self.triple_scale = nn.Parameter(torch.tensor(0.1))

        def forward(self, codes):
            if codes.dtype not in (torch.int32, torch.int64) or codes.dtype == torch.bool:
                raise TypeError("ADGI codes must use int32 or int64 tensors")
            scalar = codes.to(dtype=torch.long) - RAW_UNICODE_BASE
            if bool(((scalar < 0) | (scalar >= 0x110000)).any().item()):
                raise ValueError("codes must be Unicode fallback code values")
            if bool(((scalar >= 0xD800) & (scalar <= 0xDFFF)).any().item()):
                raise ValueError("surrogate values are not Unicode scalar codes")

            high = torch.bitwise_right_shift(scalar, 16)
            middle = torch.bitwise_and(torch.bitwise_right_shift(scalar, 8), 0xFF)
            low = torch.bitwise_and(scalar, 0xFF)
            high_vector = self.high_embedding(high)
            middle_vector = self.middle_embedding(middle)
            low_vector = self.low_embedding(low)
            additive = high_vector + middle_vector + low_vector

            high_factor = self.high_projection(high_vector)
            middle_factor = self.middle_projection(middle_vector)
            low_factor = self.low_projection(low_vector)
            pairwise = torch.cat(
                (
                    high_factor * middle_factor,
                    high_factor * low_factor,
                    middle_factor * low_factor,
                ),
                dim=-1,
            )
            triple = high_factor * middle_factor * low_factor
            return (
                additive
                + self.pairwise_scale * self.pairwise_output(pairwise)
                + self.triple_scale * self.triple_output(triple)
            )

else:  # pragma: no cover
    class InteractionAwareUnicodeEmbedding:  # type: ignore[no-redef]
        def __init__(self, *args, **kwargs):
            _require_torch()
