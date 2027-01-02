"""Research-only interaction-aware composition for factorized Unicode codes.

This module is deliberately not wired into the default ADGI model. It supports
parameter-inventory-matched ablations so interaction gains can be separated
from gains caused merely by allocating more parameters.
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

        Modes retain the same parameter inventory:
        - full: pairwise and joint triple interactions;
        - pairwise_only: pairwise interactions, triple branch disabled;
        - additive_control: additive baseline, interaction parameters retained;
        - shuffled_control: independently permute field factors across token
          positions before composing interactions, breaking within-codepoint
          field association while preserving each field's marginal samples.

        The additive path is unchanged in every mode. Shuffling is an explicit
        research control, not an inference-time production behavior.
        """

        MODES = ("full", "pairwise_only", "additive_control", "shuffled_control")

        def __init__(
            self, d_model: int, interaction_rank: int = 16,
            interaction_mode: str = "full", field_embeddings=None,
        ):
            super().__init__()
            for name, value in (("d_model", d_model), ("interaction_rank", interaction_rank)):
                if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                    raise ValueError(f"{name} must be a positive integer")
            if interaction_mode not in self.MODES:
                raise ValueError(f"interaction_mode must be one of {self.MODES}")
            self.d_model = d_model
            self.interaction_rank = interaction_rank
            self.interaction_mode = interaction_mode
            if field_embeddings is None:
                self.high_embedding = nn.Embedding(17, d_model)
                self.middle_embedding = nn.Embedding(256, d_model)
                self.low_embedding = nn.Embedding(256, d_model)
            else:
                if len(field_embeddings) != 3:
                    raise ValueError("field_embeddings must contain high, middle and low tables")
                expected = ((17, d_model), (256, d_model), (256, d_model))
                for table, shape in zip(field_embeddings, expected):
                    if not isinstance(table, nn.Embedding) or tuple(table.weight.shape) != shape:
                        raise ValueError("field embedding table has an incompatible shape")
                # These tables are owned and serialized by FixedWidthCodeEmbedding.
                # Keep non-registering references here to avoid duplicate state keys.
                object.__setattr__(self, "high_embedding", field_embeddings[0])
                object.__setattr__(self, "middle_embedding", field_embeddings[1])
                object.__setattr__(self, "low_embedding", field_embeddings[2])
            self.high_projection = nn.Linear(d_model, interaction_rank, bias=False)
            self.middle_projection = nn.Linear(d_model, interaction_rank, bias=False)
            self.low_projection = nn.Linear(d_model, interaction_rank, bias=False)
            self.pairwise_output = nn.Linear(3 * interaction_rank, d_model, bias=False)
            self.triple_output = nn.Linear(interaction_rank, d_model, bias=False)
            self.pairwise_scale = nn.Parameter(torch.tensor(0.1))
            self.triple_scale = nn.Parameter(torch.tensor(0.1))

        @staticmethod
        def _shuffle_positions(value):
            # Shuffle only along each sequence axis; never mix tokens across
            # separate batch examples/documents.
            sequence_length = value.shape[-2]
            if sequence_length < 2:
                return value
            permutation = torch.rand(
                value.shape[:-2] + (sequence_length,), device=value.device
            ).argsort(dim=-1)
            gather_index = permutation.unsqueeze(-1).expand_as(value)
            return torch.gather(value, dim=-2, index=gather_index)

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

            if self.interaction_mode == "additive_control":
                return additive
            if self.interaction_mode == "shuffled_control":
                high_vector = self._shuffle_positions(high_vector)
                middle_vector = self._shuffle_positions(middle_vector)
                low_vector = self._shuffle_positions(low_vector)

            high_factor = self.high_projection(high_vector)
            middle_factor = self.middle_projection(middle_vector)
            low_factor = self.low_projection(low_vector)
            pairwise = torch.cat(
                (high_factor * middle_factor, high_factor * low_factor, middle_factor * low_factor),
                dim=-1,
            )
            result = additive + self.pairwise_scale * self.pairwise_output(pairwise)
            if self.interaction_mode == "full":
                triple = high_factor * middle_factor * low_factor
                result = result + self.triple_scale * self.triple_output(triple)
            return result

else:  # pragma: no cover
    class InteractionAwareUnicodeEmbedding:  # type: ignore[no-redef]
        def __init__(self, *args, **kwargs):
            _require_torch()
