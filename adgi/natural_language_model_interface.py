"""Sparse/factorized model interface for ADGI fixed-width natural-language codes."""
from __future__ import annotations

from typing import Sequence

try:
    import torch
    from torch import nn
    from torch.nn import functional as F
except ImportError as exc:  # pragma: no cover
    torch = nn = F = None
    _TORCH_IMPORT_ERROR = exc
else:
    _TORCH_IMPORT_ERROR = None

from .experimental_unicode_composition import InteractionAwareUnicodeEmbedding
from .natural_language_codec import (
    BOS_CODE, DICTIONARY_CODE_BASE, EOS_CODE, PAD_CODE,
    RAW_UNICODE_BASE, RAW_UNICODE_LIMIT, UINT32_MAX,
)

# Unicode scalar values are split into 5 + 8 + 8 bits, avoiding a dense
# 1.1-million-row embedding or output matrix.
UNICODE_HIGH_SIZE = (0x10FFFF >> 16) + 1
UNICODE_MID_SIZE = 256
UNICODE_LOW_SIZE = 256
INVALID_SURROGATE_MID = tuple(range(0xD8, 0xE0))


def _require_torch() -> None:
    if torch is None:
        raise RuntimeError("PyTorch is required for the fixed-width code model interface") from _TORCH_IMPORT_ERROR


def _validated_dictionary_codes(values: Sequence[int]) -> list[int]:
    result = list(values)
    if any(isinstance(value, bool) or not isinstance(value, int) for value in result):
        raise TypeError("dictionary codes must be integers")
    if any(value < DICTIONARY_CODE_BASE or value > UINT32_MAX for value in result):
        raise ValueError("dictionary codes must use the ADGI dictionary code range")
    if len(set(result)) != len(result):
        raise ValueError("dictionary codes must be unique")
    return sorted(result)


if torch is not None:
    class FixedWidthCodeEmbedding(nn.Module):
        """Embed stable 32-bit ADGI codes using sparse and factorized tables."""

        def __init__(
            self, dictionary_codes: Sequence[int], d_model: int, *,
            unicode_interaction_mode: str = "additive", unicode_interaction_rank: int = 16,
        ):
            super().__init__()
            if unicode_interaction_mode not in ("additive", *InteractionAwareUnicodeEmbedding.MODES):
                raise ValueError("unsupported Unicode interaction mode")
            if unicode_interaction_mode != "additive":
                self._pending_unicode_interaction = (unicode_interaction_mode, unicode_interaction_rank)
            else:
                self._pending_unicode_interaction = None
            if isinstance(d_model, bool) or not isinstance(d_model, int) or d_model <= 0:
                raise ValueError("d_model must be a positive integer")
            codes = _validated_dictionary_codes(dictionary_codes)
            self.register_buffer("dictionary_codes", torch.tensor(codes, dtype=torch.long), persistent=True)
            self.dictionary_embedding = nn.Embedding(max(1, len(codes)), d_model)
            self.special_embedding = nn.Embedding(3, d_model, padding_idx=PAD_CODE)
            self.unicode_high_embedding = nn.Embedding(UNICODE_HIGH_SIZE, d_model)
            self.unicode_mid_embedding = nn.Embedding(UNICODE_MID_SIZE, d_model)
            self.unicode_low_embedding = nn.Embedding(UNICODE_LOW_SIZE, d_model)
            self.d_model = d_model
            self.unicode_interaction = None
            if self._pending_unicode_interaction is not None:
                mode, rank = self._pending_unicode_interaction
                self.unicode_interaction = InteractionAwareUnicodeEmbedding(
                    d_model, rank, mode,
                    field_embeddings=(
                        self.unicode_high_embedding,
                        self.unicode_mid_embedding,
                        self.unicode_low_embedding,
                    ),
                )
            del self._pending_unicode_interaction

        def forward(self, codes):
            if codes.dtype not in (torch.int32, torch.int64) or codes.dtype == torch.bool:
                raise TypeError("ADGI codes must use int32 or int64 tensors")
            flat = codes.to(dtype=torch.long).reshape(-1)
            special = (flat >= PAD_CODE) & (flat <= EOS_CODE)
            raw_range = (flat >= RAW_UNICODE_BASE) & (flat < RAW_UNICODE_LIMIT)
            raw_scalar = flat - RAW_UNICODE_BASE
            surrogate = (raw_scalar >= 0xD800) & (raw_scalar <= 0xDFFF)
            raw = raw_range & ~surrogate
            dictionary = torch.zeros_like(special)
            dictionary_indices = torch.zeros_like(flat)
            if self.dictionary_codes.numel():
                positions = torch.searchsorted(self.dictionary_codes, flat.clamp_min(DICTIONARY_CODE_BASE))
                safe_positions = positions.clamp_max(self.dictionary_codes.numel() - 1)
                dictionary = (positions < self.dictionary_codes.numel()) & (self.dictionary_codes[safe_positions] == flat)
                dictionary_indices = safe_positions
            valid = special | raw | dictionary
            if not bool(valid.all().item()):
                raise ValueError(f"unknown fixed-width ADGI code: {int(flat[~valid][0].item())}")

            result = torch.zeros((flat.numel(), self.d_model), device=flat.device, dtype=self.special_embedding.weight.dtype)
            if special.any():
                result[special] = self.special_embedding(flat[special])
            if raw.any():
                scalar = flat[raw] - RAW_UNICODE_BASE
                high = torch.bitwise_right_shift(scalar, 16)
                middle = torch.bitwise_and(torch.bitwise_right_shift(scalar, 8), 0xFF)
                low = torch.bitwise_and(scalar, 0xFF)
                if self.unicode_interaction is not None:
                    if self.unicode_interaction.interaction_mode == "shuffled_control":
                        # Preserve batch/document and sequence axes so the
                        # shuffled control cannot exchange fields across docs.
                        shaped_codes = codes.reshape(-1, codes.shape[-1]) if codes.ndim >= 2 else codes.reshape(1, -1)
                        shaped_raw = raw.reshape_as(shaped_codes)
                        shaped_result = torch.zeros(
                            (*shaped_codes.shape, self.d_model),
                            device=flat.device,
                            dtype=self.special_embedding.weight.dtype,
                        )
                        for row_index in range(shaped_codes.shape[0]):
                            positions = shaped_raw[row_index].nonzero(as_tuple=False).flatten()
                            if positions.numel():
                                selected = shaped_codes[row_index].index_select(0, positions).unsqueeze(0)
                                composed = self.unicode_interaction(selected).squeeze(0)
                                shaped_result[row_index, positions] = composed
                        result[raw] = shaped_result.reshape(-1, self.d_model)[raw]
                    else:
                        result[raw] = self.unicode_interaction(flat[raw])
                else:
                    result[raw] = (
                        self.unicode_high_embedding(high)
                        + self.unicode_mid_embedding(middle)
                        + self.unicode_low_embedding(low)
                    )
            if dictionary.any():
                result[dictionary] = self.dictionary_embedding(dictionary_indices[dictionary])
            return result.reshape(*codes.shape, self.d_model)


    class FixedWidthCodeOutputHead(nn.Module):
        """Factorized next-code head for special, dictionary and Unicode codes."""

        KIND_SPECIAL = 0
        KIND_DICTIONARY = 1
        KIND_UNICODE = 2

        def __init__(self, dictionary_codes: Sequence[int], d_model: int):
            super().__init__()
            if isinstance(d_model, bool) or not isinstance(d_model, int) or d_model <= 0:
                raise ValueError("d_model must be a positive integer")
            codes = _validated_dictionary_codes(dictionary_codes)
            self.register_buffer("dictionary_codes", torch.tensor(codes, dtype=torch.long), persistent=True)
            self.dictionary_size = len(codes)
            self.kind_head = nn.Linear(d_model, 3)
            self.special_head = nn.Linear(d_model, 3)
            self.dictionary_head = nn.Linear(d_model, max(1, self.dictionary_size))
            # Active rows define the conditional dictionary support. Inactive
            # newly registered codes receive exactly zero probability until
            # an explicit activation step.
            self.register_buffer(
                "active_dictionary_mask",
                torch.ones(self.dictionary_size, dtype=torch.bool),
                persistent=True,
            )
            self.unicode_high_head = nn.Linear(d_model, UNICODE_HIGH_SIZE)
            self.unicode_high_context = nn.Embedding(UNICODE_HIGH_SIZE, d_model)
            self.unicode_mid_head = nn.Linear(d_model, UNICODE_MID_SIZE)
            self.unicode_mid_context = nn.Embedding(UNICODE_MID_SIZE, d_model)
            self.unicode_low_head = nn.Linear(d_model, UNICODE_LOW_SIZE)

        def _load_from_state_dict(
            self, state_dict, prefix, local_metadata, strict,
            missing_keys, unexpected_keys, error_msgs,
        ):
            # Older checkpoints used independent Unicode byte heads. Zero
            # conditioning embeddings preserve their original distribution.
            for name, parameter in (
                ("unicode_high_context.weight", self.unicode_high_context.weight),
                ("unicode_mid_context.weight", self.unicode_mid_context.weight),
            ):
                key = prefix + name
                if key not in state_dict:
                    state_dict[key] = torch.zeros_like(parameter)
            super()._load_from_state_dict(
                state_dict, prefix, local_metadata, strict,
                missing_keys, unexpected_keys, error_msgs,
            )

        def set_active_dictionary_codes(self, active_codes):
            """Set the exact active dictionary support by stable code identity."""
            values = list(active_codes)
            if any(isinstance(code, bool) or not isinstance(code, int) for code in values):
                raise TypeError("active dictionary codes must be integers")
            if len(values) != len(set(values)):
                raise ValueError("active dictionary codes must be unique")
            positions = {code: index for index, code in enumerate(self.dictionary_codes.tolist())}
            unknown = [code for code in values if code not in positions]
            if unknown:
                raise ValueError(f"active code is not in this codebook: {unknown[0]}")
            mask = torch.zeros_like(self.active_dictionary_mask)
            for code in values:
                mask[positions[code]] = True
            self.active_dictionary_mask.copy_(mask)

        def forward(self, hidden_states):
            if hidden_states.shape[-1] != self.kind_head.in_features:
                raise ValueError("hidden-state width does not match code output head")
            kind_logits = self.kind_head(hidden_states)
            if self.dictionary_size == 0 or not bool(self.active_dictionary_mask.any().item()):
                kind_logits = kind_logits.clone()
                kind_logits[..., self.KIND_DICTIONARY] = float("-inf")
            special_logits = self.special_head(hidden_states).clone()
            special_logits[..., PAD_CODE] = float("-inf")
            dictionary_logits = self.dictionary_head(hidden_states)
            if self.dictionary_size:
                dictionary_logits = dictionary_logits.masked_fill(
                    ~self.active_dictionary_mask, float("-inf")
                )
            return {
                "kind_logits": kind_logits,
                "special_logits": special_logits,
                "dictionary_logits": dictionary_logits,
                "unicode_high_logits": self.unicode_high_head(hidden_states),
                "unicode_mid_logits": self.unicode_mid_head(hidden_states),
                "unicode_low_logits": self.unicode_low_head(hidden_states),
            }

        def loss(self, hidden_states, target_codes, *, ignore_pad: bool = True):
            if target_codes.shape != hidden_states.shape[:-1]:
                raise ValueError("target code shape must match hidden-state batch/sequence dimensions")
            if target_codes.dtype not in (torch.int32, torch.int64) or target_codes.dtype == torch.bool:
                raise TypeError("target codes must use int32 or int64 tensors")
            flat = target_codes.to(torch.long).reshape(-1)
            hidden = hidden_states.reshape(-1, hidden_states.shape[-1])
            valid = flat.ne(PAD_CODE) if ignore_pad else torch.ones_like(flat, dtype=torch.bool)
            if not valid.any():
                raise ValueError("code loss requires at least one non-padding target")
            special = (flat >= BOS_CODE) & (flat <= EOS_CODE) & valid
            raw_range = (flat >= RAW_UNICODE_BASE) & (flat < RAW_UNICODE_LIMIT)
            raw_scalar = flat - RAW_UNICODE_BASE
            surrogate = (raw_scalar >= 0xD800) & (raw_scalar <= 0xDFFF)
            raw = raw_range & ~surrogate & valid
            dictionary = torch.zeros_like(valid)
            dictionary_indices = torch.zeros_like(flat)
            if self.dictionary_size:
                positions = torch.searchsorted(self.dictionary_codes, flat.clamp_min(DICTIONARY_CODE_BASE))
                safe_positions = positions.clamp_max(self.dictionary_size - 1)
                dictionary = (positions < self.dictionary_size) & (self.dictionary_codes[safe_positions] == flat) & valid
                dictionary_indices = safe_positions
            recognized = special | raw | dictionary | (~valid)
            if not bool(recognized.all().item()):
                raise ValueError(f"target contains unknown fixed-width ADGI code: {int(flat[~recognized][0].item())}")
            if dictionary.any() and not bool(self.active_dictionary_mask[dictionary_indices[dictionary]].all().item()):
                raise ValueError("target dictionary code is registered but not yet active")

            kind_target = torch.full_like(flat, self.KIND_SPECIAL)
            kind_target[dictionary] = self.KIND_DICTIONARY
            kind_target[raw] = self.KIND_UNICODE
            outputs = self.forward(hidden)
            kind_loss = F.cross_entropy(outputs["kind_logits"][valid], kind_target[valid])
            zero = hidden.sum() * 0.0
            special_loss = F.cross_entropy(outputs["special_logits"][special], flat[special]) if special.any() else zero
            dictionary_loss = (
                F.cross_entropy(outputs["dictionary_logits"][dictionary], dictionary_indices[dictionary])
                if dictionary.any() else zero
            )
            if raw.any():
                scalar = flat[raw] - RAW_UNICODE_BASE
                high = torch.bitwise_right_shift(scalar, 16)
                middle = torch.bitwise_and(torch.bitwise_right_shift(scalar, 8), 0xFF)
                low = torch.bitwise_and(scalar, 0xFF)
                raw_hidden = hidden[raw]
                high_logits = self.unicode_high_head(raw_hidden)
                high_context = self.unicode_high_context(high)
                middle_logits = self.unicode_mid_head(raw_hidden + high_context).clone()
                invalid_middle = torch.zeros_like(middle_logits, dtype=torch.bool)
                invalid_middle[:, list(INVALID_SURROGATE_MID)] = True
                invalid_middle &= high.eq(0).unsqueeze(-1)
                middle_logits = middle_logits.masked_fill(invalid_middle, float("-inf"))
                middle_context = self.unicode_mid_context(middle)
                low_logits = self.unicode_low_head(raw_hidden + high_context + middle_context)
                unicode_loss = (
                    F.cross_entropy(high_logits, high)
                    + F.cross_entropy(middle_logits, middle)
                    + F.cross_entropy(low_logits, low)
                )
            else:
                unicode_loss = zero
            total = kind_loss + special_loss + dictionary_loss + unicode_loss
            return {
                "loss": total, "kind_loss": kind_loss, "special_loss": special_loss,
                "dictionary_loss": dictionary_loss, "unicode_loss": unicode_loss,
            }

        @torch.no_grad()
        def predict_codes(self, hidden_states):
            outputs = self.forward(hidden_states)
            kinds = outputs["kind_logits"].argmax(dim=-1)
            result = torch.empty_like(kinds, dtype=torch.long)
            special_mask = kinds.eq(self.KIND_SPECIAL)
            dictionary_mask = kinds.eq(self.KIND_DICTIONARY)
            unicode_mask = kinds.eq(self.KIND_UNICODE)
            if special_mask.any():
                result[special_mask] = outputs["special_logits"][special_mask].argmax(dim=-1)
            if dictionary_mask.any():
                if not self.dictionary_size:
                    raise RuntimeError("dictionary kind was selected with an empty dictionary")
                indices = outputs["dictionary_logits"][dictionary_mask, :self.dictionary_size].argmax(dim=-1)
                result[dictionary_mask] = self.dictionary_codes[indices]
            if unicode_mask.any():
                unicode_hidden = hidden_states[unicode_mask]
                high = self.unicode_high_head(unicode_hidden).argmax(dim=-1)
                high_context = self.unicode_high_context(high)
                middle_logits = self.unicode_mid_head(unicode_hidden + high_context).clone()
                invalid_middle = torch.zeros_like(middle_logits, dtype=torch.bool)
                invalid_middle[:, list(INVALID_SURROGATE_MID)] = True
                invalid_middle &= high.eq(0).unsqueeze(-1)
                middle = middle_logits.masked_fill(invalid_middle, float("-inf")).argmax(dim=-1)
                middle_context = self.unicode_mid_context(middle)
                low = self.unicode_low_head(unicode_hidden + high_context + middle_context).argmax(dim=-1)
                result[unicode_mask] = RAW_UNICODE_BASE + (high << 16) + (middle << 8) + low
            return result

    class ContextPrototypeBank(nn.Module):
        """Context-selectable prototypes for one stable ADGI code per expression.

        A code remains globally unique. Its contextual realization may select
        among several representative parent-model occurrence states.
        """

        def __init__(self, dictionary_codes: Sequence[int], d_model: int, max_prototypes: int = 4):
            super().__init__()
            if isinstance(d_model, bool) or not isinstance(d_model, int) or d_model <= 0:
                raise ValueError("d_model must be a positive integer")
            if isinstance(max_prototypes, bool) or not isinstance(max_prototypes, int) or max_prototypes < 1:
                raise ValueError("max_prototypes must be a positive integer")
            codes = _validated_dictionary_codes(dictionary_codes)
            self.register_buffer("dictionary_codes", torch.tensor(codes, dtype=torch.long), persistent=True)
            self.d_model = d_model
            self.max_prototypes = max_prototypes
            self.register_buffer(
                "prototypes", torch.zeros(len(codes), max_prototypes, d_model), persistent=True
            )
            self.register_buffer(
                "prototype_mask", torch.zeros(len(codes), max_prototypes, dtype=torch.bool), persistent=True
            )

        @torch.no_grad()
        def set_code_prototypes(self, code: int, occurrence_vectors):
            """Keep up to K deterministic, diverse observed context vectors.

            This is representative selection, not learned clustering. Input
            order does not affect the selected set (lexicographic canonicalization
            precedes farthest-first selection).
            """
            if isinstance(code, bool) or not isinstance(code, int):
                raise TypeError("code must be an integer ADGI dictionary code")
            positions = torch.searchsorted(self.dictionary_codes, torch.tensor(
                code, device=self.dictionary_codes.device, dtype=torch.long
            ))
            if positions >= self.dictionary_codes.numel() or int(self.dictionary_codes[positions].item()) != code:
                raise ValueError(f"unknown dictionary code: {code}")
            values = torch.as_tensor(
                occurrence_vectors, device=self.prototypes.device, dtype=self.prototypes.dtype
            )
            if values.ndim != 2 or values.shape[1] != self.d_model or values.shape[0] == 0:
                raise ValueError(f"occurrence vectors must have shape [N, {self.d_model}] with N > 0")
            if not bool(torch.isfinite(values).all().item()):
                raise ValueError("occurrence vectors must be finite")
            # Canonical row order makes tie-breaking independent of corpus order.
            order = sorted(range(values.shape[0]), key=lambda i: tuple(float(x) for x in values[i].tolist()))
            values = values[order]
            # Exact duplicate contexts add no representational capacity. Remove
            # them before farthest-first selection so K is an upper bound, not
            # a reason to store repeated copies of the same vector.
            values = torch.unique(values, dim=0, sorted=True)
            center = values.mean(dim=0)
            first = int(torch.linalg.vector_norm(values - center, dim=1).argmax().item())
            selected = [first]
            while len(selected) < min(self.max_prototypes, values.shape[0]):
                distances = torch.cdist(values.unsqueeze(0), values[selected].unsqueeze(0)).squeeze(0)
                nearest = distances.min(dim=1).values
                nearest[selected] = -1
                selected.append(int(nearest.argmax().item()))
            row = int(positions.item())
            self.prototypes[row].zero_()
            self.prototype_mask[row].zero_()
            chosen = values[selected]
            self.prototypes[row, :chosen.shape[0]].copy_(chosen)
            self.prototype_mask[row, :chosen.shape[0]] = True
            return {"code": code, "prototype_count": int(chosen.shape[0])}

        def forward(self, codes, context_queries):
            if codes.dtype not in (torch.int32, torch.int64) or codes.dtype == torch.bool:
                raise TypeError("ADGI codes must use int32 or int64 tensors")
            if codes.shape != context_queries.shape[:-1] or context_queries.shape[-1] != self.d_model:
                raise ValueError("codes and context_queries must have matching leading dimensions and d_model")
            if not context_queries.is_floating_point():
                raise TypeError("context_queries must be floating-point")
            if codes.device != self.dictionary_codes.device:
                raise ValueError("codes must be on the same device as the prototype bank")
            if context_queries.device != self.prototypes.device:
                raise ValueError("context_queries must be on the same device as the prototype bank")
            if codes.device != context_queries.device:
                raise ValueError("codes and context_queries must be on the same device")
            if not bool(torch.isfinite(context_queries).all().item()):
                raise ValueError("context_queries must be finite")
            flat = codes.to(torch.long).reshape(-1)
            query = context_queries.reshape(-1, self.d_model)
            selected = torch.zeros(
                (flat.numel(), self.d_model), device=query.device, dtype=query.dtype
            )
            has_prototypes = torch.zeros(flat.numel(), device=query.device, dtype=torch.bool)
            if self.dictionary_codes.numel():
                positions = torch.searchsorted(self.dictionary_codes, flat)
                safe = positions.clamp_max(self.dictionary_codes.numel() - 1)
                known_dictionary = (
                    (positions < self.dictionary_codes.numel())
                    & self.dictionary_codes[safe].eq(flat)
                )
                dictionary_range = flat.ge(DICTIONARY_CODE_BASE)
                unknown_dictionary = dictionary_range & ~known_dictionary
                if unknown_dictionary.any():
                    raise ValueError(
                        f"unknown dictionary code: {int(flat[unknown_dictionary][0].item())}"
                    )
                if known_dictionary.any():
                    rows = torch.nonzero(known_dictionary, as_tuple=False).squeeze(-1)
                    bank_rows = safe[rows]
                    mask = self.prototype_mask[bank_rows]
                    active_rows = mask.any(dim=-1)
                    if active_rows.any():
                        target_rows = rows[active_rows]
                        bank = self.prototypes[bank_rows[active_rows]].to(dtype=query.dtype)
                        active_mask = mask[active_rows]
                        active_query = query[target_rows]
                        scores = torch.einsum("nd,nkd->nk", active_query, bank) / (self.d_model ** 0.5)
                        scores = scores.masked_fill(~active_mask, float("-inf"))
                        weights = torch.softmax(scores, dim=-1)
                        selected[target_rows] = torch.einsum("nk,nkd->nd", weights, bank)
                        has_prototypes[target_rows] = True
            return selected.reshape(*codes.shape, self.d_model), has_prototypes.reshape(codes.shape)


    class ContextualCodeEmbedding(nn.Module):
        """Combine stable-code embeddings with context-selected prototypes."""

        def __init__(self, base_embedding: FixedWidthCodeEmbedding, prototype_bank: ContextPrototypeBank):
            super().__init__()
            if base_embedding.d_model != prototype_bank.d_model:
                raise ValueError("base embedding and prototype bank dimensions differ")
            if not torch.equal(base_embedding.dictionary_codes, prototype_bank.dictionary_codes):
                raise ValueError("base embedding and prototype bank codebooks differ")
            self.base_embedding = base_embedding
            self.prototype_bank = prototype_bank
            # Parent-model context vectors and current-model code embeddings
            # need not share a coordinate basis even when their widths match.
            self.context_projection = nn.Linear(base_embedding.d_model, base_embedding.d_model, bias=False)
            nn.init.eye_(self.context_projection.weight)
            self.context_gate = nn.Parameter(torch.tensor(-2.0))

        def forward(self, codes, context_queries):
            base = self.base_embedding(codes)
            if context_queries.shape != base.shape:
                raise ValueError("context_queries must match the embedded code tensor shape")
            contextual, has_prototypes = self.prototype_bank(codes, context_queries)
            projected = self.context_projection(contextual.to(dtype=base.dtype))
            return base + (
                torch.sigmoid(self.context_gate)
                * projected
                * has_prototypes.unsqueeze(-1).to(base.dtype)
            )

else:  # pragma: no cover
    class FixedWidthCodeEmbedding:  # type: ignore[no-redef]
        def __init__(self, *args, **kwargs):
            _require_torch()

    class FixedWidthCodeOutputHead:  # type: ignore[no-redef]
        def __init__(self, *args, **kwargs):
            _require_torch()

    class ContextPrototypeBank:  # type: ignore[no-redef]
        def __init__(self, *args, **kwargs):
            _require_torch()

    class ContextualCodeEmbedding:  # type: ignore[no-redef]
        def __init__(self, *args, **kwargs):
            _require_torch()
