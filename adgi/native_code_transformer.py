"""Native Transformer encoder for ADGI fixed-width natural-language codes.

The model consumes ADGI uint32 code values directly. It does not call a
conventional tokenizer or accept conventional Token IDs. The encoder exposes
one contextual hidden state per ADGI code position, preserving alignment with
the codec's original-text character spans.
"""
from __future__ import annotations

from typing import Sequence

try:
    import torch
    from torch import nn
except ImportError as exc:  # pragma: no cover
    torch = nn = None
    _TORCH_IMPORT_ERROR = exc
else:
    _TORCH_IMPORT_ERROR = None

from .natural_language_codec import (
    PAD_CODE,
    FixedWidthNaturalLanguageCodec,
)
from .natural_language_model_interface import FixedWidthCodeEmbedding


def _require_torch() -> None:
    if torch is None:
        raise RuntimeError("PyTorch is required for ADGI native code Transformer") from _TORCH_IMPORT_ERROR


if torch is not None:
    from .native_code_objective import ADGIJointCodeObjective

    class ADGINativeContextEncoder(nn.Module):
        """Pre-norm Transformer encoder over ADGI information-unit codes.

        Args:
            dictionary_codes: Stable dictionary codes admitted by the codec.
            d_model: Transformer hidden width.
            n_heads: Attention heads; d_model must be divisible by n_heads.
            n_layers: Number of Transformer encoder layers.
            ff_dim: Feed-forward hidden width (defaults to 4*d_model).
            dropout: Transformer dropout.
            max_sequence_length: Maximum number of ADGI code positions.
            causal: If true, each position can attend only to itself and its
                left context. If false, use bidirectional contextualization.
        """

        def __init__(
            self,
            dictionary_codes: Sequence[int],
            d_model: int = 256,
            n_heads: int = 8,
            n_layers: int = 6,
            ff_dim: int | None = None,
            dropout: float = 0.1,
            max_sequence_length: int = 2048,
            causal: bool = True,
            unicode_interaction_mode: str = "additive",
            unicode_interaction_rank: int = 16,
        ):
            super().__init__()
            for name, value in (
                ("d_model", d_model),
                ("n_heads", n_heads),
                ("n_layers", n_layers),
                ("max_sequence_length", max_sequence_length),
            ):
                if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                    raise ValueError(f"{name} must be a positive integer")
            if d_model % n_heads:
                raise ValueError("d_model must be divisible by n_heads")
            if ff_dim is None:
                ff_dim = 4 * d_model
            if isinstance(ff_dim, bool) or not isinstance(ff_dim, int) or ff_dim <= 0:
                raise ValueError("ff_dim must be a positive integer")
            if not isinstance(dropout, (int, float)) or not 0.0 <= dropout < 1.0:
                raise ValueError("dropout must be in [0, 1)")
            if not isinstance(causal, bool):
                raise TypeError("causal must be bool")

            self.dictionary_codes = tuple(sorted(dictionary_codes))
            self.d_model = d_model
            self.max_sequence_length = max_sequence_length
            self.causal = causal
            self.code_embedding = FixedWidthCodeEmbedding(
                self.dictionary_codes, d_model,
                unicode_interaction_mode=unicode_interaction_mode,
                unicode_interaction_rank=unicode_interaction_rank,
            )
            self.position_embedding = nn.Embedding(max_sequence_length, d_model)
            layer = nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=n_heads,
                dim_feedforward=ff_dim,
                dropout=float(dropout),
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.transformer = nn.TransformerEncoder(layer, num_layers=n_layers)
            self.final_norm = nn.LayerNorm(d_model)

        def forward(self, code_ids, *, valid_mask=None, memory_states=None):
            """Return [batch, code_position, d_model] contextual states.

            code_ids must be an int32/int64 tensor of ADGI code values.
            valid_mask, when supplied, is boolean with True for real positions.
            PAD positions are always masked, even if a caller marks them valid.
            Optional memory_states are precomputed [batch, slots, d_model]
            representations of strictly earlier context. They are prepended as
            read-only prefix keys: memory slots attend only to memory slots,
            while code positions attend to every memory slot and causal code
            history. Returned states contain code positions only.
            """
            if not isinstance(code_ids, torch.Tensor):
                raise TypeError("code_ids must be a torch.Tensor of ADGI code values")
            if code_ids.ndim != 2 or code_ids.shape[0] == 0 or code_ids.shape[1] == 0:
                raise ValueError("code_ids must have non-empty [batch, sequence] dimensions")
            if code_ids.dtype not in (torch.int32, torch.int64) or code_ids.dtype == torch.bool:
                raise TypeError("code_ids must use int32 or int64 ADGI code values")
            batch, sequence = code_ids.shape
            if sequence > self.max_sequence_length:
                raise ValueError(
                    f"sequence length {sequence} exceeds max_sequence_length {self.max_sequence_length}"
                )
            inferred_valid = code_ids.ne(PAD_CODE)
            if valid_mask is None:
                valid = inferred_valid
            else:
                if not isinstance(valid_mask, torch.Tensor) or valid_mask.dtype != torch.bool:
                    raise TypeError("valid_mask must be a boolean tensor")
                if valid_mask.shape != code_ids.shape:
                    raise ValueError("valid_mask shape must match code_ids")
                if valid_mask.device != code_ids.device:
                    raise ValueError("valid_mask and code_ids must be on the same device")
                valid = valid_mask & inferred_valid
            if not bool(valid.any(dim=1).all().item()):
                raise ValueError("each batch row must contain at least one non-padding code")

            positions = torch.arange(sequence, device=code_ids.device).unsqueeze(0).expand(batch, -1)
            code_hidden = self.code_embedding(code_ids) + self.position_embedding(positions)
            memory_length = 0
            if memory_states is not None:
                if not self.causal:
                    raise ValueError("memory prefix states require causal=True")
                if not isinstance(memory_states, torch.Tensor) or memory_states.ndim != 3:
                    raise TypeError("memory_states must be a [batch, slots, d_model] tensor")
                if memory_states.shape[0] != batch or memory_states.shape[2] != self.d_model:
                    raise ValueError("memory_states batch and width must match code_ids and d_model")
                if memory_states.shape[1] == 0:
                    raise ValueError("memory_states must contain at least one slot")
                if memory_states.device != code_ids.device or memory_states.dtype != code_hidden.dtype:
                    raise ValueError("memory_states must share code embedding device and dtype")
                memory_length = memory_states.shape[1]
                hidden = torch.cat((memory_states, code_hidden), dim=1)
                total_length = memory_length + sequence
                # Memory queries are bidirectional within the already-compressed
                # past, but cannot inspect continuation tokens. Continuation
                # queries can read all memory slots and only causal code history.
                attention_mask = torch.zeros(
                    total_length, total_length, device=code_ids.device, dtype=torch.bool
                )
                attention_mask[:memory_length, memory_length:] = True
                attention_mask[memory_length:, memory_length:] = torch.triu(
                    torch.ones(sequence, sequence, device=code_ids.device, dtype=torch.bool),
                    diagonal=1,
                )
                key_padding_mask = torch.cat((
                    torch.zeros(batch, memory_length, device=code_ids.device, dtype=torch.bool),
                    ~valid,
                ), dim=1)
            else:
                hidden = code_hidden
                attention_mask = None
                if self.causal:
                    attention_mask = torch.triu(
                        torch.ones(sequence, sequence, device=code_ids.device, dtype=torch.bool),
                        diagonal=1,
                    )
                key_padding_mask = ~valid
            hidden = self.transformer(
                hidden,
                mask=attention_mask,
                src_key_padding_mask=key_padding_mask,
            )
            hidden = self.final_norm(hidden)
            if memory_length:
                hidden = hidden[:, memory_length:, :]
            return hidden * valid.unsqueeze(-1).to(hidden.dtype)

        @torch.no_grad()
        def encode_texts(self, codec: FixedWidthNaturalLanguageCodec, texts: Sequence[str], *, device=None):
            """Encode original strings, run this ADGI model, and retain source spans.

            Returns a dict containing code_ids, valid_mask, hidden_states and
            per-row (code, start_char, end_char) offset tuples. Padding has no
            offset. The codec's dictionary code identity must match the model.
            """
            if not isinstance(codec, FixedWidthNaturalLanguageCodec):
                raise TypeError("codec must be FixedWidthNaturalLanguageCodec")
            if tuple(sorted(entry.code for entry in codec.entries)) != self.dictionary_codes:
                raise ValueError("codec dictionary codes do not match model dictionary codes")
            values = list(texts)
            if not values or any(not isinstance(text, str) for text in values):
                raise ValueError("texts must be a non-empty sequence of strings")
            encoded = [
                codec.encode_with_offsets(text, add_bos=True, add_eos=True)
                for text in values
            ]
            max_length = max(len(row) for row in encoded)
            if max_length > self.max_sequence_length:
                raise ValueError(
                    f"encoded sequence length {max_length} exceeds max_sequence_length {self.max_sequence_length}"
                )
            if device is None:
                device = next(self.parameters()).device
            codes = torch.full((len(encoded), max_length), PAD_CODE, dtype=torch.long, device=device)
            valid = torch.zeros((len(encoded), max_length), dtype=torch.bool, device=device)
            offsets = []
            for row_index, row in enumerate(encoded):
                offsets.append(tuple(row))
                codes[row_index, :len(row)] = torch.tensor(
                    [item[0] for item in row], dtype=torch.long, device=device
                )
                valid[row_index, :len(row)] = True
            # This API is an inference/export path. Disable dropout even when
            # called while the surrounding model is in training mode, then
            # restore the caller's mode so export cannot silently alter training.
            was_training = self.training
            self.eval()
            try:
                hidden = self.forward(codes, valid_mask=valid)
            finally:
                self.train(was_training)
            return {
                "code_ids": codes,
                "valid_mask": valid,
                "hidden_states": hidden,
                "offsets": tuple(offsets),
            }

        @staticmethod
        def pool_character_span(hidden_states, offsets, batch_index: int, start_char: int, end_char: int):
            """Mean-pool ADGI positions whose source spans overlap [start_char,end_char)."""
            if start_char < 0 or end_char <= start_char:
                raise ValueError("character span must satisfy 0 <= start < end")
            if not 0 <= batch_index < hidden_states.shape[0]:
                raise IndexError("batch_index is outside hidden-state batch")
            positions = [
                index for index, (_, start, end) in enumerate(offsets[batch_index])
                if end > start_char and start < end_char
            ]
            if not positions:
                raise ValueError("character span does not overlap any ADGI code position")
            index = torch.tensor(positions, device=hidden_states.device, dtype=torch.long)
            return hidden_states[batch_index].index_select(0, index).mean(dim=0)


    class ADGINativeCodeLanguageModel(nn.Module):
        """Native ADGI code language model: encoder plus joint next-code objective.

        Inputs and targets are ADGI code IDs. For next-code training, callers
        provide equally shaped shifted tensors, e.g. input=x[:, :-1] and
        target=x[:, 1:]. The objective averages joint NLL over non-PAD targets.
        """

        def __init__(
            self,
            dictionary_codes: Sequence[int],
            d_model: int = 256,
            n_heads: int = 8,
            n_layers: int = 6,
            ff_dim: int | None = None,
            dropout: float = 0.1,
            max_sequence_length: int = 2048,
            causal: bool = True,
            conditional_unicode: bool = True,
            tie_embeddings: bool = False,
            share_unicode_context_embeddings: bool = False,
            unicode_interaction_mode: str = "additive",
            unicode_interaction_rank: int = 16,
        ):
            super().__init__()
            if not isinstance(tie_embeddings, bool):
                raise TypeError("tie_embeddings must be a bool")
            if not causal:
                raise ValueError("next-code language modeling requires causal=True")
            dictionary_codes = tuple(dictionary_codes)
            self.encoder = ADGINativeContextEncoder(
                dictionary_codes=dictionary_codes,
                d_model=d_model,
                n_heads=n_heads,
                n_layers=n_layers,
                ff_dim=ff_dim,
                dropout=dropout,
                max_sequence_length=max_sequence_length,
                causal=True,
                unicode_interaction_mode=unicode_interaction_mode,
                unicode_interaction_rank=unicode_interaction_rank,
            )
            self.objective = ADGIJointCodeObjective(
                dictionary_codes,
                d_model,
                conditional_unicode=conditional_unicode,
                input_embedding=(
                    self.encoder.code_embedding
                    if tie_embeddings or share_unicode_context_embeddings else None
                ),
                tie_embeddings=tie_embeddings,
                share_unicode_context_embeddings=share_unicode_context_embeddings,
            )
            self.tie_embeddings = tie_embeddings

        def forward(self, input_codes, target_codes=None, *, valid_mask=None, memory_states=None):
            hidden = self.encoder(input_codes, valid_mask=valid_mask, memory_states=memory_states)
            result = {"hidden_states": hidden}
            if target_codes is None:
                return result
            if target_codes.shape != input_codes.shape:
                raise ValueError("shifted target_codes must have the same shape as input_codes")
            if target_codes.device != input_codes.device:
                raise ValueError("input_codes and target_codes must be on the same device")
            target_active = target_codes.ne(PAD_CODE)
            input_valid = input_codes.ne(PAD_CODE) if valid_mask is None else (
                valid_mask & input_codes.ne(PAD_CODE)
            )
            if bool((target_active & ~input_valid).any().item()):
                raise ValueError("non-padding targets cannot align to masked input positions")
            objective = self.objective(hidden, target_codes)
            result.update(objective)
            return result

        @torch.no_grad()
        def predict_next_code(self, hidden_states):
            """Greedily decode one next ADGI code from each contextual state."""
            return self.objective.greedy_decode(hidden_states)

        @torch.no_grad()
        def encode_texts(self, codec: FixedWidthNaturalLanguageCodec, texts: Sequence[str], *, device=None):
            return self.encoder.encode_texts(codec, texts, device=device)


else:  # pragma: no cover
    class ADGINativeContextEncoder:  # type: ignore[no-redef]
        def __init__(self, *args, **kwargs):
            _require_torch()

    class ADGINativeCodeLanguageModel:  # type: ignore[no-redef]
        def __init__(self, *args, **kwargs):
            _require_torch()
