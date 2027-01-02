"""Joint normalized next-code objective for ADGI fixed-width symbols.

Consumes native ADGI uint32 code values directly; no conventional tokenizer
IDs are accepted or converted.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from adgi.natural_language_codec import (
    BOS_CODE, DICTIONARY_CODE_BASE, EOS_CODE, PAD_CODE,
    RAW_UNICODE_BASE, RAW_UNICODE_LIMIT,
)


class ADGIJointCodeObjective(nn.Module):
    """Exact hierarchical probability and per-active-code negative log-likelihood.

    P(code|h) = P(kind|h) * P(conditional code|kind,h).
    Unicode fallback uses an autoregressive byte factorization:
    P(high|h) * P(middle|high,h) * P(low|high,middle,h).
    Only UTF-16 surrogate blocks are masked. The 17-way high field selects
    planes 0..16; all 256 middle-byte values remain valid on plane 16 because
    U+10FFFF is encoded as high=0x10, middle=0xFF, low=0xFF.
    """
    SPECIAL, DICTIONARY, UNICODE = 0, 1, 2

    def __init__(self, dictionary_codes, d_model, *, conditional_unicode=True, input_embedding=None, tie_embeddings=False, share_unicode_context_embeddings=False):
        super().__init__()
        if not isinstance(conditional_unicode, bool):
            raise TypeError("conditional_unicode must be a bool")
        if not isinstance(tie_embeddings, bool):
            raise TypeError("tie_embeddings must be a bool")
        if tie_embeddings and input_embedding is None:
            raise ValueError("input_embedding is required when tie_embeddings=True")
        if not isinstance(share_unicode_context_embeddings, bool):
            raise TypeError("share_unicode_context_embeddings must be a bool")
        if share_unicode_context_embeddings and input_embedding is None:
            raise ValueError("input_embedding is required when sharing Unicode context embeddings")
        raw_codes = list(dictionary_codes)
        if any(isinstance(x, bool) or not isinstance(x, int) for x in raw_codes):
            raise TypeError("dictionary codes must be integers")
        codes = sorted(raw_codes)
        if any(x < DICTIONARY_CODE_BASE or x > 0xFFFFFFFF for x in codes):
            raise ValueError("dictionary code outside ADGI dictionary range")
        if len(codes) != len(set(codes)):
            raise ValueError("dictionary codes must be unique")
        self.register_buffer("dictionary_codes", torch.tensor(codes, dtype=torch.long))
        self.kind = nn.Linear(d_model, 3)
        self.special = nn.Linear(d_model, 3)  # PAD masked; BOS and EOS remain.
        self.dictionary = nn.Linear(d_model, max(1, len(codes)))
        self.high = nn.Linear(d_model, 17)
        # Unicode is modeled autoregressively within each fallback code:
        # P(high|h) P(middle|high,h) P(low|high,middle,h).
        self.high_context = (
            input_embedding.unicode_high_embedding
            if share_unicode_context_embeddings else nn.Embedding(17, d_model)
        )
        self.middle = nn.Linear(d_model, 256)
        self.middle_context = (
            input_embedding.unicode_mid_embedding
            if share_unicode_context_embeddings else nn.Embedding(256, d_model)
        )
        self.share_unicode_context_embeddings = share_unicode_context_embeddings
        self.low = nn.Linear(d_model, 256)
        self.tie_embeddings = tie_embeddings
        if tie_embeddings:
            expected = {
                "special_embedding": (input_embedding.special_embedding.weight, self.special.weight),
                "dictionary_embedding": (input_embedding.dictionary_embedding.weight, self.dictionary.weight),
                "unicode_high_embedding": (input_embedding.unicode_high_embedding.weight, self.high.weight),
                "unicode_mid_embedding": (input_embedding.unicode_mid_embedding.weight, self.middle.weight),
                "unicode_low_embedding": (input_embedding.unicode_low_embedding.weight, self.low.weight),
            }
            for name, (source, target) in expected.items():
                if source.shape != target.shape:
                    raise ValueError(f"cannot tie {name}: input/output parameter shapes differ")
            # One parameter per information-unit component serves both lookup
            # and classification. Output biases remain independent.
            self.special.weight = input_embedding.special_embedding.weight
            self.dictionary.weight = input_embedding.dictionary_embedding.weight
            self.high.weight = input_embedding.unicode_high_embedding.weight
            self.middle.weight = input_embedding.unicode_mid_embedding.weight
            self.low.weight = input_embedding.unicode_low_embedding.weight
        self.dictionary_size = len(codes)
        self.conditional_unicode = bool(conditional_unicode)
        if not self.conditional_unicode and not self.share_unicode_context_embeddings:
            self.high_context.weight.requires_grad_(False)
            self.middle_context.weight.requires_grad_(False)
        self.register_buffer("active_dictionary_mask", torch.ones(len(codes), dtype=torch.bool))

    def set_active_dictionary_codes(self, active_codes):
        """Explicitly activate a subset of registered dictionary codes."""
        values = list(active_codes)
        if any(isinstance(code, bool) or not isinstance(code, int) for code in values):
            raise TypeError("active dictionary codes must be integers")
        if len(values) != len(set(values)):
            raise ValueError("active dictionary codes must be unique")
        positions = {code: index for index, code in enumerate(self.dictionary_codes.tolist())}
        unknown = [code for code in values if code not in positions]
        if unknown:
            raise ValueError(f"cannot activate unknown dictionary code: {unknown[0]}")
        with torch.no_grad():
            self.active_dictionary_mask.zero_()
            if values:
                indices = torch.tensor([positions[code] for code in values], device=self.active_dictionary_mask.device)
                self.active_dictionary_mask[indices] = True

    def _load_from_state_dict(
        self, state_dict, prefix, local_metadata, strict,
        missing_keys, unexpected_keys, error_msgs,
    ):
        # Checkpoints predating explicit activation treated every registered
        # dictionary row as active. Preserve that behavior when loading them.
        key = prefix + "active_dictionary_mask"
        if key not in state_dict:
            state_dict[key] = torch.ones_like(self.active_dictionary_mask)
        # Older checkpoints used independent Unicode byte heads. Zero
        # conditioning embeddings preserve that exact distribution on load,
        # while newly initialized models learn conditional byte dependencies.
        for name, parameter in (
            ("high_context.weight", self.high_context.weight),
            ("middle_context.weight", self.middle_context.weight),
        ):
            context_key = prefix + name
            if context_key not in state_dict:
                state_dict[context_key] = torch.zeros_like(parameter)
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict,
            missing_keys, unexpected_keys, error_msgs,
        )

    def _targets(self, target_codes, ignore_pad):
        if target_codes.dtype not in (torch.int32, torch.int64):
            raise TypeError("target codes must be int32 or int64")
        flat = target_codes.long().reshape(-1)
        pad = flat.eq(PAD_CODE)
        if not ignore_pad and bool(pad.any()):
            raise ValueError("PAD is not a generatable target code")
        active = ~pad
        special = active & ((flat == BOS_CODE) | (flat == EOS_CODE))
        raw_range = (flat >= RAW_UNICODE_BASE) & (flat < RAW_UNICODE_LIMIT)
        scalar = flat - RAW_UNICODE_BASE
        unicode = active & raw_range & ~((scalar >= 0xD800) & (scalar <= 0xDFFF))
        dictionary = torch.zeros_like(active)
        dict_index = torch.zeros_like(flat)
        if self.dictionary_size:
            pos = torch.searchsorted(self.dictionary_codes, flat.clamp_min(DICTIONARY_CODE_BASE))
            safe = pos.clamp_max(self.dictionary_size - 1)
            dictionary = active & (pos < self.dictionary_size) & self.dictionary_codes[safe].eq(flat)
            dict_index = safe
        if dictionary.any() and bool((~self.active_dictionary_mask[dict_index[dictionary]]).any().item()):
            raise ValueError("dictionary target code is not yet active")
        recognized = pad | special | unicode | dictionary
        if not bool(recognized.all()):
            bad = int(flat[~recognized][0])
            raise ValueError(f"unknown or invalid ADGI target code: {bad}")
        return flat, active, special, dictionary, unicode, dict_index

    @torch.no_grad()
    def greedy_decode(self, hidden_states):
        """Decode one next ADGI code per hidden state using the exact joint factorization.

        Unicode fallback is decoded autoregressively: choose high byte first,
        then condition middle and low byte predictions on sampled predecessors.
        """
        if hidden_states.shape[-1] != self.kind.in_features:
            raise ValueError("hidden-state width does not match objective")
        shape = hidden_states.shape[:-1]
        h = hidden_states.reshape(-1, hidden_states.shape[-1])
        if h.shape[0] == 0:
            raise ValueError("at least one hidden state is required")
        kind_logits = self.kind(h)
        if not bool(self.active_dictionary_mask.any().item()):
            kind_logits = kind_logits.clone()
            kind_logits[:, self.DICTIONARY] = float("-inf")
        kinds = kind_logits.argmax(dim=-1)
        output = torch.empty((h.shape[0],), dtype=torch.long, device=h.device)

        special_rows = kinds.eq(self.SPECIAL)
        if special_rows.any():
            logits = self.special(h[special_rows]).clone()
            logits[:, PAD_CODE] = float("-inf")
            output[special_rows] = logits.argmax(dim=-1)

        dictionary_rows = kinds.eq(self.DICTIONARY)
        if dictionary_rows.any():
            logits = self.dictionary(h[dictionary_rows])[:, :self.dictionary_size]
            logits = logits.masked_fill(~self.active_dictionary_mask.unsqueeze(0), float("-inf"))
            indices = logits.argmax(dim=-1)
            codes = self.dictionary_codes.to(device=h.device)
            output[dictionary_rows] = codes[indices]

        unicode_rows = kinds.eq(self.UNICODE)
        if unicode_rows.any():
            hu = h[unicode_rows]
            high = self.high(hu).argmax(dim=-1)
            high_context = self.high_context(high) if self.conditional_unicode else 0.0
            mid_logits = self.middle(hu + high_context).clone()
            invalid_mid = torch.zeros_like(mid_logits, dtype=torch.bool)
            invalid_mid[:, 0xD8:0xE0] = True
            invalid_mid &= high.eq(0).unsqueeze(-1)
            mid = mid_logits.masked_fill(invalid_mid, float("-inf")).argmax(dim=-1)
            low_context = self.middle_context(mid) if self.conditional_unicode else 0.0
            low = self.low(hu + high_context + low_context).argmax(dim=-1)
            scalar = (high << 16) | (mid << 8) | low
            output[unicode_rows] = RAW_UNICODE_BASE + scalar

        return output.reshape(shape)

    @torch.no_grad()
    def unicode_evaluation(self, hidden_states, target_codes):
        """Return teacher-forced byte metrics and autoregressive codepoint validity.

        Byte NLL/accuracy condition each byte on the *gold* preceding bytes.
        Codepoint accuracy instead follows the actual greedy generation path,
        conditioning middle and low predictions on their predicted prefixes.
        """
        if hidden_states.shape[:-1] != target_codes.shape:
            raise ValueError("target shape must match hidden-state leading dimensions")
        h = hidden_states.reshape(-1, hidden_states.shape[-1])
        flat, active, special, dictionary, unicode, _ = self._targets(target_codes, True)
        if not bool(unicode.any()):
            return {
                "unicode_codepoints": 0,
                "unicode_nll_sum": 0.0,
                "unicode_byte_correct": 0,
                "unicode_codepoint_correct": 0,
                "unicode_valid_codepoints": 0,
            }

        scalar = flat[unicode] - RAW_UNICODE_BASE
        high, mid, low = scalar >> 16, (scalar >> 8) & 255, scalar & 255
        hu = h[unicode]
        high_logits = self.high(hu)
        high_lp = F.log_softmax(high_logits, -1)
        high_context = self.high_context(high) if self.conditional_unicode else 0.0
        mid_logits = self.middle(hu + high_context).clone()
        invalid_mid = torch.zeros_like(mid_logits, dtype=torch.bool)
        invalid_mid[:, 0xD8:0xE0] = True
        invalid_mid &= high.eq(0).unsqueeze(-1)
        mid_lp = F.log_softmax(mid_logits.masked_fill(invalid_mid, float("-inf")), -1)
        low_context = self.middle_context(mid) if self.conditional_unicode else 0.0
        low_lp = F.log_softmax(self.low(hu + high_context + low_context), -1)

        nll_sum = -(
            high_lp.gather(1, high[:, None]).sum()
            + mid_lp.gather(1, mid[:, None]).sum()
            + low_lp.gather(1, low[:, None]).sum()
        )
        teacher_forced_byte_correct = (
            high_logits.argmax(-1).eq(high).sum()
            + mid_logits.masked_fill(invalid_mid, float("-inf")).argmax(-1).eq(mid).sum()
            + self.low(hu + high_context + low_context).argmax(-1).eq(low).sum()
        )

        # Actual greedy path: each subsequent head consumes predicted prefixes.
        predicted_high = high_logits.argmax(-1)
        predicted_high_context = (
            self.high_context(predicted_high) if self.conditional_unicode else 0.0
        )
        predicted_mid_logits = self.middle(hu + predicted_high_context).clone()
        predicted_invalid_mid = torch.zeros_like(predicted_mid_logits, dtype=torch.bool)
        predicted_invalid_mid[:, 0xD8:0xE0] = True
        predicted_invalid_mid &= predicted_high.eq(0).unsqueeze(-1)
        predicted_mid = predicted_mid_logits.masked_fill(
            predicted_invalid_mid, float("-inf")
        ).argmax(-1)
        predicted_low_context = (
            self.middle_context(predicted_mid) if self.conditional_unicode else 0.0
        )
        predicted_low = self.low(
            hu + predicted_high_context + predicted_low_context
        ).argmax(-1)
        codepoint_correct = (
            predicted_high.eq(high) & predicted_mid.eq(mid) & predicted_low.eq(low)
        ).sum()
        predicted_scalar = (predicted_high << 16) | (predicted_mid << 8) | predicted_low
        valid = (
            predicted_scalar.le(0x10FFFF)
            & ~((predicted_scalar >= 0xD800) & (predicted_scalar <= 0xDFFF))
        ).sum()
        return {
            "unicode_codepoints": int(unicode.sum().item()),
            "unicode_nll_sum": float(nll_sum.item()),
            "unicode_byte_correct": int(teacher_forced_byte_correct.item()),
            "unicode_codepoint_correct": int(codepoint_correct.item()),
            "unicode_valid_codepoints": int(valid.item()),
        }

    def forward(self, hidden_states, target_codes, *, ignore_pad=True):
        if hidden_states.shape[:-1] != target_codes.shape:
            raise ValueError("target shape must match hidden-state leading dimensions")
        h = hidden_states.reshape(-1, hidden_states.shape[-1])
        flat, active, special, dictionary, unicode, dict_index = self._targets(target_codes, ignore_pad)
        if not bool(active.any()):
            raise ValueError("at least one non-padding target is required")
        kind_logits = self.kind(h)
        if not bool(self.active_dictionary_mask.any().item()):
            kind_logits = kind_logits.clone()
            kind_logits[:, self.DICTIONARY] = float("-inf")
        log_kind = F.log_softmax(kind_logits, -1)
        kind_target = torch.full_like(flat, self.SPECIAL)
        kind_target[dictionary] = self.DICTIONARY
        kind_target[unicode] = self.UNICODE
        rows = torch.arange(flat.numel(), device=flat.device)
        joint = h.new_zeros(flat.shape)
        joint[active] = log_kind[rows[active], kind_target[active]]

        if special.any():
            logits = self.special(h[special]).clone()
            logits[:, PAD_CODE] = float("-inf")
            lp = F.log_softmax(logits, -1)
            joint[special] += lp.gather(1, flat[special, None]).squeeze(1)
        if dictionary.any():
            logits = self.dictionary(h[dictionary])[:, :self.dictionary_size]
            logits = logits.masked_fill(~self.active_dictionary_mask.unsqueeze(0), float("-inf"))
            lp = F.log_softmax(logits, -1)
            joint[dictionary] += lp.gather(1, dict_index[dictionary, None]).squeeze(1)
        if unicode.any():
            scalar = flat[unicode] - RAW_UNICODE_BASE
            high, mid, low = scalar >> 16, (scalar >> 8) & 255, scalar & 255
            hu = h[unicode]
            high_lp = F.log_softmax(self.high(hu), -1)
            high_context = self.high_context(high) if self.conditional_unicode else 0.0
            mid_logits = self.middle(hu + high_context).clone()
            invalid_mid = torch.zeros_like(mid_logits, dtype=torch.bool)
            invalid_mid[:, 0xD8:0xE0] = True
            invalid_mid &= high.eq(0).unsqueeze(-1)
            mid_lp = F.log_softmax(mid_logits.masked_fill(invalid_mid, float("-inf")), -1)
            low_context = self.middle_context(mid) if self.conditional_unicode else 0.0
            low_lp = F.log_softmax(self.low(hu + high_context + low_context), -1)
            joint[unicode] += high_lp.gather(1, high[:, None]).squeeze(1)
            joint[unicode] += mid_lp.gather(1, mid[:, None]).squeeze(1)
            joint[unicode] += low_lp.gather(1, low[:, None]).squeeze(1)

        token_log_prob = joint.reshape(target_codes.shape)
        token_nll = -joint[active]
        return {
            "loss": token_nll.mean(),
            "token_log_prob": token_log_prob,
            "active_count": active.sum(),
            "kind_nll": -log_kind[rows[active], kind_target[active]].mean(),
        }
