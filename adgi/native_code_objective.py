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
    Unicode fallback further factors into high, conditional middle, and low
    bytes. UTF-16 surrogate blocks and values above U+10FFFF are masked from the conditional middle-byte support.
    """
    SPECIAL, DICTIONARY, UNICODE = 0, 1, 2

    def __init__(self, dictionary_codes, d_model):
        super().__init__()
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
        self.middle = nn.Linear(d_model, 256)
        self.low = nn.Linear(d_model, 256)
        self.dictionary_size = len(codes)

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
        recognized = pad | special | unicode | dictionary
        if not bool(recognized.all()):
            bad = int(flat[~recognized][0])
            raise ValueError(f"unknown or invalid ADGI target code: {bad}")
        return flat, active, special, dictionary, unicode, dict_index

    def forward(self, hidden_states, target_codes, *, ignore_pad=True):
        if hidden_states.shape[:-1] != target_codes.shape:
            raise ValueError("target shape must match hidden-state leading dimensions")
        h = hidden_states.reshape(-1, hidden_states.shape[-1])
        flat, active, special, dictionary, unicode, dict_index = self._targets(target_codes, ignore_pad)
        if not bool(active.any()):
            raise ValueError("at least one non-padding target is required")
        kind_logits = self.kind(h)
        if self.dictionary_size == 0:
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
            lp = F.log_softmax(logits, -1)
            joint[dictionary] += lp.gather(1, dict_index[dictionary, None]).squeeze(1)
        if unicode.any():
            scalar = flat[unicode] - RAW_UNICODE_BASE
            high, mid, low = scalar >> 16, (scalar >> 8) & 255, scalar & 255
            hu = h[unicode]
            high_lp = F.log_softmax(self.high(hu), -1)
            mid_logits = self.middle(hu).clone()
            invalid_mid = torch.zeros_like(mid_logits, dtype=torch.bool)
            invalid_mid[:, 0xD8:0xE0] = True
            invalid_mid &= high.eq(0).unsqueeze(-1)
            invalid_mid |= (
                high.eq(0x10).unsqueeze(-1)
                & (torch.arange(256, device=high.device).unsqueeze(0) >= 0x10)
            )
            mid_lp = F.log_softmax(mid_logits.masked_fill(invalid_mid, float("-inf")), -1)
            low_lp = F.log_softmax(self.low(hu), -1)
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
