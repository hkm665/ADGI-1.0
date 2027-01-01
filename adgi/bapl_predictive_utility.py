"""Frozen-model predictive utility probes for open-growth phrase candidates."""
from __future__ import annotations

from collections import defaultdict
from math import sqrt
from typing import Iterable, Sequence

import torch
import torch.nn.functional as F


def token_byte_boundaries(tokenizer, text: str) -> tuple[list[int], dict[int, int]]:
    """Return token IDs and exact UTF-8 byte-offset -> token-boundary mapping.

    Special tokens are excluded. Every emitted token is decoded independently,
    then checked against the original byte stream to prevent offset drift.
    """
    if not isinstance(text, str):
        raise TypeError("text must be str")
    token_ids = tokenizer.encode(text, add_bos=False, add_eos=False)
    raw = text.encode("utf-8")
    boundaries = {0: 0}
    cursor = 0
    for token_index, token_id in enumerate(token_ids, start=1):
        piece = tokenizer.decode([token_id], errors="strict").encode("utf-8")
        if not piece or raw[cursor:cursor + len(piece)] != piece:
            raise ValueError("token decoding does not reproduce source bytes")
        cursor += len(piece)
        boundaries[cursor] = token_index
    if cursor != len(raw):
        raise ValueError("token stream does not cover the complete source byte stream")
    return token_ids, boundaries


def candidate_occurrence_spans(
    tokenizer, text: str, phrase: bytes
) -> tuple[list[tuple[int, int, int, int]], int]:
    """Return (byte_start, byte_end, token_start, token_end) exact occurrences.

    Occurrences whose byte boundaries split a tokenizer token are counted as
    skipped rather than approximated.
    """
    if not isinstance(phrase, bytes) or not phrase:
        raise ValueError("phrase must be non-empty bytes")
    phrase.decode("utf-8", errors="strict")
    token_ids, boundaries = token_byte_boundaries(tokenizer, text)
    raw = text.encode("utf-8")
    spans = []
    skipped = 0
    offset = 0
    while True:
        start = raw.find(phrase, offset)
        if start < 0:
            break
        end = start + len(phrase)
        if start in boundaries and end in boundaries:
            spans.append((start, end, boundaries[start], boundaries[end]))
        else:
            skipped += 1
        offset = start + 1
    return spans, skipped


def score_candidate_continuations(
    model,
    tokenizer,
    texts: Sequence[str],
    phrase: bytes,
    *,
    device: str | torch.device = "cpu",
) -> dict:
    """Score candidate continuation NLL under a frozen causal model.

    One forward pass is used per source document. The candidate's first token
    is predicted from the preceding context; subsequent tokens are predicted
    from the preceding context plus the candidate prefix.
    """
    if not texts:
        raise ValueError("texts must be non-empty")
    model_device = torch.device(device)
    was_training = model.training
    model.eval()
    nll_per_byte: list[float] = []
    scored_occurrences = 0
    skipped_occurrences = 0
    scored_documents = 0
    input_positions = 0
    try:
        with torch.no_grad():
            for text in texts:
                token_ids, _ = token_byte_boundaries(tokenizer, text)
                spans, skipped = candidate_occurrence_spans(tokenizer, text, phrase)
                skipped_occurrences += skipped
                if not spans:
                    continue
                ids = [tokenizer.BOS, *token_ids]
                input_tensor = torch.tensor([ids], dtype=torch.long, device=model_device)
                output = model(input_tensor, compute_logits=True)
                logits = output["logits"][0]
                log_probs = F.log_softmax(logits.float(), dim=-1)
                scored_documents += 1
                input_positions += len(ids)
                for _, _, token_start, token_end in spans:
                    targets = torch.tensor(
                        token_ids[token_start:token_end],
                        dtype=torch.long,
                        device=model_device,
                    )
                    # BOS shifts causal prediction positions by one: token i
                    # is predicted by logits position i in [BOS] + tokens.
                    positions = torch.arange(
                        token_start, token_end, dtype=torch.long, device=model_device
                    )
                    nll = -log_probs[positions, targets].sum().item()
                    nll_per_byte.append(nll / (token_end_byte_len := len(phrase)))
                    scored_occurrences += 1
    finally:
        model.train(was_training)

    if nll_per_byte:
        mean = sum(nll_per_byte) / len(nll_per_byte)
        variance = sum((value - mean) ** 2 for value in nll_per_byte) / len(nll_per_byte)
        std = sqrt(variance)
    else:
        mean = std = None
    return {
        "phrase_utf8_bytes": len(phrase),
        "scored_occurrences": scored_occurrences,
        "skipped_unaligned_occurrences": skipped_occurrences,
        "scored_documents": scored_documents,
        "model_input_positions": input_positions,
        "mean_nll_nats_per_byte": mean,
        "std_nll_nats_per_byte": std,
        "occurrence_nll_nats_per_byte": nll_per_byte,
    }
