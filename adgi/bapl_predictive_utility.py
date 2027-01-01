"""Frozen-model predictive utility probes for open-growth phrase candidates."""
from __future__ import annotations

from math import sqrt
from typing import Sequence

import torch
import torch.nn.functional as F


def token_byte_boundaries(tokenizer, text: str) -> tuple[list[int], dict[int, int]]:
    """Return exact UTF-8 byte offsets at greedy-token boundaries.

    Byte-fallback IDs are accumulated as raw bytes; decoding each fallback
    token independently is invalid for multibyte UTF-8 characters.
    """
    if not isinstance(text, str):
        raise TypeError("text must be str")
    token_ids = tokenizer.encode(text, add_bos=False, add_eos=False)
    raw = text.encode("utf-8")
    boundaries = {0: 0}
    cursor = 0
    base_vocab = tokenizer.BASE_VOCAB_SIZE
    for token_index, token_id in enumerate(token_ids, start=1):
        if 4 <= token_id < base_vocab:
            piece = bytes((token_id - 4,))
        elif token_id >= base_vocab:
            piece = tokenizer.phrases[token_id - base_vocab]
        else:
            raise ValueError("unexpected special token in content-only token stream")
        if not piece or raw[cursor:cursor + len(piece)] != piece:
            raise ValueError("token stream does not reproduce source bytes")
        cursor += len(piece)
        boundaries[cursor] = token_index
    if cursor != len(raw):
        raise ValueError("token stream does not cover the complete source byte stream")
    return token_ids, boundaries


def candidate_occurrence_spans(
    tokenizer, text: str, phrase: bytes
) -> tuple[list[tuple[int, int, int, int]], int]:
    """Return exact (byte_start, byte_end, token_start, token_end) occurrences."""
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
    """Score candidate continuation NLL with one frozen-model pass per document."""
    if not texts:
        raise ValueError("texts must be non-empty")
    model_device = torch.device(device)
    was_training = model.training
    model.eval()
    nll_per_byte: list[float] = []
    scored_occurrences = skipped_occurrences = scored_documents = input_positions = 0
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
                log_probs = F.log_softmax(output["logits"][0].float(), dim=-1)
                scored_documents += 1
                input_positions += len(ids)
                for _, _, token_start, token_end in spans:
                    targets = torch.tensor(
                        token_ids[token_start:token_end], dtype=torch.long, device=model_device
                    )
                    # BOS shifts the prediction position of token i to logits[i].
                    positions = torch.arange(
                        token_start, token_end, dtype=torch.long, device=model_device
                    )
                    nll = -log_probs[positions, targets].sum().item()
                    nll_per_byte.append(nll / len(phrase))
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
