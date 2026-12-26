"""Deterministic byte-level BPE tokenizer for ADGI native language models."""
from __future__ import annotations

from collections import Counter
import operator
from typing import Iterable, Mapping, Sequence


def _require_integer(value, field: str) -> int:
    if isinstance(value, bool):
        raise TypeError(f"{field} must be an integer, not bool")
    try:
        return operator.index(value)
    except TypeError as exc:
        raise TypeError(f"{field} must be an integer") from exc


class ByteBPETokenizer:
    PAD, BOS, EOS, UNK = 0, 1, 2, 3
    BASE_VOCAB_SIZE = 260
    tokenizer_id = "utf8-byte-bpe-v1"

    def __init__(self, merges: Sequence[Sequence[int]] = ()):
        self.merges: list[tuple[int, int]] = []
        seen_pairs = set()
        self._pieces: list[bytes] = [b"", b"", b"", b""]
        self._pieces.extend(bytes([value]) for value in range(256))
        for index, pair in enumerate(merges):
            if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                raise ValueError("each BPE merge must contain exactly two token IDs")
            left = _require_integer(pair[0], "left merge token ID")
            right = _require_integer(pair[1], "right merge token ID")
            new_id = self.BASE_VOCAB_SIZE + index
            if (left < 4 or right < 4 or left >= new_id or right >= new_id):
                raise ValueError("BPE merge references an unavailable token")
            if (left, right) in seen_pairs:
                raise ValueError("BPE merge table contains a duplicate pair")
            seen_pairs.add((left, right))
            self.merges.append((left, right))
            self._pieces.append(self._pieces[left] + self._pieces[right])
        self.vocab_size = self.BASE_VOCAB_SIZE + len(self.merges)
        self._merge_rank = {pair: rank for rank, pair in enumerate(self.merges)}

    @classmethod
    def train(
        cls,
        texts: Iterable[str],
        *,
        vocab_size: int = 2048,
        min_frequency: int = 2,
    ) -> "ByteBPETokenizer":
        vocab_size = _require_integer(vocab_size, "vocab_size")
        min_frequency = _require_integer(min_frequency, "min_frequency")
        if isinstance(texts, (str, bytes, bytearray)):
            raise TypeError("BPE training corpus must be an iterable of text documents, not one string")
        if vocab_size < cls.BASE_VOCAB_SIZE:
            raise ValueError("vocab_size cannot be smaller than the byte vocabulary")
        if min_frequency < 2:
            raise ValueError("min_frequency must be at least two")
        # Aggregate identical documents before BPE training. Real corpora often
        # contain repeated boilerplate and duplicated records; keeping one
        # sequence plus an exact integer weight preserves pair frequencies and
        # merge decisions while avoiding repeated scans and rewrites.
        sequence_weights: Counter[tuple[int, ...]] = Counter()
        for text in texts:
            if not isinstance(text, str):
                raise TypeError("BPE training corpus must contain strings")
            if text:
                sequence_weights[tuple(byte + 4 for byte in text.encode("utf-8"))] += 1
        if not sequence_weights:
            raise ValueError("BPE training corpus must contain non-empty text")
        sequences = [
            (list(sequence), weight)
            for sequence, weight in sorted(sequence_weights.items())
        ]
        merges: list[tuple[int, int]] = []
        while cls.BASE_VOCAB_SIZE + len(merges) < vocab_size:
            counts: Counter[tuple[int, int]] = Counter()
            for sequence, weight in sequences:
                counts.update({
                    pair: frequency * weight
                    for pair, frequency in Counter(zip(sequence, sequence[1:])).items()
                })
            if not counts:
                break
            pair, frequency = min(
                counts.items(),
                key=lambda item: (-item[1], item[0][0], item[0][1]),
            )
            if frequency < min_frequency:
                break
            merges.append(pair)
            new_id = cls.BASE_VOCAB_SIZE + len(merges) - 1
            updated = []
            for sequence, weight in sequences:
                merged = []
                index = 0
                while index < len(sequence):
                    if (index + 1 < len(sequence)
                            and sequence[index] == pair[0]
                            and sequence[index + 1] == pair[1]):
                        merged.append(new_id)
                        index += 2
                    else:
                        merged.append(sequence[index])
                        index += 1
                updated.append((merged, weight))
            sequences = updated
        return cls(merges)

    def encode(self, text: str, *, add_bos: bool = True, add_eos: bool = False) -> list[int]:
        if not isinstance(text, str):
            raise TypeError("text must be str")
        if not isinstance(add_bos, bool) or not isinstance(add_eos, bool):
            raise TypeError("add_bos and add_eos must be bool")
        tokens = [byte + 4 for byte in text.encode("utf-8")]
        for rank, (left, right) in enumerate(self.merges):
            new_id = self.BASE_VOCAB_SIZE + rank
            merged = []
            index = 0
            while index < len(tokens):
                if (index + 1 < len(tokens)
                        and tokens[index] == left
                        and tokens[index + 1] == right):
                    merged.append(new_id)
                    index += 2
                else:
                    merged.append(tokens[index])
                    index += 1
            tokens = merged
        if add_bos:
            tokens.insert(0, self.BOS)
        if add_eos:
            tokens.append(self.EOS)
        return tokens

    def decode(self, ids: Iterable[int], *, errors: str = "replace") -> str:
        data = bytearray()
        for token in ids:
            value = _require_integer(token, "token ID")
            if value < 0 or value >= self.vocab_size:
                raise ValueError("token ID is outside this tokenizer vocabulary")
            if value >= 4:
                data.extend(self._pieces[value])
        if errors not in ("strict", "replace", "ignore"):
            raise ValueError("errors must be 'strict', 'replace', or 'ignore'")
        return data.decode("utf-8", errors=errors)

    def to_metadata(self) -> dict:
        return {
            "tokenizer": self.tokenizer_id,
            "vocab_size": self.vocab_size,
            "merges": [list(pair) for pair in self.merges],
        }

    @classmethod
    def from_metadata(cls, metadata: Mapping) -> "ByteBPETokenizer":
        if not isinstance(metadata, Mapping) or metadata.get("tokenizer") != cls.tokenizer_id:
            raise ValueError("unsupported BPE tokenizer metadata")
        merges = metadata.get("merges")
        if not isinstance(merges, list):
            raise ValueError("BPE metadata merges must be a list")
        tokenizer = cls(merges)
        metadata_vocab_size = _require_integer(metadata.get("vocab_size"), "metadata vocab_size")
        if metadata_vocab_size != tokenizer.vocab_size:
            raise ValueError("BPE metadata vocabulary size does not match merge table")
        return tokenizer
