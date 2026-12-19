"""Deterministic byte-level BPE tokenizer for ADGI native language models."""
from __future__ import annotations

from collections import Counter
import heapq
from typing import Iterable, Mapping, Sequence


class ByteBPETokenizer:
    PAD, BOS, EOS, UNK = 0, 1, 2, 3
    BASE_VOCAB_SIZE = 260
    tokenizer_id = "utf8-byte-bpe-v1"

    def __init__(self, merges: Sequence[Sequence[int]] = ()):
        self.merges: list[tuple[int, int]] = []
        self._pieces: list[bytes] = [b"", b"", b"", b""]
        self._pieces.extend(bytes([value]) for value in range(256))
        for index, pair in enumerate(merges):
            if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                raise ValueError("each BPE merge must contain exactly two token IDs")
            left, right = pair
            new_id = self.BASE_VOCAB_SIZE + index
            if (isinstance(left, bool) or isinstance(right, bool)
                    or not isinstance(left, int) or not isinstance(right, int)
                    or left < 4 or right < 4 or left >= new_id or right >= new_id):
                raise ValueError("BPE merge references an unavailable token")
            self.merges.append((left, right))
            self._pieces.append(self._pieces[left] + self._pieces[right])
        self.vocab_size = self.BASE_VOCAB_SIZE + len(self.merges)
        self._merge_rank = {}
        for rank, pair in enumerate(self.merges):
            self._merge_rank.setdefault(pair, rank)

    @classmethod
    def train(
        cls,
        texts: Iterable[str],
        *,
        vocab_size: int = 2048,
        min_frequency: int = 2,
    ) -> "ByteBPETokenizer":
        """Train and return a new tokenizer; this classmethod never mutates an instance.

        Call as ``ByteBPETokenizer.train(texts)`` (or ``type(tok).train(texts)``),
        then use the returned tokenizer. Calling ``tok.train(...)`` also returns a
        new object and leaves ``tok`` unchanged.
        """
        if vocab_size < cls.BASE_VOCAB_SIZE:
            raise ValueError("vocab_size cannot be smaller than the byte vocabulary")
        if min_frequency < 2:
            raise ValueError("min_frequency must be at least two")
        sequences = []
        for text in texts:
            if not isinstance(text, str):
                raise TypeError("BPE training corpus must contain strings")
            if text:
                sequences.append([byte + 4 for byte in text.encode("utf-8")])
        if not sequences:
            raise ValueError("BPE training corpus must contain non-empty text")
        merges: list[tuple[int, int]] = []
        while cls.BASE_VOCAB_SIZE + len(merges) < vocab_size:
            counts: Counter[tuple[int, int]] = Counter()
            for sequence in sequences:
                counts.update(zip(sequence, sequence[1:]))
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
            for sequence in sequences:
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
                updated.append(merged)
            sequences = updated
        return cls(merges)

    def encode(self, text: str, *, add_bos: bool = True, add_eos: bool = False) -> list[int]:
        if not isinstance(text, str):
            raise TypeError("text must be str")
        tokens = [byte + 4 for byte in text.encode("utf-8")]
        if self.merges and len(tokens) > 1:
            # Apply the same lowest-rank, left-to-right BPE merge order without
            # rescanning the entire sequence once per merge. Heap entries are
            # lazily invalidated after neighboring nodes are changed.
            size = len(tokens)
            previous = [index - 1 for index in range(size)]
            following = [index + 1 for index in range(size)]
            following[-1] = -1
            alive = [True] * size
            heap = []

            def offer(left_index: int) -> None:
                if left_index < 0 or not alive[left_index]:
                    return
                right_index = following[left_index]
                if right_index < 0 or not alive[right_index]:
                    return
                pair = (tokens[left_index], tokens[right_index])
                rank = self._merge_rank.get(pair)
                if rank is not None:
                    heapq.heappush(heap, (rank, left_index, pair[0], pair[1]))

            for index in range(size - 1):
                offer(index)

            while heap:
                rank, left_index, expected_left, expected_right = heapq.heappop(heap)
                if not alive[left_index]:
                    continue
                right_index = following[left_index]
                if right_index < 0 or not alive[right_index]:
                    continue
                if tokens[left_index] != expected_left or tokens[right_index] != expected_right:
                    continue
                if self._merge_rank.get((expected_left, expected_right)) != rank:
                    continue

                tokens[left_index] = self.BASE_VOCAB_SIZE + rank
                alive[right_index] = False
                next_index = following[right_index]
                following[left_index] = next_index
                if next_index >= 0:
                    previous[next_index] = left_index
                offer(previous[left_index])
                offer(left_index)

            tokens = [tokens[index] for index in range(size) if alive[index]]
        if add_bos:
            tokens.insert(0, self.BOS)
        if add_eos:
            tokens.append(self.EOS)
        return tokens

    def decode(self, ids: Iterable[int]) -> str:
        data = bytearray()
        for token in ids:
            value = int(token)
            if value < 0 or value >= self.vocab_size:
                raise ValueError("token ID is outside this tokenizer vocabulary")
            if value >= 4:
                data.extend(self._pieces[value])
        return data.decode("utf-8", errors="replace")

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
        if metadata.get("vocab_size") != tokenizer.vocab_size:
            raise ValueError("BPE metadata vocabulary size does not match merge table")
        return tokenizer
