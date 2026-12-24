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
        """Train deterministic BPE with incrementally maintained pair occurrences.

        The previous implementation rescanned every token sequence once per merge.
        This implementation indexes pair positions once and updates only the
        neighborhoods changed by each merge. Ties remain lexicographic, matching
        the original trainer exactly.
        """
        if vocab_size < cls.BASE_VOCAB_SIZE:
            raise ValueError("vocab_size cannot be smaller than the byte vocabulary")
        if min_frequency < 2:
            raise ValueError("min_frequency must be at least two")

        sequences: list[dict[str, list[int] | list[bool]]] = []
        pair_positions: dict[tuple[int, int], set[tuple[int, int]]] = {}
        pair_versions: dict[tuple[int, int], int] = {}
        heap: list[tuple[int, int, int, int]] = []

        def push_pair(pair: tuple[int, int]) -> None:
            version = pair_versions.get(pair, 0) + 1
            pair_versions[pair] = version
            positions = pair_positions.get(pair)
            count = len(positions) if positions else 0
            if count >= min_frequency:
                heapq.heappush(heap, (-count, pair[0], pair[1], version))

        def add_pair(pair: tuple[int, int], occurrence: tuple[int, int]) -> None:
            positions = pair_positions.setdefault(pair, set())
            before = len(positions)
            positions.add(occurrence)
            if len(positions) != before:
                push_pair(pair)

        def remove_pair(pair: tuple[int, int], occurrence: tuple[int, int]) -> None:
            positions = pair_positions.get(pair)
            if positions is None or occurrence not in positions:
                raise RuntimeError("BPE pair occurrence index is inconsistent")
            positions.remove(occurrence)
            if not positions:
                del pair_positions[pair]
            push_pair(pair)

        for sequence_index, text in enumerate(texts):
            if not isinstance(text, str):
                raise TypeError("BPE training corpus must contain strings")
            if not text:
                continue
            tokens = [byte + 4 for byte in text.encode("utf-8")]
            size = len(tokens)
            sequence = {
                "tokens": tokens,
                "previous": [index - 1 for index in range(size)],
                "following": [index + 1 if index + 1 < size else -1 for index in range(size)],
                "alive": [True] * size,
            }
            sequences.append(sequence)
            stored_index = len(sequences) - 1
            for position in range(size - 1):
                pair_positions.setdefault(
                    (tokens[position], tokens[position + 1]), set()
                ).add((stored_index, position))

        if not sequences:
            raise ValueError("BPE training corpus must contain non-empty text")
        # Seed one heap entry per distinct pair, not one per occurrence.
        for pair in pair_positions:
            push_pair(pair)

        merges: list[tuple[int, int]] = []
        while cls.BASE_VOCAB_SIZE + len(merges) < vocab_size:
            selected = None
            while heap:
                negative_count, left_token, right_token, version = heapq.heappop(heap)
                pair = (left_token, right_token)
                positions = pair_positions.get(pair)
                if (
                    positions
                    and pair_versions.get(pair) == version
                    and len(positions) == -negative_count
                    and len(positions) >= min_frequency
                ):
                    selected = pair
                    break
            if selected is None:
                break

            occurrences = sorted(pair_positions[selected])
            new_token = cls.BASE_VOCAB_SIZE + len(merges)
            merges.append(selected)

            for sequence_index, left_index in occurrences:
                sequence = sequences[sequence_index]
                tokens = sequence["tokens"]
                previous = sequence["previous"]
                following = sequence["following"]
                alive = sequence["alive"]
                right_index = following[left_index]
                if (
                    not alive[left_index]
                    or right_index < 0
                    or not alive[right_index]
                    or (tokens[left_index], tokens[right_index]) != selected
                ):
                    continue

                before_index = previous[left_index]
                after_index = following[right_index]
                if before_index >= 0:
                    remove_pair(
                        (tokens[before_index], tokens[left_index]),
                        (sequence_index, before_index),
                    )
                remove_pair(selected, (sequence_index, left_index))
                if after_index >= 0:
                    remove_pair(
                        (tokens[right_index], tokens[after_index]),
                        (sequence_index, right_index),
                    )

                tokens[left_index] = new_token
                alive[right_index] = False
                following[left_index] = after_index
                if after_index >= 0:
                    previous[after_index] = left_index

                if before_index >= 0:
                    add_pair(
                        (tokens[before_index], new_token),
                        (sequence_index, before_index),
                    )
                if after_index >= 0:
                    add_pair(
                        (new_token, tokens[after_index]),
                        (sequence_index, left_index),
                    )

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
