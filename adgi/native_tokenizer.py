"""Deterministic byte-level BPE tokenizer for ADGI native language models."""
from __future__ import annotations

import array
import heapq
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
        vocab_size: int,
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

        # Each byte occurrence is a node in a doubly linked sequence. Adjacent
        # edges are indexed by their token pair, so a merge updates only local
        # counts instead of rescanning the complete corpus for every merge.
        tokens = array.array("i")
        previous = array.array("i")
        following = array.array("i")
        edge_previous = array.array("i")
        edge_following = array.array("i")
        alive = bytearray()
        for text in texts:
            if not isinstance(text, str):
                raise TypeError("BPE training corpus must contain strings")
            raw = text.encode("utf-8")
            if not raw:
                continue
            base = len(tokens)
            size = len(raw)
            tokens.extend(byte + 4 for byte in raw)
            previous.append(-1)
            if size > 1:
                previous.extend(range(base, base + size - 1))
                following.extend(range(base + 1, base + size))
            following.append(-1)
            edge_previous.extend(array.array("i", [-1]) * size)
            edge_following.extend(array.array("i", [-1]) * size)
            alive.extend(b"\x01" * size)
        if not tokens:
            raise ValueError("BPE training corpus must contain non-empty text")

        pair_heads: dict[tuple[int, int], int] = {}
        pair_counts: dict[tuple[int, int], int] = {}
        pair_versions: dict[tuple[int, int], int] = {}
        for left in range(len(tokens)):
            right = following[left]
            if right < 0:
                continue
            pair = (tokens[left], tokens[right])
            head = pair_heads.get(pair, -1)
            edge_previous[left] = -1
            edge_following[left] = head
            if head >= 0:
                edge_previous[head] = left
            pair_heads[pair] = left
            pair_counts[pair] = pair_counts.get(pair, 0) + 1

        pair_versions.update({pair: 0 for pair in pair_counts})
        candidate_heap = [
            (-count, pair[0], pair[1], 0)
            for pair, count in pair_counts.items()
        ]
        heapq.heapify(candidate_heap)

        def remove_edge(left: int, right: int) -> None:
            if left < 0 or right < 0:
                return
            pair = (tokens[left], tokens[right])
            previous_edge = edge_previous[left]
            following_edge = edge_following[left]
            if previous_edge >= 0:
                edge_following[previous_edge] = following_edge
            elif following_edge >= 0:
                pair_heads[pair] = following_edge
            else:
                pair_heads.pop(pair, None)
            if following_edge >= 0:
                edge_previous[following_edge] = previous_edge
            edge_previous[left] = -1
            edge_following[left] = -1

            count = pair_counts[pair] - 1
            if count:
                pair_counts[pair] = count
            else:
                pair_counts.pop(pair, None)
                pair_heads.pop(pair, None)
            version = pair_versions.get(pair, 0) + 1
            pair_versions[pair] = version
            if count:
                heapq.heappush(
                    candidate_heap,
                    (-count, pair[0], pair[1], version),
                )

        def add_edge(left: int, right: int) -> None:
            if left < 0 or right < 0:
                return
            pair = (tokens[left], tokens[right])
            head = pair_heads.get(pair, -1)
            edge_previous[left] = -1
            edge_following[left] = head
            if head >= 0:
                edge_previous[head] = left
            pair_heads[pair] = left
            count = pair_counts.get(pair, 0) + 1
            pair_counts[pair] = count
            version = pair_versions.get(pair, 0) + 1
            pair_versions[pair] = version
            heapq.heappush(
                candidate_heap,
                (-count, pair[0], pair[1], version),
            )

        merges: list[tuple[int, int]] = []
        while cls.BASE_VOCAB_SIZE + len(merges) < vocab_size:
            while candidate_heap:
                negative_frequency, left_token, right_token, version = heapq.heappop(
                    candidate_heap
                )
                pair = (left_token, right_token)
                frequency = pair_counts.get(pair, 0)
                if (
                    pair_versions.get(pair, 0) == version
                    and frequency == -negative_frequency
                ):
                    break
            else:
                break
            if frequency < min_frequency:
                break

            # Snapshot and sort active occurrences to preserve the original
            # BPE left-to-right, non-overlapping merge contract.
            occurrences = []
            node = pair_heads[pair]
            while node >= 0:
                occurrences.append(node)
                node = edge_following[node]
            occurrences.sort()

            new_id = cls.BASE_VOCAB_SIZE + len(merges)
            merges.append(pair)
            for left in occurrences:
                if not alive[left]:
                    continue
                right = following[left]
                if (
                    right < 0
                    or not alive[right]
                    or tokens[left] != left_token
                    or tokens[right] != right_token
                ):
                    continue

                left_previous = previous[left]
                right_following = following[right]
                remove_edge(left_previous, left)
                remove_edge(left, right)
                remove_edge(right, right_following)

                tokens[left] = new_id
                alive[right] = 0
                following[left] = right_following
                previous[right] = -1
                following[right] = -1
                if right_following >= 0:
                    previous[right_following] = left
                if left_previous >= 0:
                    following[left_previous] = left

                add_edge(left_previous, left)
                add_edge(left, right_following)

            if pair_counts.get(pair, 0):
                raise RuntimeError("incremental BPE merge left active occurrences behind")

            # Lazy heap entries are bounded by periodic compaction.
            if len(candidate_heap) > max(4096, 4 * len(pair_counts)):
                candidate_heap = [
                    (-count, item[0], item[1], pair_versions[item])
                    for item, count in pair_counts.items()
                ]
                heapq.heapify(candidate_heap)

        return cls(merges)

    def encode(self, text: str, *, add_bos: bool = True, add_eos: bool = False) -> list[int]:
        if not isinstance(text, str):
            raise TypeError("text must be str")
        if not isinstance(add_bos, bool) or not isinstance(add_eos, bool):
            raise TypeError("add_bos and add_eos must be bool")

        raw = text.encode("utf-8")
        tokens = array.array("i", (byte + 4 for byte in raw))
        size = len(tokens)
        if size:
            previous = array.array("i", [-1])
            if size > 1:
                previous.extend(range(size - 1))
            following = array.array("i", range(1, size))
            following.append(-1)
            alive = bytearray(b"\x01" * size)
            candidate_heap = []

            def push_edge(left: int, right: int) -> None:
                if left < 0 or right < 0:
                    return
                rank = self._merge_rank.get((tokens[left], tokens[right]))
                if rank is not None:
                    heapq.heappush(candidate_heap, (rank, left))

            for left in range(size - 1):
                push_edge(left, left + 1)

            while candidate_heap:
                rank, left = heapq.heappop(candidate_heap)
                if not alive[left]:
                    continue
                right = following[left]
                if right < 0 or not alive[right]:
                    continue
                left_token, right_token = self.merges[rank]
                if tokens[left] != left_token or tokens[right] != right_token:
                    continue

                left_previous = previous[left]
                right_following = following[right]
                tokens[left] = self.BASE_VOCAB_SIZE + rank
                alive[right] = 0
                following[left] = right_following
                previous[right] = -1
                following[right] = -1
                if right_following >= 0:
                    previous[right_following] = left
                if left_previous >= 0:
                    following[left_previous] = left
                push_edge(left_previous, left)
                push_edge(left, right_following)

            merged_tokens = []
            node = 0
            while node >= 0:
                merged_tokens.append(tokens[node])
                node = following[node]
        else:
            merged_tokens = []

        if add_bos:
            merged_tokens.insert(0, self.BOS)
        if add_eos:
            merged_tokens.append(self.EOS)
        return merged_tokens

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
