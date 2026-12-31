"""Deterministic byte-level BPE tokenizer for ADGI native language models."""
from __future__ import annotations

from collections import Counter
import hashlib
import json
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
    __slots__ = ("_parent_fingerprint", "_lineage_fingerprints", "_merges", "_pieces", "_merge_rank", "_vocab_size")

    def __init__(
        self,
        merges: Sequence[Sequence[int]] = (),
        *,
        parent_fingerprint: str | None = None,
        lineage_fingerprints: Sequence[str] = (),
    ):
        if parent_fingerprint is not None and (not isinstance(parent_fingerprint, str) or not parent_fingerprint):
            raise ValueError("parent_fingerprint must be a non-empty string when provided")
        lineage = tuple(lineage_fingerprints)
        if any(not isinstance(item, str) or len(item) != 64 or any(ch not in "0123456789abcdef" for ch in item) for item in lineage):
            raise ValueError("lineage_fingerprints must contain lowercase SHA-256 fingerprints")
        if len(set(lineage)) != len(lineage):
            raise ValueError("lineage_fingerprints cannot contain duplicates")
        if lineage and parent_fingerprint != lineage[-1]:
            raise ValueError("parent_fingerprint must match the final lineage fingerprint")
        # Legacy snapshots may have a parent fingerprint but predate full-chain metadata.
        self._parent_fingerprint = parent_fingerprint
        self._lineage_fingerprints = lineage
        merges_list: list[tuple[int, int]] = []
        seen_pairs = set()
        pieces: list[bytes] = [b"", b"", b"", b""]
        pieces.extend(bytes([value]) for value in range(256))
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
            merges_list.append((left, right))
            pieces.append(pieces[left] + pieces[right])
        self._merges = tuple(merges_list)
        self._pieces = tuple(pieces)
        self._vocab_size = self.BASE_VOCAB_SIZE + len(self._merges)
        self._merge_rank = {pair: rank for rank, pair in enumerate(self._merges)}

    @property
    def merges(self) -> tuple[tuple[int, int], ...]:
        return self._merges

    @property
    def vocab_size(self) -> int:
        return self._vocab_size

    @property
    def parent_fingerprint(self) -> str | None:
        return self._parent_fingerprint

    @property
    def lineage_fingerprints(self) -> tuple[str, ...]:
        return self._lineage_fingerprints

    @property
    def fingerprint(self) -> str:
        payload = {
            "tokenizer": self.tokenizer_id,
            "vocab_size": self.vocab_size,
            "merges": [list(pair) for pair in self.merges],
            "parent_fingerprint": self.parent_fingerprint,
        }
        if self.lineage_fingerprints:
            payload["lineage_fingerprints"] = list(self.lineage_fingerprints)
        encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    def extend(self, texts: Iterable[str], *, max_new_tokens: int | None = None, min_frequency: int = 2) -> "ByteBPETokenizer":
        """Return an append-only extension; existing IDs retain their byte meanings."""
        min_frequency = _require_integer(min_frequency, "min_frequency")
        if min_frequency < 2:
            raise ValueError("min_frequency must be at least two")
        if max_new_tokens is not None:
            max_new_tokens = _require_integer(max_new_tokens, "max_new_tokens")
            if max_new_tokens < 0:
                raise ValueError("max_new_tokens cannot be negative")
        if isinstance(texts, (str, bytes, bytearray)):
            raise TypeError("extension corpus must be an iterable of text documents, not one string")
        sequences = []
        for text in texts:
            if not isinstance(text, str):
                raise TypeError("extension corpus must contain strings")
            if text:
                sequences.append(self.encode(text, add_bos=False))
        if not sequences or max_new_tokens == 0:
            return self
        additions = []
        while max_new_tokens is None or len(additions) < max_new_tokens:
            counts: Counter[tuple[int, int]] = Counter()
            for sequence in sequences:
                counts.update(zip(sequence, sequence[1:]))
            if not counts:
                break
            pair, frequency = min(counts.items(), key=lambda item: (-item[1], item[0][0], item[0][1]))
            if frequency < min_frequency:
                break
            new_id = self.BASE_VOCAB_SIZE + len(self.merges) + len(additions)
            additions.append(pair)
            updated = []
            for sequence in sequences:
                merged = []
                index = 0
                while index < len(sequence):
                    if index + 1 < len(sequence) and sequence[index] == pair[0] and sequence[index + 1] == pair[1]:
                        merged.append(new_id)
                        index += 2
                    else:
                        merged.append(sequence[index])
                        index += 1
                updated.append(merged)
            sequences = updated
        if not additions:
            return self
        return type(self)(
            [*self.merges, *additions],
            parent_fingerprint=self.fingerprint,
            lineage_fingerprints=[*self.lineage_fingerprints, self.fingerprint],
        )

    @classmethod
    def train(
        cls,
        texts: Iterable[str],
        *,
        vocab_size: int | None = None,
        min_frequency: int = 2,
    ) -> "ByteBPETokenizer":
        if vocab_size is not None:
            vocab_size = _require_integer(vocab_size, "vocab_size")
        min_frequency = _require_integer(min_frequency, "min_frequency")
        if isinstance(texts, (str, bytes, bytearray)):
            raise TypeError("BPE training corpus must be an iterable of text documents, not one string")
        if vocab_size is not None and vocab_size < cls.BASE_VOCAB_SIZE:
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
        while vocab_size is None or cls.BASE_VOCAB_SIZE + len(merges) < vocab_size:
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

    def verify_lineage(self, ancestors: Sequence["ByteBPETokenizer"]) -> bool:
        """Verify every recorded ancestor snapshot, oldest first, against exact objects."""
        if self.parent_fingerprint is not None and not self.lineage_fingerprints:
            raise ValueError("legacy tokenizer snapshot does not contain a verifiable full lineage")
        if len(ancestors) != len(self.lineage_fingerprints):
            raise ValueError("tokenizer lineage ancestor count does not match metadata")
        expected_prefix: tuple[str, ...] = ()
        for index, ancestor in enumerate(ancestors):
            if not isinstance(ancestor, ByteBPETokenizer):
                raise TypeError("lineage ancestors must be ByteBPETokenizer snapshots")
            if ancestor.lineage_fingerprints != expected_prefix:
                raise ValueError("tokenizer lineage ancestor chain is not contiguous")
            if ancestor.fingerprint != self.lineage_fingerprints[index]:
                raise ValueError("tokenizer lineage fingerprint does not match ancestor snapshot")
            expected_prefix = (*expected_prefix, ancestor.fingerprint)
        if expected_prefix != self.lineage_fingerprints:
            raise ValueError("tokenizer lineage is incomplete")
        return True

    def to_metadata(self) -> dict:
        metadata = {
            "tokenizer": self.tokenizer_id,
            "vocab_size": self.vocab_size,
            "merges": [list(pair) for pair in self.merges],
            "fingerprint": self.fingerprint,
        }
        if self.parent_fingerprint is not None:
            metadata["parent_fingerprint"] = self.parent_fingerprint
            metadata["lineage_fingerprints"] = list(self.lineage_fingerprints)
        return metadata

    @classmethod
    def from_metadata(cls, metadata: Mapping) -> "ByteBPETokenizer":
        if not isinstance(metadata, Mapping) or metadata.get("tokenizer") != cls.tokenizer_id:
            raise ValueError("unsupported BPE tokenizer metadata")
        merges = metadata.get("merges")
        if not isinstance(merges, list):
            raise ValueError("BPE metadata merges must be a list")
        tokenizer = cls(
            merges,
            parent_fingerprint=metadata.get("parent_fingerprint"),
            lineage_fingerprints=metadata.get("lineage_fingerprints", ()),
        )
        metadata_vocab_size = _require_integer(metadata.get("vocab_size"), "metadata vocab_size")
        if metadata_vocab_size != tokenizer.vocab_size:
            raise ValueError("BPE metadata vocabulary size does not match merge table")
        metadata_fingerprint = metadata.get("fingerprint")
        if metadata_fingerprint is not None and metadata_fingerprint != tokenizer.fingerprint:
            raise ValueError("BPE metadata fingerprint does not match tokenizer contents")
        return tokenizer
