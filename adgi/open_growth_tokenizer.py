"""Experimental Boundary-Aware Phrase Lexicon tokenizer.

This is a bounded-work micro-corpus prototype, not a production tokenizer.
Candidate mining is deliberately guarded because the current exact miner
enumerates all substrings; full-corpus use is prohibited until replaced by a
reviewed bounded-memory miner.
"""
from __future__ import annotations

from collections import defaultdict
import hashlib
import json
import operator
import unicodedata
from typing import Iterable, Mapping, Sequence


def _integer(value, field: str) -> int:
    if isinstance(value, bool):
        raise TypeError(f"{field} must be an integer, not bool")
    try:
        return operator.index(value)
    except TypeError as exc:
        raise TypeError(f"{field} must be an integer") from exc


def _is_han(char: str) -> bool:
    code = ord(char)
    return (
        0x3400 <= code <= 0x4DBF
        or 0x4E00 <= code <= 0x9FFF
        or 0xF900 <= code <= 0xFAFF
        or 0x20000 <= code <= 0x3134F
    )


def _lexical_spans(text: str) -> tuple[bytes, ...]:
    """Split text into reversible descriptive spans, never semantic classes."""
    spans: list[bytes] = []
    current: list[str] = []
    current_kind: str | None = None

    def flush() -> None:
        nonlocal current, current_kind
        if current:
            spans.append("".join(current).encode("utf-8"))
        current = []
        current_kind = None

    for char in text:
        category = unicodedata.category(char)
        if char.isspace():
            kind = "space"
        elif _is_han(char):
            kind = "han"
        elif category[0] in ("L", "M", "N"):
            kind = "word"
        else:
            kind = "symbol"

        if kind == "han" or kind == "symbol":
            flush()
            spans.append(char.encode("utf-8"))
        elif kind != current_kind:
            flush()
            current = [char]
            current_kind = kind
        else:
            current.append(char)
    flush()
    return tuple(spans)


def _mine_phrases(
    documents: Sequence[str],
    *,
    max_mining_work: int,
    max_new_tokens: int | None = None,
) -> tuple[bytes, ...]:
    sequences = [list(_lexical_spans(text)) for text in documents if text]
    if not sequences:
        return ()
    selected: list[bytes] = []
    selected_set: set[bytes] = set()
    work = 0
    while max_new_tokens is None or len(selected) < max_new_tokens:
        occurrences: dict[tuple[bytes, ...], list[tuple[int, int]]] = defaultdict(list)
        for doc_index, sequence in enumerate(sequences):
            count = len(sequence)
            work += count * (count + 1) // 2
            if work > max_mining_work:
                raise ValueError(
                    "prototype phrase miner exceeded max_mining_work; "
                    "use only a smaller synthetic corpus until a bounded miner is implemented"
                )
            for start in range(count):
                candidate: list[bytes] = []
                for end in range(start, count):
                    candidate.append(sequence[end])
                    occurrences[tuple(candidate)].append((doc_index, start))
        ranked: list[tuple[int, bytes, tuple[bytes, ...], list[tuple[int, int]]]] = []
        for candidate, positions in occurrences.items():
            if len(positions) < 2:
                continue
            phrase = b"".join(candidate)
            if phrase in selected_set:
                continue
            # Greedy left-to-right non-overlap count, independently per document.
            used_until: dict[int, int] = {}
            nonoverlap = 0
            for doc_index, start in positions:
                if start >= used_until.get(doc_index, 0):
                    nonoverlap += 1
                    used_until[doc_index] = start + len(candidate)
            # Dictionary bytes plus a conservative fixed metadata allowance.
            net_gain = nonoverlap * (len(phrase) - 1) - (len(phrase) + 8)
            if net_gain > 0:
                ranked.append((net_gain, phrase, candidate, positions))
        if not ranked:
            break
        ranked.sort(key=lambda item: (-item[0], item[1]))
        _, phrase, candidate, positions = ranked[0]
        selected.append(phrase)
        selected_set.add(phrase)
        if len(candidate) == 1:
            continue

        by_doc: dict[int, list[int]] = defaultdict(list)
        for doc_index, start in positions:
            by_doc[doc_index].append(start)
        updated: list[list[bytes]] = []
        for doc_index, sequence in enumerate(sequences):
            starts = set()
            last_end = -1
            for start in sorted(by_doc.get(doc_index, ())):
                if start >= last_end and tuple(sequence[start:start + len(candidate)]) == candidate:
                    starts.add(start)
                    last_end = start + len(candidate)
            merged: list[bytes] = []
            index = 0
            while index < len(sequence):
                if index in starts:
                    merged.append(phrase)
                    index += len(candidate)
                else:
                    merged.append(sequence[index])
                    index += 1
            updated.append(merged)
        sequences = updated
    return tuple(selected)


class BoundaryAwarePhraseTokenizer:
    """Immutable phrase dictionary with longest-match encoding and byte fallback."""

    PAD, BOS, EOS, UNK = 0, 1, 2, 3
    BASE_VOCAB_SIZE = 260
    tokenizer_id = "adgi-boundary-aware-phrase-lexicon-v1"
    schema_version = 1
    segmentation_policy = "unicode-category-han-codepoint-v1"
    __slots__ = ("_phrases", "_parent_fingerprint", "_lineage_fingerprints", "_trie")

    def __init__(
        self,
        phrases: Sequence[bytes] = (),
        *,
        parent_fingerprint: str | None = None,
        lineage_fingerprints: Sequence[str] = (),
    ):
        lineage = tuple(lineage_fingerprints)
        if parent_fingerprint is not None and (not isinstance(parent_fingerprint, str) or not parent_fingerprint):
            raise ValueError("parent_fingerprint must be a non-empty string")
        if any(not isinstance(item, str) or len(item) != 64 for item in lineage):
            raise ValueError("lineage_fingerprints must contain SHA-256 fingerprints")
        if len(set(lineage)) != len(lineage):
            raise ValueError("lineage_fingerprints cannot contain duplicates")
        if lineage and parent_fingerprint != lineage[-1]:
            raise ValueError("parent_fingerprint must match the final lineage fingerprint")
        normalized = []
        seen = set()
        for phrase in phrases:
            if not isinstance(phrase, bytes) or not phrase:
                raise ValueError("phrase entries must be non-empty bytes")
            phrase.decode("utf-8", errors="strict")
            if phrase in seen:
                raise ValueError("phrase entries cannot contain duplicates")
            seen.add(phrase)
            normalized.append(phrase)
        self._phrases = tuple(normalized)
        self._parent_fingerprint = parent_fingerprint
        self._lineage_fingerprints = lineage
        trie: dict = {}
        for index, phrase in enumerate(self._phrases):
            node = trie
            for byte in phrase:
                node = node.setdefault(byte, {})
            node[None] = self.BASE_VOCAB_SIZE + index
        self._trie = trie

    @property
    def phrases(self) -> tuple[bytes, ...]:
        return self._phrases

    @property
    def vocab_size(self) -> int:
        return self.BASE_VOCAB_SIZE + len(self._phrases)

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
            "schema_version": self.schema_version,
            "segmentation_policy": self.segmentation_policy,
            "vocab_size": self.vocab_size,
            "phrases_hex": [phrase.hex() for phrase in self.phrases],
            "parent_fingerprint": self.parent_fingerprint,
            "lineage_fingerprints": list(self.lineage_fingerprints),
        }
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    @classmethod
    def train(
        cls,
        texts: Iterable[str],
        *,
        max_mining_work: int = 250_000,
        max_new_tokens: int | None = None,
    ) -> "BoundaryAwarePhraseTokenizer":
        if isinstance(texts, (str, bytes, bytearray)):
            raise TypeError("training corpus must be an iterable of text documents")
        documents = []
        for text in texts:
            if not isinstance(text, str):
                raise TypeError("training corpus must contain strings")
            if text:
                documents.append(text)
        if not documents:
            raise ValueError("training corpus must contain non-empty text")
        max_mining_work = _integer(max_mining_work, "max_mining_work")
        if max_mining_work < 1:
            raise ValueError("max_mining_work must be positive")
        if max_new_tokens is not None:
            max_new_tokens = _integer(max_new_tokens, "max_new_tokens")
            if max_new_tokens < 0:
                raise ValueError("max_new_tokens cannot be negative")
        phrases = _mine_phrases(
            documents, max_mining_work=max_mining_work, max_new_tokens=max_new_tokens
        )
        return cls(phrases)

    def extend(
        self,
        texts: Iterable[str],
        *,
        max_mining_work: int = 250_000,
        max_new_tokens: int | None = None,
    ) -> "BoundaryAwarePhraseTokenizer":
        if isinstance(texts, (str, bytes, bytearray)):
            raise TypeError("extension corpus must be an iterable of text documents")
        documents = []
        for text in texts:
            if not isinstance(text, str):
                raise TypeError("extension corpus must contain strings")
            if text:
                documents.append(text)
        if max_new_tokens is not None:
            max_new_tokens = _integer(max_new_tokens, "max_new_tokens")
            if max_new_tokens < 0:
                raise ValueError("max_new_tokens cannot be negative")
        max_mining_work = _integer(max_mining_work, "max_mining_work")
        if max_mining_work < 1:
            raise ValueError("max_mining_work must be positive")
        if not documents or max_new_tokens == 0:
            return self
        additions = _mine_phrases(
            documents,
            max_mining_work=max_mining_work,
            max_new_tokens=max_new_tokens,
        )
        existing = set(self.phrases)
        additions = tuple(item for item in additions if item not in existing)
        if not additions:
            return self
        return type(self)(
            (*self.phrases, *additions),
            parent_fingerprint=self.fingerprint,
            lineage_fingerprints=(*self.lineage_fingerprints, self.fingerprint),
        )

    def encode(self, text: str, *, add_bos: bool = True, add_eos: bool = False) -> list[int]:
        if not isinstance(text, str):
            raise TypeError("text must be str")
        if not isinstance(add_bos, bool) or not isinstance(add_eos, bool):
            raise TypeError("add_bos and add_eos must be bool")
        data = text.encode("utf-8")
        tokens: list[int] = []
        index = 0
        while index < len(data):
            node = self._trie
            cursor = index
            best_id = None
            best_end = index
            while cursor < len(data) and data[cursor] in node:
                node = node[data[cursor]]
                cursor += 1
                token_id = node.get(None)
                if token_id is not None:
                    best_id, best_end = token_id, cursor
            if best_id is not None:
                tokens.append(best_id)
                index = best_end
            else:
                tokens.append(data[index] + 4)
                index += 1
        if add_bos:
            tokens.insert(0, self.BOS)
        if add_eos:
            tokens.append(self.EOS)
        return tokens

    def decode(self, ids: Iterable[int], *, errors: str = "replace") -> str:
        if errors not in ("strict", "replace", "ignore"):
            raise ValueError("errors must be 'strict', 'replace', or 'ignore'")
        data = bytearray()
        for token in ids:
            token_id = _integer(token, "token ID")
            if token_id < 0 or token_id >= self.vocab_size:
                raise ValueError("token ID is outside this tokenizer vocabulary")
            if 4 <= token_id < self.BASE_VOCAB_SIZE:
                data.append(token_id - 4)
            elif token_id >= self.BASE_VOCAB_SIZE:
                data.extend(self.phrases[token_id - self.BASE_VOCAB_SIZE])
        return data.decode("utf-8", errors=errors)

    def to_metadata(self) -> dict:
        return {
            "tokenizer": self.tokenizer_id,
            "schema_version": self.schema_version,
            "segmentation_policy": self.segmentation_policy,
            "vocab_size": self.vocab_size,
            "phrases_hex": [phrase.hex() for phrase in self.phrases],
            "parent_fingerprint": self.parent_fingerprint,
            "lineage_fingerprints": list(self.lineage_fingerprints),
            "fingerprint": self.fingerprint,
        }

    @classmethod
    def from_metadata(cls, metadata: Mapping) -> "BoundaryAwarePhraseTokenizer":
        if not isinstance(metadata, Mapping) or metadata.get("tokenizer") != cls.tokenizer_id:
            raise ValueError("unsupported phrase tokenizer metadata")
        if metadata.get("schema_version") != cls.schema_version:
            raise ValueError("unsupported phrase tokenizer schema version")
        if metadata.get("segmentation_policy") != cls.segmentation_policy:
            raise ValueError("unsupported phrase tokenizer segmentation policy")
        phrases_hex = metadata.get("phrases_hex")
        if not isinstance(phrases_hex, list) or any(not isinstance(item, str) for item in phrases_hex):
            raise ValueError("phrase metadata must contain a list of hex strings")
        tokenizer = cls(
            [bytes.fromhex(item) for item in phrases_hex],
            parent_fingerprint=metadata.get("parent_fingerprint"),
            lineage_fingerprints=metadata.get("lineage_fingerprints", ()),
        )
        if _integer(metadata.get("vocab_size"), "metadata vocab_size") != tokenizer.vocab_size:
            raise ValueError("phrase metadata vocabulary size does not match entries")
        if metadata.get("fingerprint") != tokenizer.fingerprint:
            raise ValueError("phrase metadata fingerprint does not match contents")
        return tokenizer
