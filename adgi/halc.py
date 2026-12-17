"""Experimental hierarchical adaptive language coding (HALC).

HALC v0.1 is a lossless lexical compression/tokenization experiment. It does
not merge distinct meanings or perform semantic normalization.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import hashlib
import json
import re
from typing import Iterable, Mapping, Sequence

BASE_VOCAB_SIZE = 260
ARTIFACT_SCHEMA = "adgi-halc-tokenizer-v2"
_ALLOWED_KINDS = {"character", "word", "ngram", "phrase", "idiom", "fixed_expression"}


def _canonical(value: object) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


@dataclass(frozen=True)
class DictionaryEntry:
    surface: str
    kind: str = "ngram"
    frequency: int = 0
    language: str = "und"
    admission_status: str = "approved"
    entry_class: str = "fixed_lexical"
    variable_policy: str = "none"

    def __post_init__(self) -> None:
        if not isinstance(self.surface, str) or not self.surface:
            raise ValueError("dictionary surface must be a non-empty string")
        if any(ord(ch) < 0x20 for ch in self.surface):
            raise ValueError("dictionary surface cannot contain control characters")
        if self.kind not in _ALLOWED_KINDS:
            raise ValueError(f"unsupported dictionary entry kind: {self.kind}")
        if isinstance(self.frequency, bool) or not isinstance(self.frequency, int) or self.frequency < 0:
            raise ValueError("frequency must be a non-negative integer")
        if not isinstance(self.language, str) or not self.language:
            raise ValueError("language must be a non-empty string")
        if self.admission_status not in {"candidate", "approved", "rejected"}:
            raise ValueError("admission_status must be candidate, approved or rejected")
        if self.entry_class != "fixed_lexical":
            raise ValueError("HALC dictionary entries must be fixed_lexical")
        if self.variable_policy != "none":
            raise ValueError("fixed lexical entries cannot declare runtime variables")

    def to_dict(self) -> dict:
        return {
            "surface": self.surface, "kind": self.kind, "frequency": self.frequency,
            "language": self.language, "admission_status": self.admission_status,
            "entry_class": self.entry_class, "variable_policy": self.variable_policy,
        }


class HALCTokenizer:
    """Lossless byte-fallback tokenizer with multi-granularity literal entries.

    IDs 0..3 are reserved; IDs 4..259 represent raw UTF-8 bytes; dictionary
    entries start at 260. A dictionary is immutable for a tokenizer instance.
    """

    PAD, BOS, EOS, UNK = 0, 1, 2, 3
    tokenizer_id = ARTIFACT_SCHEMA

    def __init__(self, entries: Sequence[DictionaryEntry] = (), *, allow_unreviewed: bool = False):
        normalized = []
        seen = set()
        for entry in entries:
            if not isinstance(entry, DictionaryEntry):
                if isinstance(entry, Mapping):
                    entry = DictionaryEntry(**entry)
                else:
                    raise TypeError("entries must contain DictionaryEntry values or mappings")
            if entry.surface in seen:
                raise ValueError(f"duplicate dictionary surface: {entry.surface!r}")
            if entry.admission_status == "rejected":
                raise ValueError(f"rejected dictionary entry cannot be loaded: {entry.surface!r}")
            if entry.admission_status != "approved" and not allow_unreviewed:
                raise ValueError(f"unreviewed dictionary entry cannot be loaded: {entry.surface!r}")
            seen.add(entry.surface)
            normalized.append(entry)
        normalized.sort(key=lambda e: (e.surface.encode("utf-8"), e.kind, e.language))
        self.entries = tuple(normalized)
        self.vocab_size = BASE_VOCAB_SIZE + len(self.entries)
        self._id_to_bytes = {
            BASE_VOCAB_SIZE + i: entry.surface.encode("utf-8")
            for i, entry in enumerate(self.entries)
        }
        self._trie: dict = {}
        for token_id, entry in ((BASE_VOCAB_SIZE + i, e) for i, e in enumerate(self.entries)):
            node = self._trie
            for char in entry.surface:
                node = node.setdefault(char, {})
            node[None] = token_id
        self.dictionary_sha256 = hashlib.sha256(
            _canonical([e.to_dict() for e in self.entries])
        ).hexdigest()

    def encode_with_offsets(
        self, text: str, *, add_bos: bool = True, add_eos: bool = False,
    ) -> list[tuple[int, int, int]]:
        """Return (token_id, start_character, end_character) spans."""
        if not isinstance(text, str):
            raise TypeError("text must be str")
        n = len(text)
        best_cost = [0] * (n + 1)
        choices: list[tuple[str, int, int] | None] = [None] * (n + 1)
        for i in range(n - 1, -1, -1):
            best_cost[i] = len(text[i].encode("utf-8")) + best_cost[i + 1]
            choices[i] = ("bytes", i + 1, -1)
            node = self._trie
            j = i
            while j < n and text[j] in node:
                node = node[text[j]]
                j += 1
                token_id = node.get(None)
                if token_id is not None:
                    candidate_cost = 1 + best_cost[j]
                    if candidate_cost < best_cost[i]:
                        best_cost[i] = candidate_cost
                        choices[i] = ("entry", j, token_id)
        spans: list[tuple[int, int, int]] = []
        if add_bos:
            spans.append((self.BOS, 0, 0))
        i = 0
        while i < n:
            choice = choices[i]
            assert choice is not None
            kind, end, token_id = choice
            if kind == "entry":
                spans.append((token_id, i, end))
            else:
                for byte in text[i].encode("utf-8"):
                    spans.append((byte + 4, i, end))
            i = end
        if add_eos:
            spans.append((self.EOS, n, n))
        return spans

    def encode(self, text: str, *, add_bos: bool = True, add_eos: bool = False) -> list[int]:
        return [
            token_id
            for token_id, _, _ in self.encode_with_offsets(
                text, add_bos=add_bos, add_eos=add_eos,
            )
        ]

    def decode(self, ids: Iterable[int]) -> str:
        payload = bytearray()
        for token in ids:
            if isinstance(token, bool) or not isinstance(token, int):
                raise TypeError("token IDs must be integers")
            if token in (self.PAD, self.BOS, self.EOS):
                continue
            if token == self.UNK:
                raise ValueError("UNK cannot be decoded losslessly")
            if 4 <= token < BASE_VOCAB_SIZE:
                payload.append(token - 4)
            elif token in self._id_to_bytes:
                payload.extend(self._id_to_bytes[token])
            else:
                raise ValueError(f"token ID {token} is outside this tokenizer vocabulary")
        return payload.decode("utf-8", errors="strict")

    def to_metadata(self) -> dict:
        entries = [entry.to_dict() for entry in self.entries]
        return {
            "schema": ARTIFACT_SCHEMA,
            "base_vocab_size": BASE_VOCAB_SIZE,
            "vocab_size": self.vocab_size,
            "entries": entries,
            "dictionary_sha256": self.dictionary_sha256,
        }

    @classmethod
    def from_metadata(
        cls, metadata: Mapping, *, allow_unreviewed: bool = False,
    ) -> "HALCTokenizer":
        if not isinstance(metadata, Mapping) or metadata.get("schema") != ARTIFACT_SCHEMA:
            raise ValueError("unsupported HALC tokenizer metadata")
        if metadata.get("base_vocab_size") != BASE_VOCAB_SIZE:
            raise ValueError("HALC base vocabulary mismatch")
        entries = metadata.get("entries")
        if not isinstance(entries, list):
            raise ValueError("HALC entries must be a list")
        tokenizer = cls(entries, allow_unreviewed=allow_unreviewed)
        if metadata.get("vocab_size") != tokenizer.vocab_size:
            raise ValueError("HALC vocabulary size mismatch")
        if metadata.get("dictionary_sha256") != tokenizer.dictionary_sha256:
            raise ValueError("HALC dictionary digest mismatch")
        return tokenizer


_VARIABLE_MARKERS = re.compile(
    r"[0-9０-９]|[{}<>$%]|(?:\b(?:if|then|else|when|where|amount|date|name|id)\b)|(?:如果|假如|当|则|需要|大于|小于|等于|不少于|超过|低于|达到)",
    re.IGNORECASE,
)
_SENTENCE_OR_SLOT_PUNCTUATION = set("。！？!?；;：:，,、()（）[]【】")
 
def is_fixed_literal_candidate(surface: str) -> bool:
    """Conservative lexical screen, not an entity recognizer or semantic proof.

    Reject obvious values, placeholders, control syntax and sentence-like
    punctuation. Proper names and context-dependent entities still require
    explicit human/domain lexicon approval before production admission.
    """
    if not isinstance(surface, str) or not surface:
        return False
    if any(ch.isspace() or ord(ch) < 0x20 for ch in surface):
        return False
    if any(ch in _SENTENCE_OR_SLOT_PUNCTUATION for ch in surface):
        return False
    if _VARIABLE_MARKERS.search(surface):
        return False
    return True


def mine_ngram_entries(
    documents: Iterable[str], *, min_frequency: int = 3, max_chars: int = 8,
    max_entries: int = 4096,
) -> list[DictionaryEntry]:
    """Mine repeated fixed-looking literal n-grams as diagnostic candidates.

    Obvious numbers, placeholders, control syntax and sentence punctuation are
    excluded. This conservative screen cannot identify arbitrary proper names
    or prove that a phrase is semantically invariant: candidates still require
    an approved domain lexicon/review before production vocabulary admission.

    Counts never cross document boundaries. Whitespace-containing candidates
    are excluded in v0.1 to avoid surprising boundary merges.
    """
    if isinstance(min_frequency, bool) or not isinstance(min_frequency, int) or min_frequency < 2:
        raise ValueError("min_frequency must be at least two")
    if isinstance(max_chars, bool) or not isinstance(max_chars, int) or max_chars < 2:
        raise ValueError("max_chars must be at least two")
    if isinstance(max_entries, bool) or not isinstance(max_entries, int) or max_entries < 0:
        raise ValueError("max_entries must be non-negative")
    counts: Counter[str] = Counter()
    for document in documents:
        if not isinstance(document, str):
            raise TypeError("documents must contain strings")
        # For each fixed candidate surface, count a deterministic maximum-size
        # non-overlapping occurrence set. Raw overlapping substring counts
        # inflate savings (e.g. "aaaaaa" contains five overlapping "aa" spans,
        # but only three dictionary tokens can be emitted).
        last_end_by_surface: dict[str, int] = {}
        for start in range(len(document)):
            upper = min(len(document), start + max_chars)
            for end in range(start + 2, upper + 1):
                candidate = document[start:end]
                if not is_fixed_literal_candidate(candidate):
                    continue
                if start >= last_end_by_surface.get(candidate, -1):
                    counts[candidate] += 1
                    last_end_by_surface[candidate] = end
    ranked = []
    for surface, frequency in counts.items():
        if frequency < min_frequency:
            continue
        gross_savings = frequency * (len(surface.encode("utf-8")) - 1)
        if gross_savings > 0:
            ranked.append((gross_savings, frequency, len(surface), surface.encode("utf-8"), surface))
    ranked.sort(key=lambda item: (-item[0], -item[1], -item[2], item[3]))
    return [
        DictionaryEntry(
            surface=surface, kind="ngram", frequency=frequency,
            admission_status="candidate",
        )
        for _, frequency, _, _, surface in ranked[:max_entries]
    ]


def token_count_report(text: str, tokenizer: HALCTokenizer) -> dict:
    """Report logical token savings; does not claim physical storage compression."""
    encoded = tokenizer.encode(text, add_bos=False, add_eos=False)
    byte_count = len(text.encode("utf-8"))
    return {
        "utf8_bytes": byte_count,
        "utf8_byte_fallback_token_count": byte_count,
        "halc_token_count": len(encoded),
        "token_reduction_fraction_vs_byte_fallback": (
            1.0 - len(encoded) / byte_count if byte_count else 0.0
        ),
        "dictionary_entries": len(tokenizer.entries),
        "dictionary_sha256": tokenizer.dictionary_sha256,
    }
