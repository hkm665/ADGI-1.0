"""Document-level text ingestion and causal next-token batches for ADGI."""
from __future__ import annotations

import hashlib
import json
import math
import operator
import re
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

try:
    import torch
    from torch.utils.data import DataLoader, Dataset, Sampler
except ImportError as exc:
    torch = None
    DataLoader = Dataset = Sampler = None
    _TORCH_IMPORT_ERROR = exc
else:
    _TORCH_IMPORT_ERROR = None

from .native_transformer import ByteTokenizer
from .cognitive_context import CognitiveContextItem, encode_cognitive_context

TEXT_SPLIT_ALGORITHM = "normalized-text-context-bundle-components-v2"
CORPUS_FINGERPRINT_SCHEMA = "adgi-corpus-fingerprint-v2"



def _require_integer(value, name: str, *, minimum: int | None = None) -> int:
    if isinstance(value, bool):
        raise TypeError(f"{name} must be an integer, not bool")
    try:
        value = operator.index(value)
    except TypeError as exc:
        raise TypeError(f"{name} must be an integer") from exc
    if minimum is not None and value < minimum:
        raise ValueError(f"{name} must be at least {minimum}")
    return value

def _is_cjk_ideograph(char: str) -> bool:
    """Return whether one Unicode character is in an assigned CJK ideograph range."""
    codepoint = ord(char)
    return (
        0x3400 <= codepoint <= 0x4DBF
        or 0x4E00 <= codepoint <= 0x9FFF
        or 0xF900 <= codepoint <= 0xFAFF
        # Assigned supplementary CJK Unified Ideograph ranges. Keep gaps excluded.
        or 0x20000 <= codepoint <= 0x2A6DF
        or 0x2A700 <= codepoint <= 0x2B73F
        or 0x2B740 <= codepoint <= 0x2B81F
        or 0x2B820 <= codepoint <= 0x2CEAF
        or 0x2CEB0 <= codepoint <= 0x2EBEF
        or 0x2EBF0 <= codepoint <= 0x2EE5F
        or 0x30000 <= codepoint <= 0x3134F
        or 0x31350 <= codepoint <= 0x323AF
    )


def _language_bucket(text: str) -> str:
    cjk = sum(1 for char in text if _is_cjk_ideograph(char))
    latin = sum(1 for char in text if char.isascii() and char.isalpha())
    if cjk == 0 and latin == 0:
        return "other"
    return "zh" if cjk >= latin else "en"

def _target_block_language(tokenizer, target_token_ids, fallback_language: str) -> str:
    """Classify intact language evidence without losing valid text at UTF-8 edges."""
    try:
        target_text = tokenizer.decode(target_token_ids, errors="strict")
    except UnicodeDecodeError:
        # Byte blocks can split a multibyte CJK character. Replacement decoding
        # preserves complete CJK/Latin evidence. A single Latin letter beside a
        # partial CJK code point is too little evidence to override the document
        # fallback, but a real English fragment must not be hidden by that edge.
        target_text = tokenizer.decode(target_token_ids, errors="replace")
        has_intact_cjk = any(_is_cjk_ideograph(char) for char in target_text)
        intact_latin_count = sum(
            1 for char in target_text if char.isascii() and char.isalpha()
        )
        if not has_intact_cjk and intact_latin_count < 2:
            return fallback_language
    bucket = _language_bucket(target_text)
    return fallback_language if bucket == "other" else bucket

@dataclass(frozen=True)
class TextDocument:
    document_id: str
    text: str
    source: str
    context: tuple[CognitiveContextItem, ...] = ()
    assistant_turn_end_offsets: tuple[int, ...] = ()
    assistant_turn_start_offsets: tuple[int, ...] = ()


def encode_text_document(document: TextDocument, tokenizer) -> list[int]:
    """Encode with an EOS target after every declared assistant response."""
    offsets = document.assistant_turn_end_offsets
    if not offsets:
        return tokenizer.encode(document.text, add_bos=True, add_eos=True)
    previous = 0
    for offset in offsets:
        if isinstance(offset, bool) or not isinstance(offset, int):
            raise ValueError("assistant turn offsets must be integers")
        if offset <= previous or offset > len(document.text):
            raise ValueError("assistant turn offsets must be strictly increasing and within text")
        previous = offset
    if offsets[-1] != len(document.text):
        raise ValueError("last assistant turn offset must end the document")
    token_ids = [tokenizer.BOS]
    cursor = 0
    for offset in offsets:
        segment = document.text[cursor:offset]
        if segment:
            token_ids.extend(tokenizer.encode(segment, add_bos=False, add_eos=False))
        token_ids.append(tokenizer.EOS)
        cursor = offset
    return token_ids


def _require_torch() -> None:
    if torch is None:
        raise RuntimeError("PyTorch is required for ADGI text data loading") from _TORCH_IMPORT_ERROR


def load_text_documents(source: str | Path) -> list[TextDocument]:
    """Load UTF-8 documents; JSONL rows are parsed incrementally, one line at a time.

    A plain-text file is one document. Each non-empty JSONL row is one document.
    Directories are traversed recursively in stable path order. The returned
    document collection is still materialized; this avoids an additional
    whole-file JSONL string/splitlines copy but is not a disk-backed corpus index.
    """
    root = Path(source)
    if not root.exists():
        raise FileNotFoundError(f"text corpus path does not exist: {root}")
    files = [root] if root.is_file() else sorted(
        p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in {".txt", ".md", ".jsonl"}
    )
    if root.is_file() and root.suffix.lower() not in {".txt", ".md", ".jsonl"}:
        raise ValueError("supported corpus files are .txt, .md, and .jsonl")
    documents: list[TextDocument] = []

    def append_jsonl_record(line: str, relative: str, line_number: int) -> None:
        if not line.strip():
            return
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid JSONL at {relative}:{line_number}") from exc
        if not isinstance(record, dict) or not isinstance(record.get("text"), str):
            raise ValueError(f"JSONL record at {relative}:{line_number} requires string field 'text'")
        text_value = record["text"]
        if not text_value.strip():
            raise ValueError(f"empty document at {relative}:{line_number}")
        document_id = record.get("id", f"{relative}:{line_number}")
        if not isinstance(document_id, str) or not document_id.strip():
            raise ValueError(f"invalid document id at {relative}:{line_number}")
        raw_context = record.get("context", [])
        if not isinstance(raw_context, list):
            raise ValueError(f"context at {relative}:{line_number} must be a list")
        raw_turn_offsets = record.get("assistant_turn_end_offsets", [])
        if not isinstance(raw_turn_offsets, list):
            raise ValueError(f"assistant_turn_end_offsets at {relative}:{line_number} must be a list")
        turn_offsets = []
        previous_offset = 0
        for offset in raw_turn_offsets:
            if isinstance(offset, bool) or not isinstance(offset, int):
                raise ValueError(f"assistant turn offsets at {relative}:{line_number} must be integers")
            if offset <= previous_offset or offset > len(text_value):
                raise ValueError(f"assistant turn offsets at {relative}:{line_number} must be strictly increasing and within text")
            turn_offsets.append(offset)
            previous_offset = offset
        if turn_offsets and turn_offsets[-1] != len(text_value):
            raise ValueError(f"last assistant turn offset at {relative}:{line_number} must end the document")
        raw_turn_starts = record.get("assistant_turn_start_offsets", [])
        if not isinstance(raw_turn_starts, list):
            raise ValueError(f"assistant_turn_start_offsets at {relative}:{line_number} must be a list")
        turn_starts = []
        previous_end = 0
        if raw_turn_starts and len(raw_turn_starts) != len(turn_offsets):
            raise ValueError(f"assistant turn start/end offset counts differ at {relative}:{line_number}")
        for turn_index, start_offset in enumerate(raw_turn_starts):
            end_offset = turn_offsets[turn_index]
            if isinstance(start_offset, bool) or not isinstance(start_offset, int):
                raise ValueError(f"assistant turn start offsets at {relative}:{line_number} must be integers")
            if start_offset < previous_end or start_offset >= end_offset:
                raise ValueError(f"assistant turn start offsets at {relative}:{line_number} must be ordered before their end offsets")
            if not text_value.startswith("Assistant:", start_offset):
                raise ValueError(f"assistant turn start offset at {relative}:{line_number} must point to an Assistant header")
            turn_starts.append(start_offset)
            previous_end = end_offset
        context_items = []
        for item_index, item in enumerate(raw_context):
            if not isinstance(item, dict):
                raise ValueError(f"context item {item_index} at {relative}:{line_number} must be an object")
            try:
                context_item = CognitiveContextItem(
                    channel=item.get("channel"),
                    text=item.get("text"),
                    source_ref=item.get("source_ref"),
                    trust=item.get("trust", "untrusted"),
                )
                context_item.validate()
            except (TypeError, ValueError) as exc:
                raise ValueError(f"invalid context item {item_index} at {relative}:{line_number}") from exc
            context_items.append(context_item)
        documents.append(TextDocument(
            document_id.strip(), text_value, relative, tuple(context_items),
            tuple(turn_offsets), tuple(turn_starts),
        ))

    for path in files:
        relative = str(path.relative_to(root)) if root.is_dir() else path.name
        if path.suffix.lower() == ".jsonl":
            with path.open("r", encoding="utf-8") as stream:
                for line_number, line in enumerate(stream, start=1):
                    append_jsonl_record(line, relative, line_number)
        else:
            text_value = path.read_text(encoding="utf-8")
            if text_value.strip():
                documents.append(TextDocument(relative, text_value, relative))
    if not documents:
        raise ValueError("corpus contains no non-empty text documents")
    ids = [doc.document_id for doc in documents]
    if len(set(ids)) != len(ids):
        raise ValueError("corpus document IDs must be unique")
    return documents


def language_exposure_counts(documents: Iterable[TextDocument]) -> dict:
    """Count source-text Unicode characters and UTF-8 bytes by coarse language.

    CJK code points and ASCII letters are counted separately; punctuation,
    digits, whitespace, symbols, and other scripts remain in the other bucket.
    This describes source text, not block labels or sampled optimizer targets.
    """
    codepoints = {"zh": 0, "en": 0, "other": 0}
    utf8_bytes = {"zh": 0, "en": 0, "other": 0}
    for document in documents:
        if not isinstance(document.text, str):
            raise TypeError("document text must be a string")
        for char in document.text:
            codepoint = ord(char)
            if _is_cjk_ideograph(char):
                bucket = "zh"
            elif char.isascii() and char.isalpha():
                bucket = "en"
            else:
                bucket = "other"
            codepoints[bucket] += 1
            utf8_bytes[bucket] += len(char.encode("utf-8"))
    total_codepoints = sum(codepoints.values())
    total_bytes = sum(utf8_bytes.values())
    return {
        "classification": "unicode_cjk_vs_ascii_latin;all_else_other",
        "codepoints_by_language": codepoints,
        "utf8_bytes_by_language": utf8_bytes,
        "total_codepoints": total_codepoints,
        "total_utf8_bytes": total_bytes,
    }



def diagnose_near_duplicate_documents(
    documents: Sequence[TextDocument],
    *,
    similarity_threshold: float = 0.85,
    ngram_size: int = 3,
    max_candidate_pairs: int = 100_000,
) -> dict:
    """Report likely near-duplicate text pairs without changing corpus splits.

    Candidate pairs are generated through shared character n-grams, then ranked
    with exact Jaccard similarity. The explicit pair cap bounds worst-case work
    on repetitive corpora; a truncated report must never be interpreted as a
    complete scan. Whitespace is collapsed and case is folded, while punctuation
    and wording are preserved to avoid aggressive semantic merging.
    """
    if not isinstance(documents, Sequence):
        raise TypeError("documents must be a sequence")
    if len({item.document_id for item in documents}) != len(documents):
        raise ValueError("document IDs must be unique for near-duplicate diagnosis")
    if (
        isinstance(similarity_threshold, bool)
        or not isinstance(similarity_threshold, (int, float))
        or not math.isfinite(float(similarity_threshold))
        or not 0.0 < float(similarity_threshold) <= 1.0
    ):
        raise ValueError("similarity_threshold must be finite and in (0, 1]")
    ngram_size = _require_integer(ngram_size, "ngram_size", minimum=1)
    max_candidate_pairs = _require_integer(
        max_candidate_pairs, "max_candidate_pairs", minimum=1
    )

    normalized = []
    grams_by_index = []
    postings: dict[str, list[int]] = {}
    for index, document in enumerate(documents):
        if not isinstance(document, TextDocument):
            raise TypeError("documents must contain TextDocument records")
        if not isinstance(document.text, str):
            raise TypeError("document text must be a string")
        text = " ".join(document.text.split()).casefold()
        normalized.append(text)
        grams = (
            {text[offset:offset + ngram_size] for offset in range(len(text) - ngram_size + 1)}
            if len(text) >= ngram_size else ({text} if text else set())
        )
        grams_by_index.append(grams)
        for gram in sorted(grams):
            postings.setdefault(gram, []).append(index)

    candidate_pairs: set[tuple[int, int]] = set()
    truncated = False
    for gram in sorted(postings):
        members = postings[gram]
        for left_offset, left in enumerate(members):
            for right in members[left_offset + 1:]:
                pair = (left, right)
                if pair in candidate_pairs:
                    continue
                if len(candidate_pairs) >= max_candidate_pairs:
                    truncated = True
                    break
                candidate_pairs.add(pair)
            if truncated:
                break
        if truncated:
            break

    matches = []
    for left, right in sorted(candidate_pairs):
        left_text, right_text = normalized[left], normalized[right]
        if not left_text or not right_text or left_text == right_text:
            continue
        union = grams_by_index[left] | grams_by_index[right]
        if not union:
            continue
        similarity = len(grams_by_index[left] & grams_by_index[right]) / len(union)
        if similarity >= float(similarity_threshold):
            matches.append({
                "left_document_id": documents[left].document_id,
                "right_document_id": documents[right].document_id,
                "jaccard_similarity": round(similarity, 6),
                "method": f"character_{ngram_size}gram_jaccard",
            })

    matches.sort(key=lambda item: (
        -item["jaccard_similarity"],
        item["left_document_id"],
        item["right_document_id"],
    ))
    return {
        "schema": "adgi-near-duplicate-diagnostic-v1",
        "normalization": "collapse_whitespace_and_casefold",
        "similarity_threshold": float(similarity_threshold),
        "ngram_size": ngram_size,
        "candidate_pair_count": len(candidate_pairs),
        "match_count": len(matches),
        "truncated": truncated,
        "complete": not truncated,
        "matches": matches,
        "split_mutated": False,
    }


def split_text_documents(
    documents: Sequence[TextDocument],
    *,
    validation_fraction: float = 0.1,
    seed: int = 17,
) -> tuple[list[TextDocument], list[TextDocument]]:
    """Deterministic split that keeps normalized text/context-connected groups together."""
    seed = _require_integer(seed, "seed", minimum=0)
    if (
        isinstance(validation_fraction, bool)
        or not isinstance(validation_fraction, (int, float))
        or not math.isfinite(float(validation_fraction))
        or not 0.0 < validation_fraction < 1.0
    ):
        raise ValueError("validation_fraction must be finite and strictly between zero and one")
    if len(documents) < 2:
        raise ValueError("at least two documents are required for a train/validation split")
    if len({doc.document_id for doc in documents}) != len(documents):
        raise ValueError("document IDs must be unique before splitting")

    # A document must stay with exact normalized text duplicates and with
    # documents carrying the same complete cognitive-context bundle. Connected
    # components enforce both relations without merging the whole corpus merely
    # because many examples share one generic context item.
    parent = list(range(len(documents)))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(left: int, right: int) -> None:
        left_root, right_root = find(left), find(right)
        if left_root != right_root:
            parent[max(left_root, right_root)] = min(left_root, right_root)

    owner_by_key: dict[tuple[str, ...], int] = {}
    for index, document in enumerate(documents):
        normalized_text = " ".join(document.text.split()).casefold()
        keys = [("text", normalized_text)]
        if document.context:
            normalized_context = json.dumps(
                [
                    {
                        "channel": item.channel,
                        "text": " ".join(item.text.split()).casefold(),
                    }
                    for item in document.context
                ],
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            )
            keys.append(("context_bundle", normalized_context))
        for key in keys:
            owner = owner_by_key.setdefault(key, index)
            union(index, owner)

    components: dict[int, list[TextDocument]] = {}
    for index, document in enumerate(documents):
        components.setdefault(find(index), []).append(document)
    groups: dict[str, list[TextDocument]] = {}
    group_for_document: dict[str, str] = {}
    for component in components.values():
        group_id = document_ids_fingerprint(component)
        groups[group_id] = component
        for item in component:
            group_for_document[item.document_id] = group_id
    if len(groups) < 2:
        raise ValueError("at least two unique content groups are required for a train/validation split; text and context bundles are grouped together")

    ranked_group_ids = sorted(
        groups,
        key=lambda group_id: hashlib.sha256(f"{seed}\0{group_id}".encode("utf-8")).digest(),
    )
    validation_group_count = max(
        1, min(len(groups) - 1, round(len(groups) * validation_fraction))
    )
    validation_group_ids = set(ranked_group_ids[:validation_group_count])
    train = [doc for doc in documents if group_for_document[doc.document_id] not in validation_group_ids]
    validation = [doc for doc in documents if group_for_document[doc.document_id] in validation_group_ids]
    return train, validation


def document_ids_fingerprint(documents: Iterable[TextDocument]) -> str:
    """Hash a document-ID set with unambiguous length-prefixed framing."""
    digest = hashlib.sha256()
    ids = sorted(document.document_id for document in documents)
    digest.update(len(ids).to_bytes(8, "big"))
    for document_id in ids:
        encoded = document_id.encode("utf-8")
        digest.update(len(encoded).to_bytes(8, "big"))
        digest.update(encoded)
    return digest.hexdigest()


def ordered_document_ids_fingerprint(documents: Iterable[TextDocument]) -> str:
    """Hash document IDs in their actual sequence, preserving sampler index order."""
    digest = hashlib.sha256()
    ids = [document.document_id for document in documents]
    digest.update(len(ids).to_bytes(8, "big"))
    for document_id in ids:
        encoded = document_id.encode("utf-8")
        digest.update(len(encoded).to_bytes(8, "big"))
        digest.update(encoded)
    return digest.hexdigest()


def corpus_fingerprint(documents: Iterable[TextDocument]) -> str:
    """Hash canonical document records without delimiter ambiguity."""
    digest = hashlib.sha256()
    ordered = sorted(documents, key=lambda item: item.document_id)
    digest.update(len(ordered).to_bytes(8, "big"))
    for document in ordered:
        record = {
            "document_id": document.document_id,
            "source": document.source,
            "text": document.text,
            "context": [
                {
                    "channel": item.channel,
                    "text": item.text,
                    "source_ref": item.source_ref,
                    "trust": item.trust,
                }
                for item in document.context
            ],
        }
        # Preserve legacy fingerprints for documents without turn metadata.
        if document.assistant_turn_end_offsets:
            record["assistant_turn_end_offsets"] = list(document.assistant_turn_end_offsets)
        if document.assistant_turn_start_offsets:
            record["assistant_turn_start_offsets"] = list(document.assistant_turn_start_offsets)
        canonical = json.dumps(
            record, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
        digest.update(len(canonical).to_bytes(8, "big"))
        digest.update(canonical)
    return digest.hexdigest()


if torch is not None:
    class TokenBlockDataset(Dataset):
        """Overlapping token blocks; one-token overlap preserves boundary targets."""

        def __init__(
            self,
            documents: Sequence[TextDocument],
            *,
            tokenizer: ByteTokenizer,
            max_seq_len: int,
        ) -> None:
            max_seq_len = _require_integer(max_seq_len, "max_seq_len", minimum=2)
            self.blocks: list[list[int]] = []
            self.document_ids: list[str] = []
            self.language_labels: list[str] = []
            self.target_token_counts: list[int] = []
            for document in documents:
                # Classify each target block for mixed-language documents. A block
                # may begin/end inside a UTF-8 code point; replacement decoding in
                # _target_block_language preserves intact CJK/Latin evidence and
                # falls back to the document language only when evidence is absent.
                document_language = _language_bucket(document.text)
                token_ids = encode_text_document(document, tokenizer)
                start = 0
                while start < len(token_ids) - 1:
                    block = token_ids[start : start + max_seq_len]
                    if len(block) >= 2:
                        self.blocks.append(block)
                        self.document_ids.append(document.document_id)
                        self.language_labels.append(
                            _target_block_language(tokenizer, block[1:], document_language)
                        )
                        self.target_token_counts.append(len(block) - 1)
                    start += max_seq_len - 1
            if not self.blocks:
                raise ValueError("documents produced no next-token training blocks")

        def __len__(self) -> int:
            return len(self.blocks)

        def __getitem__(self, index: int):
            return torch.tensor(self.blocks[index], dtype=torch.long)


    _DIALOGUE_ROLE_HEADER_RE = re.compile(r"(?m)^(User|Assistant):[ \t]*(?:\r?\n)?")


    class TurnAnchoredDialogueDataset(Dataset):
        """Assistant-only targets with the current conversation prefix retained per chunk.

        Every answer chunk is trained with a bounded suffix of the conversation
        prefix plus recent answer history. Conditioning-only prefix labels are
        masked, so only assistant response tokens (including turn EOS) contribute
        to the language-model objective.
        """

        def __init__(
            self,
            documents: Sequence[TextDocument],
            *,
            tokenizer: ByteTokenizer,
            max_seq_len: int,
            question_context_tokens: int = 64,
            answer_history_tokens: int = 16,
            question_truncation_strategy: str = "suffix",
        ) -> None:
            max_seq_len = _require_integer(max_seq_len, "max_seq_len", minimum=2)
            question_context_tokens = _require_integer(
                question_context_tokens, "question_context_tokens", minimum=1
            )
            answer_history_tokens = _require_integer(
                answer_history_tokens, "answer_history_tokens", minimum=0
            )
            if question_context_tokens + answer_history_tokens >= max_seq_len:
                raise ValueError(
                    "question_context_tokens + answer_history_tokens must be smaller than max_seq_len"
                )
            if question_truncation_strategy not in ("suffix", "head_tail"):
                raise ValueError("question_truncation_strategy must be 'suffix' or 'head_tail'")
            self.blocks = []
            self.document_ids = []
            self.turn_indices = []
            self.language_labels = []
            self.target_token_counts = []
            self.question_context_token_counts = []
            self.answer_history_token_counts = []
            for document in documents:
                offsets = document.assistant_turn_end_offsets
                if not offsets:
                    raise ValueError(
                        f"turn-anchored dialogue data requires assistant turn offsets: {document.document_id}"
                    )
                document_language = _language_bucket(document.text)
                conversation_prefix_ids = [tokenizer.BOS]
                previous_end = 0
                for turn_index, turn_end in enumerate(offsets):
                    segment_text = document.text[previous_end:turn_end]
                    markers = list(_DIALOGUE_ROLE_HEADER_RE.finditer(segment_text))
                    if document.assistant_turn_start_offsets:
                        if len(document.assistant_turn_start_offsets) != len(offsets):
                            raise ValueError(
                                f"assistant turn start/end offset counts differ: {document.document_id}"
                            )
                        assistant_start = document.assistant_turn_start_offsets[turn_index] - previous_end
                        if assistant_start < 0 or assistant_start >= len(segment_text):
                            raise ValueError(
                                f"assistant turn start offset is outside its segment: {document.document_id}"
                            )
                        user_marker = next(
                            (marker for marker in markers
                             if marker.group(1) == "User" and marker.start() < assistant_start),
                            None,
                        )
                        assistant_marker = next(
                            (marker for marker in markers
                             if marker.group(1) == "Assistant" and marker.start() >= assistant_start),
                            None,
                        )
                    else:
                        user_marker = next(
                            (marker for marker in markers if marker.group(1) == "User"),
                            None,
                        )
                        assistant_marker = next(
                            (
                                marker for marker in markers
                                if marker.group(1) == "Assistant"
                                and user_marker is not None
                                and marker.start() > user_marker.start()
                            ),
                            None,
                        )
                    if user_marker is None or assistant_marker is None:
                        raise ValueError(
                            f"turn {turn_index} in {document.document_id} lacks a User/Assistant role pair"
                        )
                    # Keep the role-header/prompt and answer tokenization
                    # separate so a BPE merge cannot make a masked prompt token
                    # straddle the first supervised answer token.
                    prefix_segment_ids = tokenizer.encode(
                        segment_text[:assistant_marker.end()],
                        add_bos=False, add_eos=False,
                    )
                    answer_text = segment_text[assistant_marker.end():]
                    answer_separator = ""
                    if answer_text.startswith("\r\n"):
                        answer_separator, answer_text = "\r\n", answer_text[2:]
                    elif answer_text.startswith("\n"):
                        answer_separator, answer_text = "\n", answer_text[1:]
                    answer_ids = tokenizer.encode(
                        answer_text, add_bos=False, add_eos=False,
                    ) + [tokenizer.EOS]
                    if question_truncation_strategy == "head_tail" and len(prefix_segment_ids) > question_context_tokens:
                        # Preserve the beginning (including the User role marker) and
                        # ending of a long current question, with an explicit gap marker.
                        truncation_marker = tokenizer.encode(
                            "\n[...question truncated...]\n",
                            add_bos=False, add_eos=False,
                        )
                        if len(truncation_marker) + 2 > question_context_tokens:
                            raise ValueError("question context budget is too small for head-tail marker")
                        remaining = question_context_tokens - len(truncation_marker)
                        head_count = (remaining + 1) // 2
                        tail_count = remaining - head_count
                        question_context = (
                            prefix_segment_ids[:head_count]
                            + truncation_marker
                            + (prefix_segment_ids[-tail_count:] if tail_count else [])
                        )
                    else:
                        prefix_ids = conversation_prefix_ids + prefix_segment_ids
                        if len(prefix_ids) > question_context_tokens:
                            question_context = prefix_ids[-question_context_tokens:]
                        else:
                            question_context = list(prefix_ids)
                    if not question_context:
                        question_context = [tokenizer.BOS]

                    answer_start = 0
                    while answer_start < len(answer_ids):
                        history_start = max(0, answer_start - answer_history_tokens)
                        answer_history = answer_ids[history_start:answer_start]
                        context_ids = question_context + answer_history
                        target_capacity = max_seq_len - len(context_ids)
                        if target_capacity <= 0:
                            raise RuntimeError("turn-anchored context leaves no room for answer targets")
                        target_ids = answer_ids[answer_start:answer_start + target_capacity]
                        input_ids = context_ids + target_ids
                        labels = ([-100] * len(context_ids)) + target_ids
                        if len(input_ids) < 2 or not any(value != -100 for value in labels[1:]):
                            raise RuntimeError("turn-anchored sample contains no next-token targets")
                        self.blocks.append((input_ids, labels))
                        self.document_ids.append(document.document_id)
                        self.turn_indices.append(turn_index)
                        self.language_labels.append(
                            _target_block_language(tokenizer, target_ids, document_language)
                        )
                        self.target_token_counts.append(len(target_ids))
                        self.question_context_token_counts.append(len(question_context))
                        self.answer_history_token_counts.append(len(answer_history))
                        answer_start += len(target_ids)

                    conversation_prefix_ids.extend(prefix_segment_ids)
                    if answer_separator:
                        conversation_prefix_ids.extend(tokenizer.encode(
                            answer_separator, add_bos=False, add_eos=False,
                        ))
                    conversation_prefix_ids.extend(answer_ids[:-1])
                    conversation_prefix_ids.append(tokenizer.EOS)
                    previous_end = turn_end

            if not self.blocks:
                raise ValueError("documents produced no turn-anchored dialogue training blocks")

        def __len__(self) -> int:
            return len(self.blocks)

        def __getitem__(self, index: int):
            input_ids, labels = self.blocks[index]
            return {
                "input_ids": torch.tensor(input_ids, dtype=torch.long),
                "labels": torch.tensor(labels, dtype=torch.long),
            }


    class TokenBalancedLanguageSampler(Sampler):
        """Cover every block, then replay the minority language to realized token parity.

        A deterministic epoch plan is previewed from a cloned RNG so __len__ is exact.
        Iteration commits the preview RNG state, keeping epoch-boundary resume exact.
        """

        def __init__(self, dataset, *, generator, num_samples=None):
            if not isinstance(generator, torch.Generator) or generator.device.type != "cpu":
                raise ValueError("language sampler requires an explicit CPU torch.Generator")
            labels = getattr(dataset, "language_labels", None)
            target_counts = getattr(dataset, "target_token_counts", None)
            if (
                not isinstance(labels, list)
                or not isinstance(target_counts, list)
                or len(labels) != len(dataset)
                or len(target_counts) != len(dataset)
                or not labels
            ):
                raise ValueError("dataset must expose one language label and target-token count per block")
            if any(label not in ("zh", "en", "other") for label in labels):
                raise ValueError("dataset contains an unsupported language bucket")
            if any(isinstance(count, bool) or not isinstance(count, int) or count <= 0 for count in target_counts):
                raise ValueError("each block must have a positive integer target-token count")
            totals = {}
            blocks = {}
            indices_by_language = {}
            for index, (label, count) in enumerate(zip(labels, target_counts)):
                totals[label] = totals.get(label, 0) + count
                blocks[label] = blocks.get(label, 0) + 1
                indices_by_language.setdefault(label, []).append(index)
            if totals.get("zh", 0) <= 0 or totals.get("en", 0) <= 0:
                raise ValueError(
                    "token_balanced sampling requires both zh and en target tokens; "
                    "use language_sampling='none' for a monolingual corpus"
                )
            if num_samples is not None:
                if isinstance(num_samples, bool) or not isinstance(num_samples, int) or num_samples <= 0:
                    raise ValueError("num_samples must be a positive integer")
            self.weights = torch.tensor([
                (totals["zh"] + totals["en"]) / (2.0 * totals[label])
                if label in ("zh", "en") else 1.0
                for label in labels
            ], dtype=torch.double)
            self.generator = generator
            self.num_samples = num_samples
            self._coverage_mode = num_samples is None
            self._labels = labels
            self._target_counts = target_counts
            self._dataset_blocks = blocks
            self._dataset_tokens = totals
            self._indices_by_language = indices_by_language
            self._sampled_blocks = {}
            self._sampled_tokens = {}
            self._sampled_unique_counts = {}
            self._sampled_seen = bytearray(len(labels))
            self._cached_plan = None
            self._cached_post_state = None

        def _preview_plan(self):
            preview = torch.Generator(device="cpu")
            preview.set_state(self.generator.get_state().clone())
            if self._coverage_mode:
                indices = torch.randperm(len(self._labels), generator=preview).tolist()
                sampled_tokens = {}
                for index in indices:
                    label = self._labels[index]
                    sampled_tokens[label] = sampled_tokens.get(label, 0) + self._target_counts[index]
                lower = min(("zh", "en"), key=lambda key: self._dataset_tokens[key])
                higher = "en" if lower == "zh" else "zh"
                lower_indices = self._indices_by_language[lower]
                while sampled_tokens.get(lower, 0) < self._dataset_tokens[higher]:
                    offset = int(torch.randint(len(lower_indices), (1,), generator=preview).item())
                    index = lower_indices[offset]
                    indices.append(index)
                    sampled_tokens[lower] = sampled_tokens.get(lower, 0) + self._target_counts[index]
                order = torch.randperm(len(indices), generator=preview).tolist()
                indices = [indices[offset] for offset in order]
            else:
                indices = torch.multinomial(
                    self.weights, self.num_samples, replacement=True, generator=preview
                ).tolist()
            return indices, preview.get_state().clone()

        def _ensure_plan(self):
            if self._cached_plan is None:
                self._cached_plan, self._cached_post_state = self._preview_plan()

        def __len__(self):
            self._ensure_plan()
            return len(self._cached_plan)

        def __iter__(self):
            self._ensure_plan()
            indices = self._cached_plan
            post_state = self._cached_post_state
            self.generator.set_state(post_state)
            self._cached_plan = None
            self._cached_post_state = None
            self._sampled_blocks = {}
            self._sampled_tokens = {}
            self._sampled_seen = bytearray(len(self._labels))
            self._sampled_unique_counts = {}
            for index in indices:
                label = self._labels[index]
                self._sampled_blocks[label] = self._sampled_blocks.get(label, 0) + 1
                self._sampled_tokens[label] = self._sampled_tokens.get(label, 0) + self._target_counts[index]
                if not self._sampled_seen[index]:
                    self._sampled_seen[index] = 1
                    self._sampled_unique_counts[label] = self._sampled_unique_counts.get(label, 0) + 1
                yield index

        def epoch_stats(self):
            zh_tokens = self._sampled_tokens.get("zh", 0)
            en_tokens = self._sampled_tokens.get("en", 0)
            balance_ratio = min(zh_tokens, en_tokens) / max(zh_tokens, en_tokens) if zh_tokens and en_tokens else None
            return {
                "sampler": "token_balanced",
                "sampling_mode": "full_coverage_with_realized_minority_token_replay" if self._coverage_mode else "fixed_size_weighted_with_replacement",
                "language_label_granularity": "target_block_majority_with_document_fallback",
                "samples_drawn": sum(self._sampled_blocks.values()),
                "dataset_block_count_by_language": dict(sorted(self._dataset_blocks.items())),
                "dataset_target_tokens_by_language": dict(sorted(self._dataset_tokens.items())),
                "sampled_block_count_by_language": dict(sorted(self._sampled_blocks.items())),
                "sampled_unique_block_count_by_language": dict(sorted(self._sampled_unique_counts.items())),
                "sampled_target_tokens_by_language": dict(sorted(self._sampled_tokens.items())),
                "zh_en_target_token_balance_ratio": balance_ratio,
                "expected_zh_en_target_token_balance": True,
            }

    def collate_token_blocks(blocks, *, pad_token_id: int = ByteTokenizer.PAD):
        """Right-pad variable blocks; padded positions are excluded from loss and attention."""
        if not blocks:
            raise ValueError("cannot collate an empty batch")
        if any(not isinstance(block, torch.Tensor) or block.ndim != 1 or block.numel() < 2 for block in blocks):
            raise TypeError("each token block must be a one-dimensional tensor with at least two tokens")
        width = max(int(block.numel()) for block in blocks)
        input_ids = torch.full((len(blocks), width), pad_token_id, dtype=torch.long)
        labels = torch.full((len(blocks), width), -100, dtype=torch.long)
        attention_mask = torch.zeros((len(blocks), width), dtype=torch.long)
        for row, block in enumerate(blocks):
            length = int(block.numel())
            input_ids[row, :length] = block
            labels[row, :length] = block
            attention_mask[row, :length] = 1
        return {"input_ids": input_ids, "labels": labels, "attention_mask": attention_mask}



    def collate_turn_anchored_blocks(samples, *, pad_token_id: int = ByteTokenizer.PAD):
        """Pad turn-anchored samples while preserving masked conditioning labels."""
        if not samples:
            raise ValueError("cannot collate an empty turn-anchored batch")
        for sample in samples:
            if not isinstance(sample, dict) or set(sample) != {"input_ids", "labels"}:
                raise TypeError("each turn-anchored sample must contain input_ids and labels")
            input_ids, labels = sample["input_ids"], sample["labels"]
            if (
                not isinstance(input_ids, torch.Tensor)
                or not isinstance(labels, torch.Tensor)
                or input_ids.ndim != 1
                or labels.ndim != 1
                or input_ids.numel() < 2
                or labels.shape != input_ids.shape
            ):
                raise TypeError("turn-anchored input_ids and labels must be matching one-dimensional tensors")
            if not torch.any(labels[1:] != -100):
                raise ValueError("each turn-anchored sample must contain at least one next-token target")
        width = max(int(sample["input_ids"].numel()) for sample in samples)
        input_ids = torch.full((len(samples), width), pad_token_id, dtype=torch.long)
        labels = torch.full((len(samples), width), -100, dtype=torch.long)
        attention_mask = torch.zeros((len(samples), width), dtype=torch.long)
        for row, sample in enumerate(samples):
            length = int(sample["input_ids"].numel())
            input_ids[row, :length] = sample["input_ids"]
            labels[row, :length] = sample["labels"]
            attention_mask[row, :length] = 1
        return {
            "input_ids": input_ids,
            "labels": labels,
            "attention_mask": attention_mask,
        }


    class CognitiveTokenBlockDataset(Dataset):
        """Text blocks paired with a bounded, provenance-labelled cognitive prefix."""

        def __init__(self, documents, *, tokenizer, max_seq_len, max_context_tokens):
            max_seq_len = _require_integer(max_seq_len, "max_seq_len", minimum=2)
            max_context_tokens = _require_integer(max_context_tokens, "max_context_tokens", minimum=1)
            self.blocks = []
            self.contexts = []
            self.document_ids = []
            self.language_labels = []
            self.target_token_counts = []
            for document in documents:
                document_language = _language_bucket(document.text)
                encoded_context = encode_cognitive_context(document.context, tokenizer)
                context_ids = []
                context_types = []
                # Keep each typed/provenance-labelled record whole. Slicing the
                # concatenated stream can cut a channel/trust marker or text span.
                for record in encoded_context["provenance"]:
                    start = record["token_start"]
                    end = record["token_end"]
                    record_length = end - start
                    if len(context_ids) + record_length > max_context_tokens:
                        continue
                    context_ids.extend(encoded_context["input_ids"][start:end])
                    context_types.extend(encoded_context["type_ids"][start:end])
                token_ids = encode_text_document(document, tokenizer)
                start = 0
                while start < len(token_ids) - 1:
                    block = token_ids[start:start + max_seq_len]
                    if len(block) >= 2:
                        self.blocks.append(block)
                        self.contexts.append((context_ids, context_types))
                        self.document_ids.append(document.document_id)
                        self.language_labels.append(
                            _target_block_language(tokenizer, block[1:], document_language)
                        )
                        # The first text token is the causal prefix for this block.
                        # The context prefix conditions it but must not predict it;
                        # this also keeps the one-token block overlap context-only.
                        self.target_token_counts.append(len(block) - 1)
                    start += max_seq_len - 1
            if not self.blocks:
                raise ValueError("documents produced no next-token training blocks")

        def __len__(self):
            return len(self.blocks)

        def __getitem__(self, index):
            text_ids = torch.tensor(self.blocks[index], dtype=torch.long)
            context_ids, context_types = self.contexts[index]
            return {
                "input_ids": text_ids,
                "context_input_ids": torch.tensor(context_ids, dtype=torch.long),
                "context_type_ids": torch.tensor(context_types, dtype=torch.long),
            }


    def collate_cognitive_token_blocks(samples, *, pad_token_id=ByteTokenizer.PAD):
        """Pad text and cognitive prefixes independently; mask all padded context keys."""
        if not samples:
            raise ValueError("cannot collate an empty batch")
        text_width = max(int(item["input_ids"].numel()) for item in samples)
        context_width = max(1, max(int(item["context_input_ids"].numel()) for item in samples))
        batch_size = len(samples)
        input_ids = torch.full((batch_size, text_width), pad_token_id, dtype=torch.long)
        labels = torch.full((batch_size, text_width), -100, dtype=torch.long)
        attention_mask = torch.zeros((batch_size, text_width), dtype=torch.long)
        context_ids = torch.full((batch_size, context_width), pad_token_id, dtype=torch.long)
        context_types = torch.zeros((batch_size, context_width), dtype=torch.long)
        context_mask = torch.zeros((batch_size, context_width), dtype=torch.long)
        for row, sample in enumerate(samples):
            text = sample["input_ids"]
            text_length = int(text.numel())
            input_ids[row, :text_length] = text
            labels[row, :text_length] = text
            labels[row, 0] = -100
            attention_mask[row, :text_length] = 1
            ctx = sample["context_input_ids"]
            typ = sample["context_type_ids"]
            ctx_length = int(ctx.numel())
            if typ.shape != ctx.shape:
                raise ValueError("context token and type arrays must have matching shapes")
            if ctx_length:
                context_ids[row, :ctx_length] = ctx
                context_types[row, :ctx_length] = typ
                context_mask[row, :ctx_length] = 1
        return {
            "input_ids": input_ids,
            "labels": labels,
            "attention_mask": attention_mask,
            "context_input_ids": context_ids,
            "context_type_ids": context_types,
            "context_attention_mask": context_mask,
        }

    class StatefulDataLoaderSource:
        """Epoch-boundary resumable DataLoader with an independent clone factory.

        The loader's CPU generator state is captured only after a complete epoch.
        Mid-epoch snapshots are rejected deliberately: DataLoader worker/prefetch
        replay is not claimed by this provider.
        """

        def __init__(
            self,
            loader,
            *,
            loader_factory,
            source_fingerprint: str,
            sampler_fingerprint: str,
        ):
            if not callable(loader_factory):
                raise TypeError("loader_factory must be callable")
            if not isinstance(source_fingerprint, str) or not source_fingerprint:
                raise ValueError("source_fingerprint must be non-empty")
            if not isinstance(sampler_fingerprint, str) or not sampler_fingerprint:
                raise ValueError("sampler_fingerprint must be non-empty")
            if not isinstance(getattr(loader, "generator", None), torch.Generator):
                raise TypeError("stateful DataLoader requires an explicit torch.Generator")
            self._loader = loader
            self._loader_factory = loader_factory
            self.source_fingerprint = source_fingerprint
            self.sampler_fingerprint = sampler_fingerprint
            self.epoch = 0
            self.cursor = 0
            self._active_iterator = False
            self._lock = threading.RLock()

        def iter_batches(self):
            """Return a fresh iterator; cursor advances as batches are consumed."""
            with self._lock:
                if self._active_iterator:
                    raise RuntimeError("a DataLoader epoch iterator is already active")
                if self.cursor != 0:
                    raise RuntimeError(
                        "cannot restart an incomplete DataLoader epoch; discard this provider"
                    )
                self._active_iterator = True
            completed = False
            try:
                for batch in self._loader:
                    with self._lock:
                        self.cursor += 1
                    yield batch
                completed = True
            finally:
                with self._lock:
                    self._active_iterator = False
                    if completed:
                        self.epoch += 1
                        self.cursor = 0

        def epoch_stats(self):
            """Return realized sampler exposure for the last completed epoch."""
            sampler = getattr(self._loader, "sampler", None)
            getter = getattr(sampler, "epoch_stats", None)
            return getter() if callable(getter) else None

        def state_dict(self):
            """Capture only a completed epoch boundary, including shuffle RNG."""
            with self._lock:
                if self._active_iterator or self.cursor != 0:
                    raise RuntimeError(
                        "stateful DataLoader snapshots are supported only at epoch boundaries"
                    )
                return {
                    "schema": "adgi-data-source-state-v1",
                    "source_fingerprint": self.source_fingerprint,
                    "sampler_fingerprint": self.sampler_fingerprint,
                    "epoch": self.epoch,
                    "cursor": 0,
                    "loader_generator_state": self._loader.generator.get_state().clone(),
                }

        def validate_state_dict(self, state):
            if not isinstance(state, dict):
                raise TypeError("DataLoader state must be a mapping")
            if state.get("schema") != "adgi-data-source-state-v1":
                raise ValueError("unsupported DataLoader state schema")
            if state.get("source_fingerprint") != self.source_fingerprint:
                raise ValueError("DataLoader source fingerprint mismatch")
            if state.get("sampler_fingerprint") != self.sampler_fingerprint:
                raise ValueError("DataLoader sampler fingerprint mismatch")
            for key in ("epoch", "cursor"):
                value = state.get(key)
                if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                    raise ValueError(f"DataLoader {key} must be a non-negative integer")
            if state["cursor"] != 0:
                raise ValueError("DataLoader restore supports epoch-boundary cursor zero only")
            generator_state = state.get("loader_generator_state")
            if (
                not isinstance(generator_state, torch.Tensor)
                or generator_state.dtype != torch.uint8
                or generator_state.ndim != 1
            ):
                raise TypeError("loader_generator_state must be a one-dimensional uint8 tensor")
            # Validate the state on a detached temporary generator before touching
            # the candidate loader's live generator.
            probe = torch.Generator(device="cpu")
            probe.set_state(generator_state.detach().cpu())
            return True

        def load_state_dict(self, state):
            self.validate_state_dict(state)
            with self._lock:
                if self._active_iterator:
                    raise RuntimeError("cannot restore DataLoader state during an active epoch")
                self._loader.generator.set_state(
                    state["loader_generator_state"].detach().cpu()
                )
                self.epoch = state["epoch"]
                self.cursor = state["cursor"]

        def clone_for_restore(self):
            with self._lock:
                if self._active_iterator or self.cursor != 0:
                    raise RuntimeError("cannot clone a DataLoader provider away from an epoch boundary")
            loader = self._loader_factory()
            if loader is self._loader:
                raise ValueError("loader_factory must return an independent DataLoader")
            return StatefulDataLoaderSource(
                loader,
                loader_factory=self._loader_factory,
                source_fingerprint=self.source_fingerprint,
                sampler_fingerprint=self.sampler_fingerprint,
            )


    def build_text_dataloaders(
        source: str | Path,
        *,
        batch_size: int,
        max_seq_len: int,
        validation_fraction: float = 0.1,
        seed: int = 17,
        tokenizer: ByteTokenizer | None = None,
        include_cognitive_context: bool = False,
        max_context_tokens: int = 0,
        language_sampling: str = "none",
        dialogue_windowing: str = "sequential",
        question_context_tokens: int = 64,
        answer_history_tokens: int = 16,
        question_truncation_strategy: str = "suffix",
    ):
        """Create reproducible train/validation loaders and a non-content manifest."""
        _require_torch()
        batch_size = _require_integer(batch_size, "batch_size", minimum=1)
        max_seq_len = _require_integer(max_seq_len, "max_seq_len", minimum=2)
        seed = _require_integer(seed, "seed", minimum=0)
        max_context_tokens = _require_integer(max_context_tokens, "max_context_tokens", minimum=0)
        question_context_tokens = _require_integer(
            question_context_tokens, "question_context_tokens", minimum=1
        )
        answer_history_tokens = _require_integer(
            answer_history_tokens, "answer_history_tokens", minimum=0
        )
        if not isinstance(include_cognitive_context, bool):
            raise TypeError("include_cognitive_context must be bool")
        if not isinstance(dialogue_windowing, str) or dialogue_windowing not in ("sequential", "turn_anchored"):
            raise ValueError("dialogue_windowing must be 'sequential' or 'turn_anchored'")
        if question_truncation_strategy not in ("suffix", "head_tail"):
            raise ValueError("question_truncation_strategy must be 'suffix' or 'head_tail'")
        if dialogue_windowing != "turn_anchored" and question_truncation_strategy != "suffix":
            raise ValueError("question truncation strategy applies only to turn-anchored dialogue windowing")
        if dialogue_windowing == "turn_anchored" and question_context_tokens + answer_history_tokens >= max_seq_len:
            raise ValueError("question and answer history budgets must leave at least one target position")
        if dialogue_windowing == "turn_anchored" and include_cognitive_context:
            raise ValueError("turn_anchored dialogue windowing does not yet support cognitive context")
        if (
            isinstance(validation_fraction, bool)
            or not isinstance(validation_fraction, (int, float))
            or not math.isfinite(float(validation_fraction))
            or not 0.0 < validation_fraction < 1.0
        ):
            raise ValueError("validation_fraction must be finite and between zero and one")
        if not isinstance(language_sampling, str) or language_sampling not in ("none", "token_balanced"):
            raise ValueError("language_sampling must be 'none' or 'token_balanced'")
        documents = load_text_documents(source)
        train_docs, validation_docs = split_text_documents(
            documents, validation_fraction=validation_fraction, seed=seed
        )
        tokenizer = tokenizer or ByteTokenizer()
        if dialogue_windowing == "turn_anchored":
            train_dataset = TurnAnchoredDialogueDataset(
                train_docs, tokenizer=tokenizer, max_seq_len=max_seq_len,
                question_context_tokens=question_context_tokens,
                answer_history_tokens=answer_history_tokens,
                question_truncation_strategy=question_truncation_strategy,
            )
            validation_dataset = TurnAnchoredDialogueDataset(
                validation_docs, tokenizer=tokenizer, max_seq_len=max_seq_len,
                question_context_tokens=question_context_tokens,
                answer_history_tokens=answer_history_tokens,
                question_truncation_strategy=question_truncation_strategy,
            )
            collator = collate_turn_anchored_blocks
        elif include_cognitive_context:
            train_dataset = CognitiveTokenBlockDataset(
                train_docs, tokenizer=tokenizer, max_seq_len=max_seq_len,
                max_context_tokens=max_context_tokens,
            )
            validation_dataset = CognitiveTokenBlockDataset(
                validation_docs, tokenizer=tokenizer, max_seq_len=max_seq_len,
                max_context_tokens=max_context_tokens,
            )
            collator = collate_cognitive_token_blocks
        else:
            train_dataset = TokenBlockDataset(train_docs, tokenizer=tokenizer, max_seq_len=max_seq_len)
            validation_dataset = TokenBlockDataset(
                validation_docs, tokenizer=tokenizer, max_seq_len=max_seq_len
            )
            collator = collate_token_blocks
        tokenizer_metadata_reader = getattr(tokenizer, "to_metadata", None)
        tokenizer_contract = (
            tokenizer_metadata_reader()
            if callable(tokenizer_metadata_reader)
            else {
                "tokenizer": getattr(tokenizer, "tokenizer_id", type(tokenizer).__qualname__),
                "vocab_size": tokenizer.vocab_size,
            }
        )
        if not isinstance(tokenizer_contract, dict):
            raise TypeError("tokenizer.to_metadata() must return a dictionary")
        tokenizer_contract_bytes = json.dumps(
            tokenizer_contract, sort_keys=True, ensure_ascii=False,
            separators=(",", ":"), allow_nan=False,
        ).encode("utf-8")
        tokenizer_fingerprint = hashlib.sha256(tokenizer_contract_bytes).hexdigest()
        generator = torch.Generator()
        generator.manual_seed(seed)
        train_sampler = (
            TokenBalancedLanguageSampler(train_dataset, generator=generator)
            if language_sampling == "token_balanced" else None
        )
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=train_sampler is None,
            sampler=train_sampler,
            generator=generator,
            collate_fn=collator,
            num_workers=0,
        )
        validation_loader = DataLoader(
            validation_dataset,
            batch_size=batch_size,
            shuffle=False,
            collate_fn=collator,
            num_workers=0,
        )
        manifest = {
            "schema": "adgi-text-corpus-manifest-v2",
            "corpus_fingerprint_schema": CORPUS_FINGERPRINT_SCHEMA,
            "corpus_fingerprint": corpus_fingerprint(documents),
            "split_algorithm": TEXT_SPLIT_ALGORITHM,
            "train_document_ids_sha256": document_ids_fingerprint(train_docs),
            "validation_document_ids_sha256": document_ids_fingerprint(validation_docs),
            "train_document_order_sha256": ordered_document_ids_fingerprint(train_docs),
            "validation_document_order_sha256": ordered_document_ids_fingerprint(validation_docs),
            "document_count": len(documents),
            "train_document_count": len(train_docs),
            "validation_document_count": len(validation_docs),
            "train_block_count": len(train_dataset),
            "validation_block_count": len(validation_dataset),
            "tokenizer": getattr(tokenizer, "tokenizer_id", "byte-utf8-v1"),
            "tokenizer_fingerprint": tokenizer_fingerprint,
            "vocab_size": tokenizer.vocab_size,
            "max_seq_len": max_seq_len,
            "seed": seed,
            "validation_fraction": validation_fraction,
            "cognitive_context_enabled": include_cognitive_context,
            "max_context_tokens": max_context_tokens if include_cognitive_context else 0,
            "context_document_count": sum(bool(doc.context) for doc in documents),
            "context_item_count": sum(len(doc.context) for doc in documents),
            "context_channels": sorted({item.channel for doc in documents for item in doc.context}),
            "language_sampling": language_sampling,
            "dialogue_windowing": dialogue_windowing,
            "loss_target_policy": (
                "assistant_response_tokens_and_turn_eos_only"
                if dialogue_windowing == "turn_anchored" else "all_next_tokens"
            ),
            "question_context_tokens": question_context_tokens if dialogue_windowing == "turn_anchored" else None,
            "answer_history_tokens": answer_history_tokens if dialogue_windowing == "turn_anchored" else None,
            "question_truncation_strategy": question_truncation_strategy if dialogue_windowing == "turn_anchored" else None,
            "language_label_granularity": (
                "assistant_target_chunk_majority"
                if dialogue_windowing == "turn_anchored"
                else "target_block_majority_with_document_fallback"
            ),
            "source_text_exposure": {
                "train": language_exposure_counts(train_docs),
                "validation": language_exposure_counts(validation_docs),
            },
            "train_block_count_by_language": dict(sorted({
                label: train_dataset.language_labels.count(label)
                for label in set(train_dataset.language_labels)
            }.items())),
            "train_target_tokens_by_language": dict(sorted({
                label: sum(
                    count for bucket, count in zip(
                        train_dataset.language_labels, train_dataset.target_token_counts
                    ) if bucket == label
                )
                for label in set(train_dataset.language_labels)
            }.items())),
            "validation_block_count_by_language": dict(sorted({
                label: validation_dataset.language_labels.count(label)
                for label in set(validation_dataset.language_labels)
            }.items())),
        }
        return train_loader, validation_loader, manifest

    def build_stateful_text_dataloaders(
        source: str | Path,
        *,
        batch_size: int,
        max_seq_len: int,
        validation_fraction: float = 0.1,
        seed: int = 17,
        tokenizer: ByteTokenizer | None = None,
        include_cognitive_context: bool = False,
        max_context_tokens: int = 0,
        language_sampling: str = "none",
        dialogue_windowing: str = "sequential",
        question_context_tokens: int = 64,
        answer_history_tokens: int = 16,
        question_truncation_strategy: str = "suffix",
    ):
        """Build train/validation loaders with an epoch-boundary resumable train source."""
        _require_torch()
        options = {
            "batch_size": batch_size,
            "max_seq_len": max_seq_len,
            "validation_fraction": validation_fraction,
            "seed": seed,
            "tokenizer": tokenizer,
            "include_cognitive_context": include_cognitive_context,
            "max_context_tokens": max_context_tokens,
            "language_sampling": language_sampling,
            "dialogue_windowing": dialogue_windowing,
            "question_context_tokens": question_context_tokens,
            "answer_history_tokens": answer_history_tokens,
            "question_truncation_strategy": question_truncation_strategy,
        }
        train_loader, validation_loader, manifest = build_text_dataloaders(
            source, **options
        )
        canonical = json.dumps(
            manifest, sort_keys=True, ensure_ascii=False, separators=(",", ":")
        ).encode("utf-8")
        source_fingerprint = hashlib.sha256(canonical).hexdigest()
        sampler_contract = {
            "schema": "adgi-stateful-loader-sampler-v1",
            "sampler": (
                "adgi.TokenBalancedLanguageSampler.realized_token_replay_v3"
                if language_sampling == "token_balanced"
                else "torch.utils.data.RandomSampler"
            ),
            "language_sampling": language_sampling,
            "language_label_granularity": manifest["language_label_granularity"],
            "train_block_count_by_language": manifest["train_block_count_by_language"],
            "train_target_tokens_by_language": manifest["train_target_tokens_by_language"],
            "weight_formula": (
                "full_coverage_then_replay_minority_blocks_until_realized_target_tokens_reach_majority_total;other_once"
                if language_sampling == "token_balanced" else "uniform_without_replacement"
            ),
            "batch_size": batch_size,
            "shuffle": language_sampling == "none",
            "drop_last": False,
            "num_workers": 0,
            "seed": seed,
            "generator": "torch-cpu-generator-v1",
            "torch_version": torch.__version__,
        }
        sampler_fingerprint = hashlib.sha256(
            json.dumps(
                sampler_contract, sort_keys=True, separators=(",", ":")
            ).encode("utf-8")
        ).hexdigest()

        def loader_factory():
            # The token-block dataset is immutable after construction. A restore
            # candidate needs a fresh DataLoader/generator/sampler, not a second
            # full corpus read and a second materialized copy of every token block.
            generator = torch.Generator(device="cpu")
            generator.manual_seed(seed)
            sampler = (
                TokenBalancedLanguageSampler(
                    train_loader.dataset, generator=generator
                )
                if language_sampling == "token_balanced" else None
            )
            return DataLoader(
                train_loader.dataset,
                batch_size=batch_size,
                shuffle=sampler is None,
                sampler=sampler,
                generator=generator,
                collate_fn=train_loader.collate_fn,
                num_workers=0,
            )

        train_source = StatefulDataLoaderSource(
            train_loader,
            loader_factory=loader_factory,
            source_fingerprint=source_fingerprint,
            sampler_fingerprint=sampler_fingerprint,
        )
        return train_source, validation_loader, manifest


    def build_knowledge_candidate_dataloaders(
        atoms, *, batch_size: int, max_seq_len: int,
        authorize_training: bool = False, validation_fraction: float = 0.1,
        test_fraction: float = 0.1, seed: int = 17,
        tokenizer: ByteTokenizer | None = None,
        include_cognitive_context: bool = False, max_context_tokens: int = 0,
    ):
        """Create train/validation/sealed-test loaders from reviewed knowledge atoms.

        This feeds the existing Native Transformer data/training path; it does not
        update weights. Explicit caller authorization, policy eligibility and
        source-license evidence are all required.
        """
        _require_torch()
        from .knowledge_assimilation import KnowledgeAtom, KnowledgeDestination, route_knowledge_atom, POLICY_VERSION
        if authorize_training is not True:
            raise PermissionError("explicit authorize_training=True is required")
        batch_size = _require_integer(batch_size, "batch_size", minimum=1)
        max_seq_len = _require_integer(max_seq_len, "max_seq_len", minimum=2)
        seed = _require_integer(seed, "seed", minimum=0)
        max_context_tokens = _require_integer(max_context_tokens, "max_context_tokens", minimum=0)
        if not isinstance(include_cognitive_context, bool):
            raise TypeError("include_cognitive_context must be bool")
        fractions = (validation_fraction, test_fraction)
        if any(
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(float(value))
            for value in fractions
        ) or not 0 < validation_fraction < 1 or not 0 < test_fraction < 1 or validation_fraction + test_fraction >= 1:
            raise ValueError("validation/test fractions must be finite, positive and sum to less than one")
        if include_cognitive_context and max_context_tokens <= 0:
            raise ValueError("max_context_tokens must be positive when context is enabled")
        accepted, seen = [], set()
        for atom in atoms:
            if not isinstance(atom, KnowledgeAtom):
                raise TypeError("atoms must contain KnowledgeAtom records")
            atom.validate()
            if atom.atom_id in seen:
                raise ValueError(f"duplicate atom_id: {atom.atom_id}")
            seen.add(atom.atom_id)
            decision = route_knowledge_atom(atom)
            if decision.destination != KnowledgeDestination.PARAMETER_CANDIDATE.value:
                raise ValueError(f"atom {atom.atom_id} is not a parameter candidate")
            if atom.license_status == "unknown" or not atom.license_ref:
                raise PermissionError(f"atom {atom.atom_id} lacks explicit source-license evidence")
            accepted.append(atom)
        if len(accepted) < 3:
            raise ValueError("at least three approved atoms are required")
        # Union records sharing a split family OR normalized exact content.
        parent = list(range(len(accepted)))
        def find(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i
        def union(a, b):
            a, b = find(a), find(b)
            if a != b:
                parent[b] = a
        owners = {}
        for i, atom in enumerate(accepted):
            norm = " ".join(atom.content.split()).casefold()
            keys = ("family:" + (atom.split_family_id or atom.atom_id),
                    "content:" + hashlib.sha256(norm.encode("utf-8")).hexdigest())
            for key in keys:
                if key in owners:
                    union(i, owners[key])
                else:
                    owners[key] = i
        groups = {}
        for i, atom in enumerate(accepted):
            groups.setdefault(find(i), []).append(atom)
        if len(groups) < 3:
            raise ValueError("at least three independent split groups are required")
        ranked = sorted(groups.values(), key=lambda g: hashlib.sha256(
            f"{seed}\0{min(a.atom_id for a in g)}".encode("utf-8")).digest())
        n_test = max(1, round(len(ranked) * test_fraction))
        n_val = max(1, round(len(ranked) * validation_fraction))
        while n_test + n_val >= len(ranked):
            if n_test >= n_val and n_test > 1:
                n_test -= 1
            elif n_val > 1:
                n_val -= 1
            else:
                raise ValueError("not enough groups for three-way split")
        partitions = {
            "test": [a for g in ranked[:n_test] for a in g],
            "validation": [a for g in ranked[n_test:n_test+n_val] for a in g],
            "train": [a for g in ranked[n_test+n_val:] for a in g],
        }
        tokenizer = tokenizer or ByteTokenizer()
        datasets = {}
        for name, records in partitions.items():
            docs = [TextDocument(a.atom_id, a.content, a.source_ref) for a in records]
            if include_cognitive_context:
                datasets[name] = CognitiveTokenBlockDataset(
                    docs, tokenizer=tokenizer, max_seq_len=max_seq_len,
                    max_context_tokens=max_context_tokens)
            else:
                datasets[name] = TokenBlockDataset(docs, tokenizer=tokenizer, max_seq_len=max_seq_len)
        generator = torch.Generator()
        generator.manual_seed(seed)
        loaders = {
            name: DataLoader(ds, batch_size=batch_size, shuffle=(name == "train"),
                generator=generator if name == "train" else None,
                collate_fn=collate_cognitive_token_blocks if include_cognitive_context else collate_token_blocks,
                num_workers=0)
            for name, ds in datasets.items()
        }
        manifest = {
            "schema": "adgi-reviewed-knowledge-dataset-v1",
            "policy_version": POLICY_VERSION, "tokenizer": getattr(tokenizer, "tokenizer_id", "byte-utf8-v1"),
            "vocab_size": tokenizer.vocab_size, "seed": seed, "max_seq_len": max_seq_len,
            "atom_count": len(accepted),
            "train_atom_ids": sorted(a.atom_id for a in partitions["train"]),
            "validation_atom_ids": sorted(a.atom_id for a in partitions["validation"]),
            "sealed_test_atom_ids": sorted(a.atom_id for a in partitions["test"]),
            "license_evidence": {a.atom_id: {"status": a.license_status, "ref": a.license_ref}
                for a in sorted(accepted, key=lambda x: x.atom_id)},
            "corpus_fingerprint": hashlib.sha256(json.dumps([
                {"id": a.atom_id, "content_sha256": hashlib.sha256(a.content.encode("utf-8")).hexdigest(),
                 "source_ref": a.source_ref, "license_status": a.license_status, "license_ref": a.license_ref}
                for a in sorted(accepted, key=lambda x: x.atom_id)
            ], sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")).hexdigest(),
            "training_authorized_by_caller": True, "weights_updated": False,
        }
        return loaders["train"], loaders["validation"], loaders["test"], manifest

else:
    class TokenBlockDataset:
        def __init__(self, *args, **kwargs):
            _require_torch()

    class TurnAnchoredDialogueDataset:
        def __init__(self, *args, **kwargs):
            _require_torch()

    def collate_turn_anchored_blocks(*args, **kwargs):
        _require_torch()

    def collate_token_blocks(*args, **kwargs):
        _require_torch()

    class CognitiveTokenBlockDataset:
        def __init__(self, *args, **kwargs):
            _require_torch()

    def collate_cognitive_token_blocks(*args, **kwargs):
        _require_torch()

    def build_text_dataloaders(*args, **kwargs):
        _require_torch()

    def build_stateful_text_dataloaders(*args, **kwargs):
        _require_torch()

    def build_knowledge_candidate_dataloaders(*args, **kwargs):
        _require_torch()
