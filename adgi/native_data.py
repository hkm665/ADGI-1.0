"""Document-level text ingestion and causal next-token batches for ADGI."""
from __future__ import annotations

import copy
import hashlib
import json
import math
import threading
import unicodedata
from datetime import datetime
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Iterable, Sequence

try:
    import torch
    from torch.utils.data import DataLoader, Dataset, Sampler
except ImportError as exc:
    torch = None
    DataLoader = Dataset = None
    _TORCH_IMPORT_ERROR = exc
else:
    _TORCH_IMPORT_ERROR = None

from .native_transformer import ByteTokenizer
from .disk_token_blocks import DiskBackedTokenBlockDataset
from .cognitive_context import CognitiveContextItem, encode_cognitive_context


@dataclass(frozen=True)
class TextDocument:
    document_id: str
    text: str
    source: str
    context: tuple[CognitiveContextItem, ...] = ()
    acquisition_ref: str | None = None
    license_status: str = "unknown"
    license_ref: str | None = None
    collected_at: str | None = None
    language: str | None = None
    domain: str | None = None
    quality_score: float | None = None
    split_family_id: str | None = None
    source_corpus_id: str | None = None
    source_id: str | None = None
    source_version: str | None = None
    source_document_path: str | None = None
    source_content_sha256: str | None = None
    source_archive_sha256: str | None = None


def _require_torch() -> None:
    if torch is None:
        raise RuntimeError("PyTorch is required for ADGI text data loading") from _TORCH_IMPORT_ERROR


def load_text_documents(source: str | Path) -> list[TextDocument]:
    """Load UTF-8 .txt/.md documents or JSONL records with a required text field.

    A plain-text file is one document. Each non-empty JSONL row is one document.
    Directories are traversed recursively in stable path order.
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
    seen_ids: set[str] = set()
    for path in files:
        relative = str(path.relative_to(root)) if root.is_dir() else path.name
        # Preserve source bytes exactly; Path.read_text() performs universal newline conversion.
        raw = path.read_bytes().decode("utf-8", errors="strict")
        if path.suffix.lower() == ".jsonl":
            for line_number, line in enumerate(raw.splitlines(), start=1):
                if not line.strip():
                    continue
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
                def optional_metadata_text(field: str) -> str | None:
                    value = record.get(field)
                    if value is None:
                        return None
                    if not isinstance(value, str) or not value.strip():
                        raise ValueError(f"{field} at {relative}:{line_number} must be a non-empty string")
                    return value.strip()

                license_status = record.get("license_status", "unknown")
                allowed_license_statuses = {
                    "unknown", "public_domain", "cc0", "cc_by", "cc_by_sa",
                    "cc_by_nc", "cc_by_nc_sa", "cc_by_nd", "cc_by_nc_nd",
                    "licensed", "permission_granted", "internal_owned", "other",
                }
                if not isinstance(license_status, str) or license_status.strip() not in allowed_license_statuses:
                    raise ValueError(f"unsupported license_status at {relative}:{line_number}")
                collected_at = optional_metadata_text("collected_at")
                if collected_at is not None:
                    try:
                        datetime.fromisoformat(collected_at.replace("Z", "+00:00"))
                    except ValueError as exc:
                        raise ValueError(f"collected_at at {relative}:{line_number} must be ISO-8601") from exc
                quality_score = record.get("quality_score")
                if quality_score is not None:
                    if (isinstance(quality_score, bool)
                            or not isinstance(quality_score, (int, float))
                            or not math.isfinite(float(quality_score))
                            or not 0.0 <= float(quality_score) <= 1.0):
                        raise ValueError(f"quality_score at {relative}:{line_number} must be finite in [0, 1]")
                    quality_score = float(quality_score)
                source_id = optional_metadata_text("source_id")
                source_version = optional_metadata_text("source_version")
                source_document_path = optional_metadata_text("source_document_path")
                source_content_sha256 = optional_metadata_text("source_content_sha256")
                source_archive_sha256 = optional_metadata_text("source_archive_sha256")
                source_metadata = (
                    source_id, source_version, source_document_path,
                    source_content_sha256, source_archive_sha256,
                )
                if any(value is not None for value in source_metadata):
                    if any(value is None for value in source_metadata):
                        raise ValueError(f"incomplete source identity metadata at {relative}:{line_number}")
                    source_path = PurePosixPath(source_document_path)
                    if (source_path.is_absolute() or not source_path.parts
                            or any(part in {"", ".", ".."} for part in source_path.parts)
                            or "\\" in source_document_path or "\x00" in source_document_path):
                        raise ValueError(f"unsafe source_document_path at {relative}:{line_number}")
                    for field, digest in (
                        ("source_content_sha256", source_content_sha256),
                        ("source_archive_sha256", source_archive_sha256),
                    ):
                        if (len(digest) != 64
                                or any(char not in "0123456789abcdef" for char in digest.lower())):
                            raise ValueError(f"{field} at {relative}:{line_number} must be a SHA-256 hex digest")
                    if not optional_metadata_text("acquisition_ref"):
                        raise ValueError(f"source identity at {relative}:{line_number} requires acquisition_ref")

                documents.append(TextDocument(
                    document_id=document_id.strip(), text=text_value,
                    source=source_document_path or relative,
                    context=tuple(context_items),
                    acquisition_ref=optional_metadata_text("acquisition_ref"),
                    license_status=license_status.strip(),
                    license_ref=optional_metadata_text("license_ref"),
                    collected_at=collected_at,
                    language=optional_metadata_text("language"),
                    domain=optional_metadata_text("domain"),
                    quality_score=quality_score,
                    split_family_id=optional_metadata_text("split_family_id"),
                    source_corpus_id=optional_metadata_text("source_corpus_id"),
                    source_id=source_id,
                    source_version=source_version,
                    source_document_path=source_document_path,
                    source_content_sha256=source_content_sha256,
                    source_archive_sha256=source_archive_sha256,
                ))
        else:
            # Plain-text documents remain contiguous byte streams: preserve leading/trailing
            # whitespace and CRLF/LF exactly; reject only whitespace-only files.
            text_value = raw
            if text_value.strip():
                documents.append(TextDocument(relative, text_value, relative))
    if not documents:
        raise ValueError("corpus contains no non-empty text documents")
    ids = [doc.document_id for doc in documents]
    if len(set(ids)) != len(ids):
        raise ValueError("corpus document IDs must be unique")
    return documents


def _normalize_document_text(text: str) -> str:
    """Canonical comparison form; original document text remains untouched."""
    return unicodedata.normalize("NFC", " ".join(text.split()).casefold())


def _near_duplicate_shingles(text: str, *, width: int = 7) -> set[str]:
    normalized = _normalize_document_text(text)
    if len(normalized) < 80:
        return set()
    return {normalized[index:index + width] for index in range(len(normalized) - width + 1)}


def split_text_documents(
    documents: Sequence[TextDocument],
    *,
    validation_fraction: float = 0.1,
    seed: int = 17,
    near_duplicate_threshold: float = 0.92,
) -> tuple[list[TextDocument], list[TextDocument]]:
    """Deterministic leakage-safe split with SQLite-backed duplicate indexes.

    Source documents remain caller-owned, but shingle postings, candidate pairs,
    common-shingle filtering, and union-find state are disk-backed. This avoids
    retaining corpus-scale Python sets/dicts for the duplicate index.
    """
    import sqlite3
    import tempfile

    if len(documents) < 2:
        raise ValueError("at least two documents are required for a train/validation split")
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must be strictly between zero and one")
    if (isinstance(near_duplicate_threshold, bool)
            or not isinstance(near_duplicate_threshold, (int, float))
            or not math.isfinite(float(near_duplicate_threshold))
            or not 0.0 < float(near_duplicate_threshold) <= 1.0):
        raise ValueError("near_duplicate_threshold must be finite and in (0, 1]")

    with tempfile.TemporaryDirectory(prefix="adgi-split-index-") as directory:
        connection = sqlite3.connect(str(Path(directory) / "split.sqlite3"))
        try:
            connection.execute("PRAGMA journal_mode=OFF")
            connection.execute("PRAGMA synchronous=OFF")
            connection.execute("PRAGMA temp_store=FILE")
            connection.execute("PRAGMA cache_size=-4096")
            connection.executescript("""
                CREATE TABLE documents (
                    idx INTEGER PRIMARY KEY,
                    document_id TEXT NOT NULL UNIQUE
                );
                CREATE TABLE parents (idx INTEGER PRIMARY KEY, parent_idx INTEGER NOT NULL);
                CREATE TABLE owners (owner_key TEXT PRIMARY KEY, idx INTEGER NOT NULL);
                CREATE TABLE representatives (normalized TEXT PRIMARY KEY, idx INTEGER NOT NULL);
                CREATE TABLE postings (
                    shingle TEXT NOT NULL, idx INTEGER NOT NULL,
                    PRIMARY KEY (shingle, idx)
                ) WITHOUT ROWID;
                CREATE INDEX postings_by_document ON postings(idx);
                CREATE TABLE candidate_pairs (
                    left_idx INTEGER NOT NULL, right_idx INTEGER NOT NULL,
                    PRIMARY KEY (left_idx, right_idx)
                ) WITHOUT ROWID;
                CREATE TABLE common_shingles (shingle TEXT PRIMARY KEY) WITHOUT ROWID;
                CREATE TABLE informative_postings (
                    shingle TEXT NOT NULL, idx INTEGER NOT NULL,
                    PRIMARY KEY (shingle, idx)
                ) WITHOUT ROWID;
                CREATE INDEX informative_by_document ON informative_postings(idx);
                CREATE TABLE informative_counts (idx INTEGER PRIMARY KEY, item_count INTEGER NOT NULL);
            """)

            def find(index: int) -> int:
                trail = []
                current = index
                while True:
                    row = connection.execute(
                        "SELECT parent_idx FROM parents WHERE idx=?", (current,)
                    ).fetchone()
                    if row is None:
                        raise ValueError("duplicate index parent state is incomplete")
                    parent_index = row[0]
                    if parent_index == current:
                        break
                    trail.append(current)
                    current = parent_index
                if trail:
                    connection.executemany(
                        "UPDATE parents SET parent_idx=? WHERE idx=?",
                        ((current, item) for item in trail),
                    )
                return current

            def union(left: int, right: int) -> None:
                left_root, right_root = find(left), find(right)
                if left_root != right_root:
                    connection.execute(
                        "UPDATE parents SET parent_idx=? WHERE idx=?",
                        (left_root, right_root),
                    )

            for index, document in enumerate(documents):
                if not isinstance(document, TextDocument):
                    raise TypeError("documents must contain TextDocument records")
                try:
                    connection.execute(
                        "INSERT INTO documents(idx, document_id) VALUES (?, ?)",
                        (index, document.document_id),
                    )
                except sqlite3.IntegrityError as exc:
                    raise ValueError("document IDs must be unique before splitting") from exc
                connection.execute(
                    "INSERT INTO parents(idx, parent_idx) VALUES (?, ?)", (index, index)
                )

                normalized = _normalize_document_text(document.text)
                owner_keys = [
                    "content:" + hashlib.sha256(normalized.encode("utf-8")).hexdigest()
                ]
                if document.split_family_id:
                    owner_keys.append("family:" + document.split_family_id)
                for key in owner_keys:
                    owner = connection.execute(
                        "SELECT idx FROM owners WHERE owner_key=?", (key,)
                    ).fetchone()
                    if owner is None:
                        connection.execute(
                            "INSERT INTO owners(owner_key, idx) VALUES (?, ?)", (key, index)
                        )
                    else:
                        union(index, owner[0])

                representative_text = " ".join(document.text.split()).casefold()
                representative = connection.execute(
                    "SELECT idx FROM representatives WHERE normalized=?",
                    (representative_text,),
                ).fetchone()
                if representative is None:
                    connection.execute(
                        "INSERT INTO representatives(normalized, idx) VALUES (?, ?)",
                        (representative_text, index),
                    )
                    shingles = _near_duplicate_shingles(document.text)
                    if shingles:
                        connection.executemany(
                            "INSERT OR IGNORE INTO postings(shingle, idx) VALUES (?, ?)",
                            ((shingle, index) for shingle in shingles),
                        )

            shingle_document_count = connection.execute(
                "SELECT COUNT(DISTINCT idx) FROM postings"
            ).fetchone()[0]
            max_posting_size = 256
            excessive = connection.execute(
                "SELECT shingle, COUNT(*) AS n FROM postings "
                "GROUP BY shingle HAVING n > ? LIMIT 1",
                (max_posting_size,),
            ).fetchone()
            if excessive is not None:
                raise ValueError(
                    "near-duplicate index contains an overly common character shingle; "
                    "split the corpus into provenance/domain shards before partitioning"
                )

            connection.execute("""
                INSERT OR IGNORE INTO candidate_pairs(left_idx, right_idx)
                SELECT p1.idx, p2.idx
                FROM postings AS p1
                JOIN postings AS p2
                  ON p1.shingle = p2.shingle AND p1.idx < p2.idx
                GROUP BY p1.idx, p2.idx
            """)
            common_shingle_limit = max(2, shingle_document_count // 3)
            connection.execute("""
                INSERT INTO common_shingles(shingle)
                SELECT shingle FROM postings
                GROUP BY shingle HAVING COUNT(*) > ?
            """, (common_shingle_limit,))
            connection.execute("""
                INSERT INTO informative_postings(shingle, idx)
                SELECT p.shingle, p.idx
                FROM postings AS p
                LEFT JOIN common_shingles AS c ON c.shingle = p.shingle
                WHERE c.shingle IS NULL
            """)
            connection.execute("""
                INSERT INTO informative_counts(idx, item_count)
                SELECT idx, COUNT(*) FROM informative_postings GROUP BY idx
            """)
            connection.commit()

            intersections = connection.execute("""
                SELECT c.left_idx, c.right_idx, COUNT(*) AS intersection_count
                FROM candidate_pairs AS c
                JOIN informative_postings AS p1 ON p1.idx = c.left_idx
                JOIN informative_postings AS p2
                  ON p2.idx = c.right_idx AND p2.shingle = p1.shingle
                GROUP BY c.left_idx, c.right_idx
                ORDER BY c.left_idx, c.right_idx
            """)
            for left, right, intersection_count in intersections:
                left_count = connection.execute(
                    "SELECT item_count FROM informative_counts WHERE idx=?", (left,)
                ).fetchone()[0]
                right_count = connection.execute(
                    "SELECT item_count FROM informative_counts WHERE idx=?", (right,)
                ).fetchone()[0]
                union_count = left_count + right_count - intersection_count
                if union_count and intersection_count / union_count >= float(near_duplicate_threshold):
                    union(left, right)

            # Compress components and hash each component's sorted document IDs
            # incrementally; only one component digest is held at a time.
            for index in range(len(documents)):
                root = find(index)
                connection.execute(
                    "UPDATE parents SET parent_idx=? WHERE idx=?", (root, index)
                )
            group_keys = {}
            rows = connection.execute("""
                SELECT p.parent_idx, d.document_id FROM documents AS d
                JOIN parents AS p ON p.idx = d.idx
                ORDER BY p.parent_idx, d.document_id
            """)
            current_root = None
            group_digest = None
            first_in_group = True
            for root, document_id in rows:
                if root != current_root:
                    if current_root is not None:
                        group_keys[current_root] = group_digest.hexdigest()
                    current_root = root
                    group_digest = hashlib.sha256()
                    first_in_group = True
                if not first_in_group:
                    group_digest.update(b"\0")
                group_digest.update(document_id.encode("utf-8"))
                first_in_group = False
            if current_root is not None:
                group_keys[current_root] = group_digest.hexdigest()

            if len(group_keys) < 2:
                raise ValueError(
                    "at least two unique content groups or source-family groups are required for a train/validation split"
                )
            ranked_group_ids = sorted(
                group_keys.values(),
                key=lambda group_id: hashlib.sha256(
                    f"{seed}\0{group_id}".encode("utf-8")
                ).digest(),
            )
            validation_count = max(
                1, min(len(group_keys) - 1, round(len(group_keys) * validation_fraction))
            )
            validation_group_ids = set(ranked_group_ids[:validation_count])
            validation_roots = {
                root for root, group_id in group_keys.items()
                if group_id in validation_group_ids
            }
            train, validation = [], []
            for index, document in enumerate(documents):
                (validation if find(index) in validation_roots else train).append(document)
            return train, validation
        finally:
            connection.close()


def corpus_fingerprint(documents: Iterable[TextDocument]) -> str:
    digest = hashlib.sha256()
    for doc in sorted(documents, key=lambda item: item.document_id):
        digest.update(doc.document_id.encode("utf-8"))
        digest.update(b"\0")
        digest.update(doc.source.encode("utf-8"))
        digest.update(b"\0")
        digest.update(doc.text.encode("utf-8"))
        digest.update(b"\0")
        digest.update(json.dumps({
            "acquisition_ref": doc.acquisition_ref,
            "license_status": doc.license_status,
            "license_ref": doc.license_ref,
            "collected_at": doc.collected_at,
            "language": doc.language,
            "domain": doc.domain,
            "quality_score": doc.quality_score,
            "split_family_id": doc.split_family_id,
            **({"source_corpus_id": doc.source_corpus_id} if doc.source_corpus_id is not None else {}),
            **({"source_id": doc.source_id} if doc.source_id is not None else {}),
            **({"source_version": doc.source_version} if doc.source_version is not None else {}),
            **({"source_document_path": doc.source_document_path} if doc.source_document_path is not None else {}),
            **({"source_content_sha256": doc.source_content_sha256} if doc.source_content_sha256 is not None else {}),
            **({"source_archive_sha256": doc.source_archive_sha256} if doc.source_archive_sha256 is not None else {}),
        }, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8"))
        digest.update(b"\0")
        for item in doc.context:
            digest.update(json.dumps({"channel": item.channel, "text": item.text, "source_ref": item.source_ref, "trust": item.trust}, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8"))
            digest.update(b"\\0")
    return digest.hexdigest()


def round_source_corpus_fingerprint(documents: Iterable[TextDocument]) -> str:
    """Digest an MRKE round's exact source corpus and untrusted evidence bindings."""
    rows = []
    seen_ids = set()
    corpus_ids = set()
    for doc in documents:
        if not isinstance(doc, TextDocument):
            raise TypeError("round source corpus must contain TextDocument records")
        if not doc.document_id or doc.document_id in seen_ids:
            raise ValueError("round source corpus requires unique non-empty document IDs")
        seen_ids.add(doc.document_id)
        if not isinstance(doc.source_corpus_id, str) or not doc.source_corpus_id.strip():
            raise ValueError(f"document {doc.document_id!r} lacks source_corpus_id")
        corpus_ids.add(doc.source_corpus_id.strip())
        evidence = []
        for item in doc.context:
            if item.channel != "evidence":
                continue
            if item.trust != "untrusted" or not item.source_ref:
                raise ValueError(f"document {doc.document_id!r} has invalid source evidence binding")
            evidence.append({
                "source_ref": item.source_ref,
                "text_sha256": hashlib.sha256(item.text.encode("utf-8")).hexdigest(),
                "trust": item.trust,
            })
        if not evidence:
            raise ValueError(f"document {doc.document_id!r} lacks source evidence")
        evidence.sort(key=lambda item: (item["source_ref"], item["text_sha256"], item["trust"]))
        rows.append({
            "document_id": doc.document_id,
            "source": doc.source,
            "source_group_id": doc.split_family_id,
            "source_corpus_id": doc.source_corpus_id.strip(),
            "text_sha256": hashlib.sha256(doc.text.encode("utf-8")).hexdigest(),
            **({"source_id": doc.source_id} if doc.source_id is not None else {}),
            **({"source_version": doc.source_version} if doc.source_version is not None else {}),
            **({"source_document_path": doc.source_document_path} if doc.source_document_path is not None else {}),
            **({"source_content_sha256": doc.source_content_sha256} if doc.source_content_sha256 is not None else {}),
            **({"source_archive_sha256": doc.source_archive_sha256} if doc.source_archive_sha256 is not None else {}),
            "evidence": evidence,
        })
    if not rows:
        raise ValueError("round source corpus cannot be empty")
    if len(corpus_ids) != 1:
        raise ValueError("round source documents must share one source_corpus_id")
    payload = {
        "schema": "adgi-mrke-source-corpus-v1",
        "source_corpus_id": next(iter(corpus_ids)),
        "documents": sorted(rows, key=lambda row: row["document_id"]),
    }
    canonical = json.dumps(payload, ensure_ascii=False, sort_keys=True,
                           separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


if torch is not None:
    class DeterministicEpochSampler(Sampler):
        """Epoch-indexed random permutation that can be reconstructed after resume."""

        SCHEMA = "adgi-deterministic-epoch-sampler-v1"

        def __init__(self, data_source, *, seed: int = 17):
            if isinstance(seed, bool) or not isinstance(seed, int):
                raise TypeError("sampler seed must be an integer")
            self.data_source = data_source
            self.seed = seed
            self.epoch = 0

        def __iter__(self):
            generator = torch.Generator()
            # Use a private generator so sampling never consumes model/dropout RNG.
            generator.manual_seed((self.seed + self.epoch) % (2**63 - 1))
            return iter(torch.randperm(len(self.data_source), generator=generator).tolist())

        def __len__(self):
            return len(self.data_source)

        def set_epoch(self, epoch: int):
            if isinstance(epoch, bool) or not isinstance(epoch, int) or epoch < 0:
                raise ValueError("sampler epoch must be a non-negative integer")
            self.epoch = epoch

        def state_dict(self):
            return {"schema": self.SCHEMA, "seed": self.seed, "epoch": self.epoch}

        def load_state_dict(self, state):
            if not isinstance(state, dict) or state.get("schema") != self.SCHEMA:
                raise ValueError("unsupported deterministic sampler state")
            if state.get("seed") != self.seed:
                raise ValueError("checkpoint sampler seed does not match data loader seed")
            self.set_epoch(state.get("epoch"))


    class TokenBlockDataset(Dataset):
        """Overlapping token blocks; one-token overlap preserves boundary targets."""

        def __init__(
            self,
            documents: Sequence[TextDocument],
            *,
            tokenizer: ByteTokenizer,
            max_seq_len: int,
        ) -> None:
            if max_seq_len < 2:
                raise ValueError("max_seq_len must be at least two")
            self.blocks: list[list[int]] = []
            self.document_ids: list[str] = []
            for document in documents:
                token_ids = tokenizer.encode(document.text, add_bos=True, add_eos=True)
                start = 0
                while start < len(token_ids) - 1:
                    block = token_ids[start : start + max_seq_len]
                    if len(block) >= 2:
                        self.blocks.append(block)
                        self.document_ids.append(document.document_id)
                    start += max_seq_len - 1
            if not self.blocks:
                raise ValueError("documents produced no next-token training blocks")

        def __len__(self) -> int:
            return len(self.blocks)

        def __getitem__(self, index: int):
            return torch.tensor(self.blocks[index], dtype=torch.long)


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



    class PackedTokenBlockDataset(Dataset):
        """Greedily pack independent causal segments without cross-document leakage.

        Long documents are split with one-token overlap, matching TokenBlockDataset.
        Every packed segment receives a fresh segment ID and reset position IDs.
        The first label in each segment is ignored, preventing a preceding segment's
        final logit from predicting the next segment's first token.
        """

        def __init__(self, documents, *, tokenizer, max_seq_len):
            if max_seq_len < 2:
                raise ValueError("max_seq_len must be at least two")
            segments = []
            for document in documents:
                token_ids = tokenizer.encode(document.text, add_bos=True, add_eos=True)
                start = 0
                while start < len(token_ids) - 1:
                    segment = token_ids[start:start + max_seq_len]
                    if len(segment) >= 2:
                        segments.append((document.document_id, segment))
                    start += max_seq_len - 1
            if not segments:
                raise ValueError("documents produced no next-token training segments")

            self.samples = []
            self.document_ids = []
            row_tokens, row_labels, row_segments, row_positions = [], [], [], []
            row_docs = []
            next_segment_id = 0

            def flush():
                if not row_tokens:
                    return
                valid = len(row_tokens)
                pad = max_seq_len - valid
                self.samples.append({
                    "input_ids": row_tokens + [ByteTokenizer.PAD] * pad,
                    "labels": row_labels + [-100] * pad,
                    "attention_mask": [1] * valid + [0] * pad,
                    "segment_ids": row_segments + [-1] * pad,
                    "position_ids": row_positions + [0] * pad,
                })
                self.document_ids.append(tuple(row_docs))

            for document_id, segment in segments:
                if row_tokens and len(row_tokens) + len(segment) > max_seq_len:
                    flush()
                    row_tokens, row_labels, row_segments, row_positions = [], [], [], []
                    row_docs = []
                    next_segment_id = 0
                row_tokens.extend(segment)
                labels = list(segment)
                labels[0] = -100
                row_labels.extend(labels)
                row_segments.extend([next_segment_id] * len(segment))
                row_positions.extend(range(len(segment)))
                row_docs.append(document_id)
                next_segment_id += 1
            flush()
            if not self.samples:
                raise ValueError("packing produced no training samples")

        def __len__(self):
            return len(self.samples)

        def __getitem__(self, index):
            return {
                key: torch.tensor(value, dtype=torch.long)
                for key, value in self.samples[index].items()
            }


    def collate_packed_token_blocks(samples):
        """Stack fixed-width packed samples, preserving segment and reset-position maps."""
        if not samples:
            raise ValueError("cannot collate an empty packed batch")
        required = {"input_ids", "labels", "attention_mask", "segment_ids", "position_ids"}
        for sample in samples:
            if not isinstance(sample, dict) or set(sample) != required:
                raise ValueError("packed samples must contain exactly the five packed tensor fields")
            lengths = {int(value.numel()) for value in sample.values()}
            if len(lengths) != 1:
                raise ValueError("packed sample tensors must have equal sequence lengths")
        return {key: torch.stack([sample[key] for sample in samples]) for key in sorted(required)}


    class CognitiveTokenBlockDataset(Dataset):
        """Text blocks paired with a bounded, provenance-labelled cognitive prefix."""

        def __init__(self, documents, *, tokenizer, max_seq_len, max_context_tokens):
            if max_seq_len < 2:
                raise ValueError("max_seq_len must be at least two")
            if max_context_tokens <= 0:
                raise ValueError("max_context_tokens must be positive")
            self.blocks = []
            self.contexts = []
            self.document_ids = []
            for document in documents:
                encoded_context = encode_cognitive_context(document.context, tokenizer)
                context_ids = encoded_context["input_ids"][:max_context_tokens]
                context_types = encoded_context["type_ids"][:max_context_tokens]
                token_ids = tokenizer.encode(document.text, add_bos=True, add_eos=True)
                start = 0
                while start < len(token_ids) - 1:
                    block = token_ids[start:start + max_seq_len]
                    if len(block) >= 2:
                        self.blocks.append(block)
                        self.contexts.append((context_ids, context_types))
                        self.document_ids.append(document.document_id)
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
        packing: bool = False,
        documents: Sequence[TextDocument] | None = None,
        token_cache_dir: str | Path | None = None,
        document_split: tuple[Sequence[TextDocument], Sequence[TextDocument]] | None = None,
    ):
        """Create reproducible train/validation loaders and a non-content manifest."""
        _require_torch()
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if documents is None:
            documents = load_text_documents(source)
        else:
            documents = list(documents)
            if any(not isinstance(document, TextDocument) for document in documents):
                raise TypeError("documents must contain TextDocument records")
        if document_split is None:
            train_docs, validation_docs = split_text_documents(
                documents, validation_fraction=validation_fraction, seed=seed
            )
        else:
            train_docs, validation_docs = (list(part) for part in document_split)
            if any(not isinstance(doc, TextDocument) for doc in train_docs + validation_docs):
                raise TypeError("document_split must contain TextDocument records")
            source_ids = [doc.document_id for doc in documents]
            split_ids = [doc.document_id for doc in train_docs + validation_docs]
            if (len(split_ids) != len(source_ids)
                    or len(set(split_ids)) != len(split_ids)
                    or set(split_ids) != set(source_ids)):
                raise ValueError("document_split must partition the supplied corpus exactly once")
        tokenizer = tokenizer or ByteTokenizer()
        if packing and include_cognitive_context:
            raise ValueError("packing with cognitive context is disabled until per-segment context isolation is implemented")
        if include_cognitive_context:
            train_dataset = CognitiveTokenBlockDataset(
                train_docs, tokenizer=tokenizer, max_seq_len=max_seq_len,
                max_context_tokens=max_context_tokens,
            )
            validation_dataset = CognitiveTokenBlockDataset(
                validation_docs, tokenizer=tokenizer, max_seq_len=max_seq_len,
                max_context_tokens=max_context_tokens,
            )
            collator = collate_cognitive_token_blocks
        elif packing:
            if token_cache_dir is not None:
                raise ValueError("disk token cache currently supports unpacked, non-cognitive token blocks only")
            train_dataset = PackedTokenBlockDataset(train_docs, tokenizer=tokenizer, max_seq_len=max_seq_len)
            validation_dataset = PackedTokenBlockDataset(
                validation_docs, tokenizer=tokenizer, max_seq_len=max_seq_len
            )
            collator = collate_packed_token_blocks
        elif token_cache_dir is not None:
            cache_root = Path(token_cache_dir)
            train_dataset = DiskBackedTokenBlockDataset(
                train_docs, tokenizer=tokenizer, max_seq_len=max_seq_len,
                cache_dir=cache_root / "train",
                corpus_fingerprint=corpus_fingerprint(train_docs),
            )
            validation_dataset = DiskBackedTokenBlockDataset(
                validation_docs, tokenizer=tokenizer, max_seq_len=max_seq_len,
                cache_dir=cache_root / "validation",
                corpus_fingerprint=corpus_fingerprint(validation_docs),
            )
            collator = collate_token_blocks
        else:
            train_dataset = TokenBlockDataset(train_docs, tokenizer=tokenizer, max_seq_len=max_seq_len)
            validation_dataset = TokenBlockDataset(
                validation_docs, tokenizer=tokenizer, max_seq_len=max_seq_len
            )
            collator = collate_token_blocks
        train_sampler = DeterministicEpochSampler(train_dataset, seed=seed)
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            sampler=train_sampler,
            shuffle=False,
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
            "corpus_fingerprint": corpus_fingerprint(documents),
            "document_count": len(documents),
            "train_document_count": len(train_docs),
            "validation_document_count": len(validation_docs),
            "train_block_count": len(train_dataset),
            "validation_block_count": len(validation_dataset),
            "tokenizer": getattr(tokenizer, "tokenizer_id", "byte-utf8-v1"),
            "vocab_size": tokenizer.vocab_size,
            "max_seq_len": max_seq_len,
            "seed": seed,
            "sampler_algorithm": DeterministicEpochSampler.SCHEMA,
            "validation_fraction": validation_fraction,
            "cognitive_context_enabled": include_cognitive_context,
            "packing_enabled": packing,
            "token_storage": "disk_mmap_int32_v1" if token_cache_dir is not None else "python_memory_v1",
            "packing_attention_contract": "segment_isolated_causal_v1" if packing else "none",
            "max_context_tokens": max_context_tokens if include_cognitive_context else 0,
            "context_document_count": sum(bool(doc.context) for doc in documents),
            "context_item_count": sum(len(doc.context) for doc in documents),
            "context_channels": sorted({item.channel for doc in documents for item in doc.context}),
            "provenance_complete": all(doc.license_status != "unknown" and bool(doc.license_ref) for doc in documents),
            "missing_license_evidence_document_ids": sorted(
                doc.document_id for doc in documents
                if doc.license_status == "unknown" or not doc.license_ref
            ),
            "document_provenance": [
                {
                    "document_id": doc.document_id,
                    "source": doc.source,
                    "acquisition_ref": doc.acquisition_ref,
                    "content_sha256": hashlib.sha256(doc.text.encode("utf-8")).hexdigest(),
                    "license_status": doc.license_status,
                    "license_ref": doc.license_ref,
                    "collected_at": doc.collected_at,
                    "language": doc.language,
                    "domain": doc.domain,
                    "quality_score": doc.quality_score,
                    "split_family_id": doc.split_family_id,
                    **({"source_corpus_id": doc.source_corpus_id} if doc.source_corpus_id is not None else {}),
                }
                for doc in sorted(documents, key=lambda item: item.document_id)
            ],
        }
        return train_loader, validation_loader, manifest


    class StatefulDataLoaderSource:
        """Epoch-boundary stateful wrapper for alpha.89's deterministic sampler.

        This deliberately reuses DeterministicEpochSampler rather than the
        RandomSampler/Generator implementation from the older branch. Mid-epoch
        snapshots are rejected; workers/prefetch replay is not claimed.
        """
        def __init__(self, loader, *, loader_factory, source_fingerprint, sampler_fingerprint):
            if not callable(loader_factory):
                raise TypeError("loader_factory must be callable")
            if not isinstance(loader.sampler, DeterministicEpochSampler):
                raise TypeError("stateful loader requires DeterministicEpochSampler")
            self._loader = loader
            self._loader_factory = loader_factory
            self.source_fingerprint = source_fingerprint
            self.sampler_fingerprint = sampler_fingerprint
            self.epoch = int(loader.sampler.epoch)
            self.cursor = 0
            self._active_iterator = False
            self._lock = threading.RLock()

        def iter_batches(self):
            with self._lock:
                if self._active_iterator:
                    raise RuntimeError("a DataLoader epoch iterator is already active")
                if self.cursor != 0:
                    raise RuntimeError("cannot restart an incomplete DataLoader epoch")
                self._active_iterator = True
                self._loader.sampler.set_epoch(self.epoch)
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
                        self._loader.sampler.set_epoch(self.epoch)

        def state_dict(self):
            with self._lock:
                if self._active_iterator or self.cursor != 0:
                    raise RuntimeError("stateful DataLoader snapshots are supported only at epoch boundaries")
                return {
                    "schema": "adgi-data-source-state-v1",
                    "source_fingerprint": self.source_fingerprint,
                    "sampler_fingerprint": self.sampler_fingerprint,
                    "epoch": self.epoch,
                    "cursor": self.cursor,
                    "sampler_state": self._loader.sampler.state_dict(),
                }

        def validate_state_dict(self, state):
            if not isinstance(state, dict) or state.get("schema") != "adgi-data-source-state-v1":
                raise ValueError("unsupported stateful DataLoader checkpoint schema")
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
            sampler_state = state.get("sampler_state")
            if not isinstance(sampler_state, dict):
                raise ValueError("DataLoader checkpoint is missing deterministic sampler state")
            probe = copy.deepcopy(self._loader.sampler)
            probe.load_state_dict(sampler_state)
            if probe.epoch != state["epoch"]:
                raise ValueError("DataLoader epoch and deterministic sampler epoch disagree")
            return True

        def load_state_dict(self, state):
            self.validate_state_dict(state)
            with self._lock:
                if self._active_iterator:
                    raise RuntimeError("cannot restore DataLoader state during an active epoch")
                self._loader.sampler.load_state_dict(copy.deepcopy(state["sampler_state"]))
                self.epoch = state["epoch"]
                self.cursor = state["cursor"]

        def clone_for_restore(self):
            with self._lock:
                if self._active_iterator or self.cursor != 0:
                    raise RuntimeError("cannot clone DataLoader provider away from an epoch boundary")
            loader, manifest = self._loader_factory()
            if loader is self._loader:
                raise ValueError("loader_factory must return an independent DataLoader")
            return StatefulDataLoaderSource(
                loader, loader_factory=self._loader_factory,
                source_fingerprint=self.source_fingerprint,
                sampler_fingerprint=self.sampler_fingerprint,
            )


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
        packing: bool = False,
        documents: Sequence[TextDocument] | None = None,
        token_cache_dir: str | Path | None = None,
        document_split: tuple[Sequence[TextDocument], Sequence[TextDocument]] | None = None,
    ):
        """Build alpha.89 corpus loaders with deterministic epoch-boundary resume."""
        options = {
            "batch_size": batch_size, "max_seq_len": max_seq_len,
            "validation_fraction": validation_fraction, "seed": seed,
            "tokenizer": tokenizer, "include_cognitive_context": include_cognitive_context,
            "max_context_tokens": max_context_tokens, "packing": packing,
            "documents": documents, "token_cache_dir": token_cache_dir,
            "document_split": document_split,
        }
        train_loader, validation_loader, manifest = build_text_dataloaders(source, **options)
        canonical_manifest = json.dumps(
            manifest, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False
        ).encode("utf-8")
        source_fingerprint = hashlib.sha256(canonical_manifest).hexdigest()
        sampler_contract = {
            "schema": DeterministicEpochSampler.SCHEMA,
            "seed": seed,
            "torch_version": torch.__version__,
            "batch_size": batch_size,
            "max_seq_len": max_seq_len,
            "packing": packing,
            "cognitive_context": include_cognitive_context,
        }
        sampler_fingerprint = hashlib.sha256(json.dumps(
            sampler_contract, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode("utf-8")).hexdigest()

        def loader_factory():
            rebuilt, _, rebuilt_manifest = build_text_dataloaders(source, **options)
            if rebuilt_manifest != manifest:
                raise ValueError("text corpus or loader manifest changed since provider creation")
            return rebuilt, rebuilt_manifest

        train_source = StatefulDataLoaderSource(
            train_loader, loader_factory=loader_factory,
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
        if not authorize_training:
            raise PermissionError("explicit authorize_training=True is required")
        if batch_size <= 0 or max_seq_len < 2:
            raise ValueError("batch_size must be positive and max_seq_len at least two")
        if not 0 < validation_fraction < 1 or not 0 < test_fraction < 1 or validation_fraction + test_fraction >= 1:
            raise ValueError("validation/test fractions must be positive and sum to less than one")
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
        loaders = {
            name: DataLoader(
                ds,
                batch_size=batch_size,
                sampler=DeterministicEpochSampler(ds, seed=seed) if name == "train" else None,
                shuffle=False,
                collate_fn=collate_cognitive_token_blocks if include_cognitive_context else collate_token_blocks,
                num_workers=0,
            )
            for name, ds in datasets.items()
        }
        manifest = {
            "schema": "adgi-reviewed-knowledge-dataset-v1",
            "policy_version": POLICY_VERSION, "tokenizer": getattr(tokenizer, "tokenizer_id", "byte-utf8-v1"),
            "vocab_size": tokenizer.vocab_size, "seed": seed, "max_seq_len": max_seq_len,
            "sampler_algorithm": DeterministicEpochSampler.SCHEMA,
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
    class DeterministicEpochSampler:
        def __init__(self, *args, **kwargs):
            _require_torch()

    class TokenBlockDataset:
        def __init__(self, *args, **kwargs):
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
