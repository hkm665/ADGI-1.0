"""Document-level text ingestion and causal next-token batches for ADGI."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

try:
    import torch
    from torch.utils.data import DataLoader, Dataset
except ImportError as exc:
    torch = None
    DataLoader = Dataset = None
    _TORCH_IMPORT_ERROR = exc
else:
    _TORCH_IMPORT_ERROR = None

from .native_transformer import ByteTokenizer


@dataclass(frozen=True)
class TextDocument:
    document_id: str
    text: str
    source: str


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
        raw = path.read_text(encoding="utf-8")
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
                text_value = record["text"].strip()
                if not text_value:
                    raise ValueError(f"empty document at {relative}:{line_number}")
                document_id = record.get("id", f"{relative}:{line_number}")
                if not isinstance(document_id, str) or not document_id.strip():
                    raise ValueError(f"invalid document id at {relative}:{line_number}")
                documents.append(TextDocument(document_id.strip(), text_value, relative))
        else:
            text_value = raw.strip()
            if text_value:
                documents.append(TextDocument(relative, text_value, relative))
    if not documents:
        raise ValueError("corpus contains no non-empty text documents")
    ids = [doc.document_id for doc in documents]
    if len(set(ids)) != len(ids):
        raise ValueError("corpus document IDs must be unique")
    return documents


def split_text_documents(
    documents: Sequence[TextDocument],
    *,
    validation_fraction: float = 0.1,
    seed: int = 17,
) -> tuple[list[TextDocument], list[TextDocument]]:
    """Deterministic document-level split; no document can leak across partitions."""
    if len(documents) < 2:
        raise ValueError("at least two documents are required for a train/validation split")
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must be strictly between zero and one")
    if len({doc.document_id for doc in documents}) != len(documents):
        raise ValueError("document IDs must be unique before splitting")
    ranked = sorted(
        documents,
        key=lambda doc: hashlib.sha256(f"{seed}\0{doc.document_id}".encode("utf-8")).digest(),
    )
    validation_count = max(1, min(len(documents) - 1, round(len(documents) * validation_fraction)))
    validation = ranked[:validation_count]
    validation_ids = {doc.document_id for doc in validation}
    train = [doc for doc in documents if doc.document_id not in validation_ids]
    return train, validation


def corpus_fingerprint(documents: Iterable[TextDocument]) -> str:
    digest = hashlib.sha256()
    for doc in sorted(documents, key=lambda item: item.document_id):
        digest.update(doc.document_id.encode("utf-8"))
        digest.update(b"\0")
        digest.update(doc.text.encode("utf-8"))
        digest.update(b"\0")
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


    def build_text_dataloaders(
        source: str | Path,
        *,
        batch_size: int,
        max_seq_len: int,
        validation_fraction: float = 0.1,
        seed: int = 17,
        tokenizer: ByteTokenizer | None = None,
    ):
        """Create reproducible train/validation loaders and a non-content manifest."""
        _require_torch()
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        documents = load_text_documents(source)
        train_docs, validation_docs = split_text_documents(
            documents, validation_fraction=validation_fraction, seed=seed
        )
        tokenizer = tokenizer or ByteTokenizer()
        train_dataset = TokenBlockDataset(train_docs, tokenizer=tokenizer, max_seq_len=max_seq_len)
        validation_dataset = TokenBlockDataset(
            validation_docs, tokenizer=tokenizer, max_seq_len=max_seq_len
        )
        generator = torch.Generator()
        generator.manual_seed(seed)
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            generator=generator,
            collate_fn=collate_token_blocks,
            num_workers=0,
        )
        validation_loader = DataLoader(
            validation_dataset,
            batch_size=batch_size,
            shuffle=False,
            collate_fn=collate_token_blocks,
            num_workers=0,
        )
        manifest = {
            "schema": "adgi-text-corpus-manifest-v1",
            "corpus_fingerprint": corpus_fingerprint(documents),
            "document_count": len(documents),
            "train_document_count": len(train_docs),
            "validation_document_count": len(validation_docs),
            "train_block_count": len(train_dataset),
            "validation_block_count": len(validation_dataset),
            "tokenizer": "byte-utf8-v1",
            "vocab_size": tokenizer.vocab_size,
            "max_seq_len": max_seq_len,
            "seed": seed,
            "validation_fraction": validation_fraction,
        }
        return train_loader, validation_loader, manifest
else:
    class TokenBlockDataset:
        def __init__(self, *args, **kwargs):
            _require_torch()

    def collate_token_blocks(*args, **kwargs):
        _require_torch()

    def build_text_dataloaders(*args, **kwargs):
        _require_torch()
