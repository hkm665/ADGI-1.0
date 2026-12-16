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
from .cognitive_context import CognitiveContextItem, encode_cognitive_context


@dataclass(frozen=True)
class TextDocument:
    document_id: str
    text: str
    source: str
    context: tuple[CognitiveContextItem, ...] = ()
    source_group_id: str | None = None
    source_corpus_id: str | None = None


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
                source_group_id = record.get("source_group_id")
                if source_group_id is not None and (
                    not isinstance(source_group_id, str) or not source_group_id.strip()
                ):
                    raise ValueError(f"invalid source_group_id at {relative}:{line_number}")
                source_corpus_id = record.get("source_corpus_id")
                if source_corpus_id is not None and (
                    not isinstance(source_corpus_id, str) or not source_corpus_id.strip()
                ):
                    raise ValueError(f"invalid source_corpus_id at {relative}:{line_number}")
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
                documents.append(TextDocument(
                    document_id.strip(), text_value, relative, tuple(context_items),
                    source_group_id.strip() if source_group_id is not None else None,
                    source_corpus_id.strip() if source_corpus_id is not None else None,
                ))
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
    """Deterministic content-group split; exact normalized duplicates stay together."""
    if len(documents) < 2:
        raise ValueError("at least two documents are required for a train/validation split")
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must be strictly between zero and one")
    if len({doc.document_id for doc in documents}) != len(documents):
        raise ValueError("document IDs must be unique before splitting")

    def content_group(document: TextDocument) -> str:
        # Exact duplicates and whitespace/case-only variants stay in one partition.
        normalized = " ".join(document.text.split()).casefold()
        return hashlib.sha256(normalized.encode("utf-8")).hexdigest()

    # Union exact/normalized duplicate content and declared source families.
    parent = list(range(len(documents)))

    def find(index: int) -> int:
        if parent[index] != index:
            parent[index] = find(parent[index])
        return parent[index]

    def union(left: int, right: int) -> None:
        left_root, right_root = find(left), find(right)
        if left_root != right_root:
            parent[right_root] = left_root

    content_owner: dict[str, int] = {}
    source_owner: dict[str, int] = {}
    for index, document in enumerate(documents):
        content_key = content_group(document)
        if content_key in content_owner:
            union(index, content_owner[content_key])
        else:
            content_owner[content_key] = index
        if document.source_group_id is not None:
            if document.source_group_id in source_owner:
                union(index, source_owner[document.source_group_id])
            else:
                source_owner[document.source_group_id] = index

    groups: dict[int, list[TextDocument]] = {}
    for index, document in enumerate(documents):
        groups.setdefault(find(index), []).append(document)
    if len(groups) < 2:
        raise ValueError("at least two unique content groups are required for a train/validation split")

    ranked_group_ids = sorted(
        groups,
        key=lambda group_id: hashlib.sha256(
            f"{seed}\0{min(content_group(doc) for doc in groups[group_id])}".encode("utf-8")
        ).digest(),
    )
    validation_group_count = max(
        1, min(len(groups) - 1, round(len(groups) * validation_fraction))
    )
    validation_group_ids = set(ranked_group_ids[:validation_group_count])
    validation_doc_ids = {
        doc.document_id for group_id in validation_group_ids for doc in groups[group_id]
    }
    train = [doc for doc in documents if doc.document_id not in validation_doc_ids]
    validation = [doc for doc in documents if doc.document_id in validation_doc_ids]
    return train, validation


def round_source_corpus_fingerprint(documents: Iterable[TextDocument]) -> str:
    """Digest the exact MRKE source corpus and its untrusted evidence bindings.

    Task/memory context is intentionally excluded: task context contains the
    digest itself, while memory context is a separately pinned prior ledger.
    """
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
            "source_group_id": doc.source_group_id,
            "source_corpus_id": doc.source_corpus_id.strip(),
            "text_sha256": hashlib.sha256(doc.text.encode("utf-8")).hexdigest(),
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
    canonical = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def corpus_fingerprint(documents: Iterable[TextDocument]) -> str:
    digest = hashlib.sha256()
    for doc in sorted(documents, key=lambda item: item.document_id):
        digest.update(doc.document_id.encode("utf-8"))
        digest.update(b"\0")
        digest.update(doc.text.encode("utf-8"))
        digest.update(b"\0")
        digest.update((doc.source_group_id or "").encode("utf-8"))
        digest.update(b"\0")
        for item in doc.context:
            digest.update(json.dumps({"channel": item.channel, "text": item.text, "source_ref": item.source_ref, "trust": item.trust}, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8"))
            digest.update(b"\\0")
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
        else:
            train_dataset = TokenBlockDataset(train_docs, tokenizer=tokenizer, max_seq_len=max_seq_len)
            validation_dataset = TokenBlockDataset(
                validation_docs, tokenizer=tokenizer, max_seq_len=max_seq_len
            )
            collator = collate_token_blocks
        generator = torch.Generator()
        generator.manual_seed(seed)
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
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
            "schema": "adgi-text-corpus-manifest-v1",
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
            "validation_fraction": validation_fraction,
            "cognitive_context_enabled": include_cognitive_context,
            "max_context_tokens": max_context_tokens if include_cognitive_context else 0,
            "context_document_count": sum(bool(doc.context) for doc in documents),
            "context_item_count": sum(len(doc.context) for doc in documents),
            "context_channels": sorted({item.channel for doc in documents for item in doc.context}),
        }
        return train_loader, validation_loader, manifest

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

    def collate_token_blocks(*args, **kwargs):
        _require_torch()

    class CognitiveTokenBlockDataset:
        def __init__(self, *args, **kwargs):
            _require_torch()

    def collate_cognitive_token_blocks(*args, **kwargs):
        _require_torch()

    def build_text_dataloaders(*args, **kwargs):
        _require_torch()

    def build_knowledge_candidate_dataloaders(*args, **kwargs):
        _require_torch()
