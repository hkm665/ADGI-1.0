"""Typed-record data path for training the native in-block LCSI reader.

JSONL schema: {"id":"doc-1","text":"target text","cognitive_state":[{"type_id":0,"text":"state fact"}]}
Records are passed as [batch, records, tokens] tensors, never flattened into a generic prefix.
"""
from __future__ import annotations
import hashlib, json, unicodedata
from pathlib import Path
import torch
from torch.utils.data import DataLoader, Dataset
from .native_transformer import ByteTokenizer


def load_lcsi_documents(source, *, context_types: int):
    if isinstance(context_types, bool) or not isinstance(context_types, int) or context_types < 6:
        raise ValueError("context_types must be an integer covering all ADGI context channels (minimum 6)")
    path = Path(source)
    if not path.is_file() or path.suffix.lower() != ".jsonl":
        raise ValueError("LCSI typed pretraining requires a JSONL file")
    docs, canonical, seen = [], [], set()
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip(): continue
        try: row = json.loads(line)
        except json.JSONDecodeError as exc: raise ValueError(f"invalid JSONL at line {line_no}") from exc
        if not isinstance(row, dict) or not isinstance(row.get("text"), str):
            raise ValueError(f"line {line_no} requires string field 'text'")
        doc_id, text = row.get("id", f"line-{line_no}"), row["text"].strip()
        if not isinstance(doc_id, str) or not doc_id.strip() or not text:
            raise ValueError(f"line {line_no} has invalid id or empty text")
        if doc_id in seen: raise ValueError(f"duplicate document id: {doc_id}")
        seen.add(doc_id)
        raw = row.get("cognitive_state")
        if not isinstance(raw, list) or not raw:
            raise ValueError(f"line {line_no} requires a non-empty cognitive_state list")
        records = []
        for index, rec in enumerate(raw):
            if not isinstance(rec, dict): raise ValueError(f"cognitive_state[{index}] at line {line_no} must be an object")
            typ, value = rec.get("type_id"), rec.get("text")
            if isinstance(typ, bool) or not isinstance(typ, int) or not 0 <= typ < context_types:
                raise ValueError(f"cognitive_state[{index}] at line {line_no} has invalid type_id")
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"cognitive_state[{index}] at line {line_no} requires non-empty text")
            records.append({"type_id": typ, "text": value.strip()})
        docs.append({"id": doc_id, "text": text, "records": records})
        canonical.append({"id": doc_id, "text": text, "cognitive_state": records})
    if len(docs) < 2: raise ValueError("at least two LCSI documents are required")
    fingerprint = hashlib.sha256(json.dumps(sorted(canonical, key=lambda x:x["id"]),
        ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
    return docs, fingerprint


def split_lcsi_documents(documents, *, validation_fraction=0.1, seed=17):
    """Split duplicate target documents together; repeated state facts may be shared features.

    Repeated generic state records (for example, a standing policy) are common in
    real corpora. Treating each shared record as a union edge can connect an entire
    corpus into one group and make validation impossible. Target-text duplicates
    are grouped here; unseen-state generalization belongs in a separate benchmark.
    """
    if len(documents) < 2:
        raise ValueError("at least two LCSI documents are required for a split")
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must be strictly between zero and one")
    parent = list(range(len(documents)))

    def find(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(left, right):
        left, right = find(left), find(right)
        if left != right:
            parent[right] = left

    target_owners = {}
    state_owners = {}
    for index, document in enumerate(documents):
        target = " ".join(unicodedata.normalize("NFKC", document["text"]).split()).casefold()
        target_key = hashlib.sha256(target.encode("utf-8")).hexdigest()

        # Duplicate targets must stay together.
        if target_key in target_owners:
            union(index, target_owners[target_key])
        else:
            target_owners[target_key] = index

        # Cross-role duplicates (one document's target reused as another
        # document's state record) can leak target content across the split.
        # Repeated state records alone are common shared context and must not
        # union otherwise independent documents into one giant component.
        for prior_index in state_owners.get(target_key, ()):
            union(index, prior_index)
        for record in document["records"]:
            normalized = " ".join(
                unicodedata.normalize("NFKC", record["text"]).split()
            ).casefold()
            state_key = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
            if state_key in target_owners:
                union(index, target_owners[state_key])
            state_owners.setdefault(state_key, []).append(index)

    groups = {}
    for index, document in enumerate(documents):
        groups.setdefault(find(index), []).append(document)
    if len(groups) < 2:
        raise ValueError("at least two independent target content groups are required")
    ranked = sorted(
        groups.values(),
        key=lambda group: hashlib.sha256(
            f"{seed}\\0{min(item['id'] for item in group)}".encode("utf-8")
        ).digest(),
    )
    validation_count = max(1, min(len(ranked) - 1, round(len(ranked) * validation_fraction)))
    validation_ids = {
        item["id"] for group in ranked[:validation_count] for item in group
    }
    train = sorted(
        (item for item in documents if item["id"] not in validation_ids),
        key=lambda item: item["id"],
    )
    validation = sorted(
        (item for item in documents if item["id"] in validation_ids),
        key=lambda item: item["id"],
    )
    return train, validation


class TypedLCSIDataset(Dataset):
    def __init__(self, documents, *, tokenizer, max_seq_len, max_state_records, max_state_tokens):
        if max_seq_len < 2 or max_state_records <= 0 or max_state_tokens <= 0:
            raise ValueError("sequence and LCSI record/token limits must be positive")
        self.items = []
        for doc in documents:
            text_ids = tokenizer.encode(doc["text"], add_bos=True, add_eos=True)
            records = []
            for rec in doc["records"][:max_state_records]:
                ids = tokenizer.encode(rec["text"], add_bos=True, add_eos=True)[:max_state_tokens]
                if ids: records.append((rec["type_id"], ids))
            if not records: raise ValueError(f"document {doc['id']} has no encodable state records")
            start = 0
            while start < len(text_ids)-1:
                block = text_ids[start:start+max_seq_len]
                if len(block) >= 2: self.items.append((doc["id"], block, records))
                start += max_seq_len-1
        if not self.items: raise ValueError("LCSI corpus produced no next-token training blocks")
    def __len__(self): return len(self.items)
    def __getitem__(self, index):
        doc_id, tokens, records = self.items[index]
        return {"document_id":doc_id, "input_ids":torch.tensor(tokens,dtype=torch.long), "records":records}


def collate_typed_lcsi(
    samples, *, pad_token_id=ByteTokenizer.PAD,
    cognitive_state_mode="cross_attention", include_document_ids=False,
 ):
    if not samples: raise ValueError("cannot collate an empty LCSI batch")
    b=len(samples); tw=max(x["input_ids"].numel() for x in samples)
    rw=max(len(x["records"]) for x in samples)
    sw=max(len(t) for x in samples for _,t in x["records"])
    ids=torch.full((b,tw),pad_token_id,dtype=torch.long)
    labels=torch.full((b,tw),-100,dtype=torch.long)
    text_mask=torch.zeros((b,tw),dtype=torch.long)
    state_ids=torch.full((b,rw,sw),pad_token_id,dtype=torch.long)
    state_types=torch.zeros((b,rw,sw),dtype=torch.long)
    state_mask=torch.zeros((b,rw,sw),dtype=torch.long)
    for row,sample in enumerate(samples):
        text=sample["input_ids"]; n=text.numel()
        ids[row,:n]=text; labels[row,:n]=text; text_mask[row,:n]=1
        for j,(typ,tokens) in enumerate(sample["records"]):
            m=len(tokens); state_ids[row,j,:m]=torch.tensor(tokens,dtype=torch.long)
            state_types[row,j,:m]=typ; state_mask[row,j,:m]=1
    batch = {"input_ids":ids,"labels":labels,"attention_mask":text_mask,
        "cognitive_state_input_ids":state_ids,"cognitive_state_type_ids":state_types,
        "cognitive_state_attention_mask":state_mask,"cognitive_state_mode":cognitive_state_mode}
    if include_document_ids:
        batch["document_ids"] = [sample["document_id"] for sample in samples]
    return batch


def build_lcsi_dataloaders(source, *, tokenizer, batch_size, max_seq_len,
    max_state_records=8, max_state_tokens=128, context_types=8,
    validation_fraction=0.1, seed=17, cognitive_state_mode="cross_attention"):
    if batch_size<=0: raise ValueError("batch_size must be positive")
    if cognitive_state_mode not in ("pooled","cross_attention"): raise ValueError("unsupported cognitive_state_mode")
    docs,fingerprint=load_lcsi_documents(source,context_types=context_types)
    train_docs,val_docs=split_lcsi_documents(
        docs,validation_fraction=validation_fraction,seed=seed
    )
    train_ids={x["id"] for x in train_docs}; val_ids={x["id"] for x in val_docs}
    opts=dict(tokenizer=tokenizer,max_seq_len=max_seq_len,max_state_records=max_state_records,max_state_tokens=max_state_tokens)
    train_ds=TypedLCSIDataset(train_docs,**opts)
    val_ds=TypedLCSIDataset(val_docs,**opts)
    gen=torch.Generator().manual_seed(seed)
    def collate(rows): return collate_typed_lcsi(rows,cognitive_state_mode=cognitive_state_mode)
    train=DataLoader(train_ds,batch_size=batch_size,shuffle=True,generator=gen,collate_fn=collate,num_workers=0)
    val=DataLoader(val_ds,batch_size=batch_size,shuffle=False,collate_fn=collate,num_workers=0)
    manifest={"schema":"adgi-lcsi-typed-corpus-v1","corpus_fingerprint":fingerprint,
        "document_count":len(docs),"train_document_ids":sorted(train_ids),"validation_document_ids":sorted(val_ids),
        "train_block_count":len(train_ds),"validation_block_count":len(val_ds),
        "tokenizer":getattr(tokenizer,"tokenizer_id","unknown"),"max_seq_len":max_seq_len,
        "max_state_records":max_state_records,"max_state_tokens":max_state_tokens,
        "context_types":context_types,"cognitive_state_mode":cognitive_state_mode,
        "seed":seed,"validation_fraction":validation_fraction,"typed_state_records":True}
    return train,val,manifest
