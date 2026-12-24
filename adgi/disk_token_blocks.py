"""Immutable disk-backed token blocks for ADGI causal pretraining."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import struct
import tempfile
from pathlib import Path

try:
    import torch
    from torch.utils.data import Dataset
except ImportError:
    torch = None
    Dataset = object


class DiskBackedTokenBlockDataset(Dataset):
    """Build token blocks incrementally and expose them through file-backed tensors.

    The cache is content-addressed by corpus/tokenizer/sequence contracts. It stores
    int32 token IDs and uint64 (offset,length) pairs, so Python memory grows with
    neither token count nor block count. The caller still owns source-document
    ingestion and split construction; this class only removes in-memory token blocks.
    """

    SCHEMA = "adgi-disk-token-block-cache-v1"

    def __init__(self, documents, *, tokenizer, max_seq_len, cache_dir, corpus_fingerprint):
        if torch is None:
            raise RuntimeError("PyTorch is required for disk-backed token blocks")
        if max_seq_len < 2:
            raise ValueError("max_seq_len must be at least two")
        if struct.pack("=I", 1) != struct.pack("<I", 1):
            raise RuntimeError("disk-backed token cache requires a little-endian host")
        self.root = Path(cache_dir)
        self.root.mkdir(parents=True, exist_ok=True)
        self.contract = {
            "schema": self.SCHEMA,
            "corpus_fingerprint": str(corpus_fingerprint),
            "tokenizer": getattr(tokenizer, "tokenizer_id", "byte-utf8-v1"),
            "vocab_size": int(tokenizer.vocab_size),
            "max_seq_len": int(max_seq_len),
            "stride": int(max_seq_len - 1),
            "token_dtype": "int32-le",
            "offset_dtype": "uint64-le",
        }
        encoded = json.dumps(self.contract, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        self.fingerprint = hashlib.sha256(encoded.encode("utf-8")).hexdigest()
        self.path = self.root / self.fingerprint
        if not self.path.exists():
            self._build(documents, tokenizer, max_seq_len)
        self._open()

    @staticmethod
    def _sha256(path):
        digest = hashlib.sha256()
        with open(path, "rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

    def _build(self, documents, tokenizer, max_seq_len):
        temp = Path(tempfile.mkdtemp(prefix=".adgi-token-cache-", dir=self.root))
        token_file, index_file = temp / "tokens.i32", temp / "offsets.u64"
        block_count = token_count = 0
        try:
            with open(token_file, "wb") as tokens, open(index_file, "wb") as offsets:
                for document in documents:
                    ids = tokenizer.encode(document.text, add_bos=True, add_eos=True)
                    start = 0
                    while start < len(ids) - 1:
                        block = ids[start:start + max_seq_len]
                        if len(block) >= 2:
                            offsets.write(struct.pack("<QQ", token_count, len(block)))
                            tokens.write(struct.pack("<" + "i" * len(block), *block))
                            token_count += len(block)
                            block_count += 1
                        start += max_seq_len - 1
                tokens.flush()
                offsets.flush()
                os.fsync(tokens.fileno())
                os.fsync(offsets.fileno())
            if block_count == 0:
                raise ValueError("documents produced no next-token training blocks")
            manifest = {
                **self.contract,
                "block_count": block_count,
                "token_count": token_count,
                "tokens_sha256": self._sha256(token_file),
                "offsets_sha256": self._sha256(index_file),
            }
            with open(temp / "manifest.json", "w", encoding="utf-8") as stream:
                json.dump(manifest, stream, sort_keys=True, separators=(",", ":"))
                stream.flush()
                os.fsync(stream.fileno())
            try:
                os.rename(temp, self.path)
            except FileExistsError:
                shutil.rmtree(temp, ignore_errors=True)
        except Exception:
            shutil.rmtree(temp, ignore_errors=True)
            raise

    def _open(self):
        try:
            with open(self.path / "manifest.json", "r", encoding="utf-8") as stream:
                manifest = json.load(stream)
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError("disk token cache manifest is missing or invalid") from exc
        if any(manifest.get(key) != value for key, value in self.contract.items()):
            raise ValueError("disk token cache contract mismatch")
        blocks, tokens = manifest.get("block_count"), manifest.get("token_count")
        if (isinstance(blocks, bool) or not isinstance(blocks, int) or blocks <= 0
                or isinstance(tokens, bool) or not isinstance(tokens, int) or tokens <= 0):
            raise ValueError("disk token cache dimensions are invalid")
        token_path, index_path = self.path / "tokens.i32", self.path / "offsets.u64"
        if token_path.stat().st_size != tokens * 4 or index_path.stat().st_size != blocks * 16:
            raise ValueError("disk token cache file size mismatch")
        if self._sha256(token_path) != manifest.get("tokens_sha256"):
            raise ValueError("disk token cache token checksum mismatch")
        if self._sha256(index_path) != manifest.get("offsets_sha256"):
            raise ValueError("disk token cache index checksum mismatch")
        self.manifest = manifest
        self._count = blocks
        self._tokens = torch.from_file(str(token_path), shared=False, size=tokens, dtype=torch.int32)
        self._offsets = torch.from_file(
            str(index_path), shared=False, size=blocks * 2, dtype=torch.int64
        ).view(blocks, 2)

    def __len__(self):
        return self._count

    def __getitem__(self, index):
        if isinstance(index, bool) or not isinstance(index, int):
            raise TypeError("token block index must be an integer")
        if index < 0:
            index += self._count
        if index < 0 or index >= self._count:
            raise IndexError(index)
        offset, length = (int(value) for value in self._offsets[index].tolist())
        return self._tokens[offset:offset + length].to(dtype=torch.long).clone()
