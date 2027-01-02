"""Disk-backed exact identity index for normalized UTF-8 document spools."""
from __future__ import annotations

from pathlib import Path
import sqlite3


class DiskBackedIdentityIndex:
    """Deduplicate normalized byte streams without storing them in SQLite.

    SQLite stores SHA-256, byte length, collision ordinal, split and byte offset.
    Candidate identities sharing digest and length are compared byte-for-byte
    against a disk spool before being treated as duplicates.
    """

    def __init__(
        self,
        connection: sqlite3.Connection,
        spool_path: str | Path,
        *,
        train_fraction: float = 0.8,
        validation_fraction: float = 0.1,
        chunk_size: int = 65536,
    ):
        if not (
            0 < train_fraction < 1
            and 0 < validation_fraction < 1
            and train_fraction + validation_fraction < 1
        ):
            raise ValueError("split fractions must be positive and sum to less than one")
        if chunk_size < 1:
            raise ValueError("chunk_size must be positive")
        self.db = connection
        self.path = Path(spool_path)
        self.chunk_size = chunk_size
        self.train_fraction = train_fraction
        self.validation_fraction = validation_fraction
        self.handle = self.path.open("w+b")
        self.db.execute(
            """CREATE TABLE IF NOT EXISTS content_identities (
                digest TEXT NOT NULL,
                byte_length INTEGER NOT NULL,
                collision_ordinal INTEGER NOT NULL,
                split TEXT NOT NULL,
                byte_offset INTEGER NOT NULL,
                PRIMARY KEY (digest, byte_length, collision_ordinal)
            )"""
        )

    def _same_bytes(self, candidate, offset: int, byte_length: int) -> bool:
        candidate.seek(0)
        self.handle.seek(offset)
        remaining = byte_length
        while remaining:
            size = min(self.chunk_size, remaining)
            left = candidate.read(size)
            right = self.handle.read(size)
            if len(left) != size or left != right:
                return False
            remaining -= size
        return candidate.read(1) == b""

    def _split_for_digest(self, digest: str) -> str:
        value = int(digest[:16], 16) % 10_000
        if value < int(self.train_fraction * 10_000):
            return "train"
        if value < int((self.train_fraction + self.validation_fraction) * 10_000):
            return "validation"
        return "test"

    def resolve(self, normalized_spool, digest: str, byte_length: int) -> tuple[str, bool]:
        """Return (split, was_existing_exact_identity)."""
        if len(digest) != 64 or any(ch not in "0123456789abcdef" for ch in digest):
            raise ValueError("digest must be a lowercase SHA-256 hex string")
        if byte_length < 0:
            raise ValueError("byte_length must be non-negative")
        normalized_spool.seek(0)
        candidates = self.db.execute(
            """SELECT collision_ordinal, split, byte_offset
               FROM content_identities
               WHERE digest = ? AND byte_length = ?
               ORDER BY collision_ordinal""",
            (digest, byte_length),
        ).fetchall()
        for _ordinal, split, offset in candidates:
            if self._same_bytes(normalized_spool, offset, byte_length):
                normalized_spool.seek(0)
                return split, True

        ordinal = 0 if not candidates else candidates[-1][0] + 1
        # Validate the complete candidate before mutating the append-only store.
        normalized_spool.seek(0)
        remaining = byte_length
        while remaining:
            chunk = normalized_spool.read(min(self.chunk_size, remaining))
            if not chunk:
                raise ValueError("normalized spool ended before byte_length")
            remaining -= len(chunk)
        if normalized_spool.read(1):
            raise ValueError("normalized spool contains more bytes than byte_length")

        offset = self.handle.seek(0, 2)
        normalized_spool.seek(0)
        remaining = byte_length
        while remaining:
            chunk = normalized_spool.read(min(self.chunk_size, remaining))
            if not chunk:
                raise ValueError("normalized spool changed while being indexed")
            self.handle.write(chunk)
            remaining -= len(chunk)
        self.handle.flush()
        split = self._split_for_digest(digest)
        self.db.execute(
            """INSERT INTO content_identities
               (digest, byte_length, collision_ordinal, split, byte_offset)
               VALUES (?, ?, ?, ?, ?)""",
            (digest, byte_length, ordinal, split, offset),
        )
        normalized_spool.seek(0)
        return split, False

    def close(self):
        if not self.handle.closed:
            self.handle.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
