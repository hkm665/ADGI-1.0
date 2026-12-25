"""Disk-backed connected-component grouping for native corpus identities.

This module supplies a small SQLite disjoint-set primitive. It deliberately
knows nothing about shard formats or split thresholds; callers define which
document pairs are related and independently verify the resulting grouping.
"""
from __future__ import annotations

import hashlib
import sqlite3


IDENTITY_FIELDS = ("source_document_id", "document_family_id", "canonical_url")
IDENTITY_ALGORITHM = "connected-components-v1"


class DiskBackedDocumentGroups:
    """SQLite-backed disjoint set with deterministic component fingerprints."""

    def __init__(self, connection: sqlite3.Connection):
        self.db = connection
        self._compressed = False
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS corpus_group_nodes ("
            "document_id TEXT PRIMARY KEY, parent_id TEXT NOT NULL, "
            "component_size INTEGER NOT NULL CHECK(component_size > 0))"
        )
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS corpus_group_identity_keys ("
            "namespace TEXT NOT NULL, identity_value TEXT NOT NULL, "
            "first_document_id TEXT NOT NULL, "
            "PRIMARY KEY(namespace, identity_value))"
        )
        self.db.execute(
            "CREATE INDEX IF NOT EXISTS corpus_group_parent "
            "ON corpus_group_nodes(parent_id)"
        )

    def add_document(self, document_id: str) -> None:
        if not isinstance(document_id, str) or not document_id:
            raise ValueError("document_id must be non-empty text")
        self._compressed = False
        self.db.execute(
            "INSERT INTO corpus_group_nodes(document_id, parent_id, component_size) "
            "VALUES (?, ?, 1)",
            (document_id, document_id),
        )

    def find(self, document_id: str) -> str:
        row = self.db.execute(
            "SELECT parent_id FROM corpus_group_nodes WHERE document_id = ?",
            (document_id,),
        ).fetchone()
        if row is None:
            raise KeyError(f"unknown document_id: {document_id}")
        path = [document_id]
        parent = row[0]
        while parent != path[-1]:
            path.append(parent)
            found = self.db.execute(
                "SELECT parent_id FROM corpus_group_nodes WHERE document_id = ?",
                (parent,),
            ).fetchone()
            if found is None:
                raise RuntimeError("disk-backed disjoint-set parent is missing")
            parent = found[0]
        root = parent
        if len(path) > 1:
            self.db.executemany(
                "UPDATE corpus_group_nodes SET parent_id = ? WHERE document_id = ?",
                ((root, item) for item in path[:-1]),
            )
        return root

    def union(self, left: str, right: str) -> str:
        self._compressed = False
        left_root = self.find(left)
        right_root = self.find(right)
        if left_root == right_root:
            return left_root
        left_row = self.db.execute(
            "SELECT component_size FROM corpus_group_nodes WHERE document_id = ?",
            (left_root,),
        ).fetchone()
        right_row = self.db.execute(
            "SELECT component_size FROM corpus_group_nodes WHERE document_id = ?",
            (right_root,),
        ).fetchone()
        left_size, right_size = left_row[0], right_row[0]
        # Union by size; lexical tie-breaking keeps tree shape reproducible.
        if left_size < right_size or (
            left_size == right_size and left_root.encode("utf-8") > right_root.encode("utf-8")
        ):
            left_root, right_root = right_root, left_root
            left_size, right_size = right_size, left_size
        self.db.execute(
            "UPDATE corpus_group_nodes SET parent_id = ? WHERE document_id = ?",
            (left_root, right_root),
        )
        self.db.execute(
            "UPDATE corpus_group_nodes SET component_size = ? WHERE document_id = ?",
            (left_size + right_size, left_root),
        )
        return left_root

    def connect_identity(self, namespace: str, identity_value: str, document_id: str) -> None:
        if namespace not in IDENTITY_FIELDS:
            raise ValueError(f"unsupported provenance identity namespace: {namespace}")
        if not isinstance(identity_value, str) or not identity_value.strip():
            raise ValueError("provenance identity values must be non-empty strings")
        if len(identity_value) > 4096:
            raise ValueError("provenance identity value exceeds 4096 characters")
        value = identity_value.strip()
        row = self.db.execute(
            "SELECT first_document_id FROM corpus_group_identity_keys "
            "WHERE namespace = ? AND identity_value = ?",
            (namespace, value),
        ).fetchone()
        if row is None:
            self.db.execute(
                "INSERT INTO corpus_group_identity_keys(namespace, identity_value, first_document_id) "
                "VALUES (?, ?, ?)",
                (namespace, value, document_id),
            )
        else:
            self.union(document_id, row[0])

    def compress_all(self) -> None:
        """Flatten every parent chain before component enumeration/fingerprinting."""
        cursor = self.db.execute("SELECT document_id FROM corpus_group_nodes")
        for (document_id,) in cursor:
            self.find(document_id)
        self._compressed = True

    def component_digest(self, root_id: str) -> tuple[str, int]:
        """Hash sorted component IDs using 8-byte big-endian length prefixes.

        Call compress_all() once before enumerating many components. The
        resulting membership query touches only this component's rows.
        """
        if not self._compressed:
            self.compress_all()
        root = self.find(root_id)
        members = self.db.execute(
            "SELECT document_id FROM corpus_group_nodes "
            "WHERE parent_id = ? OR document_id = ? "
            "ORDER BY CAST(document_id AS BLOB)",
            (root, root),
        )
        digest = hashlib.sha256()
        count = 0
        for (document_id,) in members:
            encoded = document_id.encode("utf-8")
            digest.update(len(encoded).to_bytes(8, "big"))
            digest.update(encoded)
            count += 1
        if count == 0:
            raise RuntimeError("cannot fingerprint an empty document component")
        return digest.hexdigest(), count

    def iter_component_roots(self):
        """Yield component roots in stable root-ID order with bounded memory."""
        self.compress_all()
        cursor = self.db.execute(
            "SELECT DISTINCT parent_id FROM corpus_group_nodes ORDER BY CAST(parent_id AS BLOB)"
        )
        for (root,) in cursor:
            yield root
