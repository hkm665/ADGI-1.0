from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from adgi.native_data import corpus_fingerprint, load_text_documents


def record(**overrides):
    row = {
        "id": "source-doc-1",
        "text": "Pinned technical source document with provenance.",
        "acquisition_ref": "SRC-EXAMPLE@1.0:docs/topic.html",
        "license_status": "cc0",
        "license_ref": "https://example.test/license",
        "collected_at": "2026-12-24T00:00:00Z",
        "language": "en",
        "domain": "database",
        "source_id": "SRC-EXAMPLE",
        "source_version": "1.0",
        "source_document_path": "docs/topic.html",
        "source_content_sha256": "a" * 64,
        "source_archive_sha256": "b" * 64,
        "source_corpus_id": "ADGI-EXAMPLE-CORPUS-1",
        "split_family_id": "SRC-EXAMPLE:docs/topic.html",
    }
    row.update(overrides)
    return row


class NativeDataSourceIdentityTests(unittest.TestCase):
    def _load(self, rows):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "corpus.jsonl"
            path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
            return load_text_documents(path)

    def test_jsonl_source_identity_is_preserved_in_text_document(self):
        document = self._load([record()])[0]
        self.assertEqual(document.source_id, "SRC-EXAMPLE")
        self.assertEqual(document.source_version, "1.0")
        self.assertEqual(document.source_document_path, "docs/topic.html")
        self.assertEqual(document.source_content_sha256, "a" * 64)
        self.assertEqual(document.source_archive_sha256, "b" * 64)
        self.assertEqual(document.source, "docs/topic.html")
        self.assertEqual(document.acquisition_ref, "SRC-EXAMPLE@1.0:docs/topic.html")

    def test_source_archive_hash_changes_corpus_fingerprint(self):
        first = self._load([record(source_archive_sha256="b" * 64)])
        second = self._load([record(source_archive_sha256="c" * 64)])
        self.assertNotEqual(corpus_fingerprint(first), corpus_fingerprint(second))

    def test_source_content_hash_changes_corpus_fingerprint(self):
        first = self._load([record(source_content_sha256="a" * 64)])
        second = self._load([record(source_content_sha256="d" * 64)])
        self.assertNotEqual(corpus_fingerprint(first), corpus_fingerprint(second))

    def test_incomplete_source_identity_is_rejected(self):
        row = record()
        del row["source_archive_sha256"]
        with self.assertRaises(ValueError):
            self._load([row])

    def test_invalid_source_hash_is_rejected(self):
        with self.assertRaises(ValueError):
            self._load([record(source_content_sha256="not-a-sha")])

    def test_traversal_source_path_is_rejected(self):
        with self.assertRaises(ValueError):
            self._load([record(source_document_path="../outside.txt")])


if __name__ == "__main__":
    unittest.main()
