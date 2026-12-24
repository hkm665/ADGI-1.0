from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from scripts.build_technical_source_review_queue import ReviewQueueError, build_review_queue


def make_fixture(root: Path, texts: list[str] | None = None):
    texts = texts or [
        "Database Query Planning\n" + ("Use EXPLAIN QUERY PLAN to inspect index selection and query execution behavior. " * 8),
        "Database Query Planning\n" + ("Use EXPLAIN QUERY PLAN to inspect index selection and query execution behavior. " * 8),
    ]
    raw = root / "raw"
    normalized = root / "normalized"
    output = root / "queue"
    raw.mkdir()
    normalized.mkdir()
    sources = []
    records = []
    for index, (sid, version, name) in enumerate([
        ("SRC-SQLITE", "3.50.4", "sqlite"),
        ("SRC-POSTGRESQL", "REL_18_1", "postgres"),
    ]):
        payload = f"source document {index}".encode()
        digest = hashlib.sha256(payload).hexdigest()
        archive_hash = hashlib.sha256((sid + "-archive").encode()).hexdigest()
        source_root = raw / sid
        source_root.mkdir()
        (source_root / "source-manifest.json").write_text(json.dumps({
            "source_id": sid, "source_version": version, "publisher": name,
            "catalog_url": "https://example.test/docs",
            "source_ref": "pinned-ref", "archive_sha256": archive_hash,
            "license_name": "Example License",
            "license_evidence_url": "https://example.test/license",
            "catalog_license_url": "https://example.test/license",
            "license_scope_note": "review each file",
            "files": [{"relative_path": "docs/topic.txt", "bytes": len(payload), "sha256": digest}],
        }), encoding="utf-8")
        sources.append({"source_id": sid, "source_version": version, "archive_sha256": archive_hash})
        records.append({
            "id": f"{sid}:doc{index}", "text": texts[index],
            "source_id": sid, "source_document_path": "docs/topic.txt", "source_version": version,
            "acquisition_ref": f"{sid}@{version}:docs/topic.txt",
            "source_corpus_id": "ADGI-TECH-DOCS-TEST",
            "split_family_id": f"{sid}:docs/topic.txt",
            "source_archive_sha256": archive_hash, "source_content_sha256": digest,
            "license_status": "unknown", "license_ref": "https://example.test/license",
            "training_eligibility": "not_approved",
            "provenance": {"source_id": sid, "content_hash": digest},
        })
    (raw / "acquisition-manifest.json").write_text(json.dumps({
        "status": "acquired_pending_normalization_review", "sources": sources,
    }), encoding="utf-8")
    (normalized / "normalization-manifest.json").write_text(json.dumps({
        "status": "normalized_pending_rights_review_and_quality_review",
        "normalized_document_count": len(records), "training_eligibility": "NOT_APPROVED",
    }), encoding="utf-8")
    (normalized / "normalized_documents.pending_review.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in records), encoding="utf-8"
    )
    return raw, normalized, output


class TechnicalSourceReviewQueueTests(unittest.TestCase):
    def test_builds_pending_per_document_queue_and_exact_duplicate_candidates(self):
        with tempfile.TemporaryDirectory() as temp:
            raw, normalized, output = make_fixture(Path(temp))
            manifest = build_review_queue(raw, normalized, output)
            self.assertEqual(manifest["document_count"], 2)
            self.assertEqual(manifest["exact_duplicate_group_count"], 1)
            self.assertEqual(manifest["exact_duplicate_document_count"], 2)
            self.assertEqual(manifest["training_eligibility"], "NOT_APPROVED")
            rows = [json.loads(line) for line in
                    (output / "technical_source_review_queue.pending.jsonl").read_text().splitlines()]
            self.assertEqual(len(rows), 2)
            for row in rows:
                self.assertEqual(row["per_file_license_status"], "unknown")
                self.assertIsNone(row["rights_review"]["decision"])
                self.assertIsNone(row["content_review"]["decision"])
                self.assertEqual(row["verification_status"], "not_run")
                self.assertEqual(row["split_assignment_status"], "not_assigned")
                self.assertEqual(row["training_eligibility"], "not_approved")
                self.assertTrue(row["duplicate_review"]["exact_duplicate_group"])

    def test_archive_hash_mismatch_fails_closed(self):
        with tempfile.TemporaryDirectory() as temp:
            raw, normalized, output = make_fixture(Path(temp))
            path = raw / "SRC-SQLITE/source-manifest.json"
            value = json.loads(path.read_text())
            value["archive_sha256"] = "0" * 64
            path.write_text(json.dumps(value))
            with self.assertRaises(ReviewQueueError):
                build_review_queue(raw, normalized, output)

    def test_source_file_hash_mismatch_fails_closed(self):
        with tempfile.TemporaryDirectory() as temp:
            raw, normalized, output = make_fixture(Path(temp))
            path = normalized / "normalized_documents.pending_review.jsonl"
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            rows[0]["source_content_sha256"] = "0" * 64
            path.write_text("".join(json.dumps(row) + "\n" for row in rows))
            with self.assertRaises(ReviewQueueError):
                build_review_queue(raw, normalized, output)

    def test_training_approved_input_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            raw, normalized, output = make_fixture(Path(temp))
            path = normalized / "normalization-manifest.json"
            value = json.loads(path.read_text())
            value["training_eligibility"] = "APPROVED"
            path.write_text(json.dumps(value))
            with self.assertRaises(ReviewQueueError):
                build_review_queue(raw, normalized, output)

    def test_duplicate_group_is_not_automatically_merged(self):
        with tempfile.TemporaryDirectory() as temp:
            raw, normalized, output = make_fixture(Path(temp))
            build_review_queue(raw, normalized, output)
            duplicates = json.loads(
                (output / "technical_source_exact_duplicate_candidates.json").read_text()
            )
            self.assertEqual(len(duplicates), 1)
            self.assertFalse(duplicates[0]["automatic_merge"])
            self.assertEqual(duplicates[0]["review_status"], "pending")


if __name__ == "__main__":
    unittest.main()
