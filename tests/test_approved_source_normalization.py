from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from scripts.normalize_approved_technical_sources import (
    NormalizationError,
    normalize_acquisition,
    normalize_document,
)


def write_fixture(root: Path, payload: bytes = b"<html><body><h1>SQLite SELECT</h1><p>Use a query planner to inspect indexes and constraints. This is a sufficiently long technical paragraph for normalization.</p></body></html>", filename: str = "select.html") -> Path:
    source_id = "SRC-SQLITE"
    source_root = root / source_id
    docs = source_root / "docs"
    docs.mkdir(parents=True)
    source_file = docs / filename
    source_file.write_bytes(payload)
    digest = hashlib.sha256(payload).hexdigest()
    archive_hash = "a" * 64
    source_manifest = {
        "source_id": source_id,
        "source_version": "3.50.4",
        "source_ref": "sqlite tag pinned",
        "archive_url": "https://www.sqlite.org/2025/sqlite-doc-3500400.zip",
        "catalog_url": "https://www.sqlite.org/docs.html",
        "archive_sha256": archive_hash,
        "license_evidence_url": "https://www.sqlite.org/copyright.html",
        "files": [{
            "relative_path": f"docs/{filename}",
            "bytes": len(payload),
            "sha256": digest,
        }],
    }
    (source_root / "source-manifest.json").write_text(
        json.dumps(source_manifest), encoding="utf-8"
    )
    acquisition = {
        "created_at": "2026-12-24T00:00:00+00:00",
        "status": "acquired_pending_normalization_review",
        "sources": [{
            "source_id": source_id,
            "archive_sha256": archive_hash,
        }],
    }
    (root / "acquisition-manifest.json").write_text(
        json.dumps(acquisition), encoding="utf-8"
    )
    return source_file


class ApprovedSourceNormalizationTests(unittest.TestCase):
    def test_html_markup_and_script_content_are_removed(self):
        text = normalize_document(
            b"<html><script>do_not_keep()</script><h1>Title</h1><p>A &amp; B are related.</p></html>"
        )
        self.assertIn("Title", text)
        self.assertIn("A & B are related.", text)
        self.assertNotIn("do_not_keep", text)
        self.assertNotIn("<p>", text)

    def test_block_markup_uses_real_newlines(self):
        text = normalize_document(
            b"<h1>Title</h1><p>First line</p><p>Second line</p>",
            format_hint=".html",
        )
        self.assertIn("\n", text)
        self.assertNotIn("\\n", text)
        self.assertIn("First line", text)
        self.assertIn("Second line", text)

    def test_plain_text_and_sql_preserve_angle_brackets_and_line_breaks(self):
        payload = b"-- keep <literal>\nSELECT value FROM sample WHERE left_value < right_value AND right_value > 0;\n"
        for format_hint in (".txt", ".sql"):
            with self.subTest(format_hint=format_hint):
                text = normalize_document(payload, format_hint=format_hint)
                self.assertIn("<literal>", text)
                self.assertIn("left_value < right_value", text)
                self.assertIn("right_value > 0", text)
                self.assertIn("\n", text)
                self.assertNotIn("\\n", text)

    def test_sqlite_nosearch_navigation_is_removed_but_body_remains(self):
        text = normalize_document(
            b"<body><div class='nosearch'><ul><li>Home<li>Documentation<img src='x'/></ul></div>"
            b"<h1>Query Planning</h1><p>Use EXPLAIN QUERY PLAN to inspect index usage.</p></body>"
        )
        self.assertNotIn("Home", text)
        self.assertNotIn("Documentation", text)
        self.assertIn("Query Planning", text)
        self.assertIn("EXPLAIN QUERY PLAN", text)

    def test_sgml_custom_entities_are_preserved_as_text(self):
        text = normalize_document(
            b"<chapter><title>Database</title><para>Use &productname; with care and test the behavior.</para></chapter>"
        )
        self.assertIn("Database", text)
        self.assertIn("&productname;", text)

    def test_normalization_preserves_source_hash_and_blocks_training(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "raw"
            root.mkdir()
            write_fixture(root)
            output = Path(temp) / "normalized"
            result = normalize_acquisition(root, output)
            self.assertEqual(result["status"], "normalized_pending_rights_review_and_quality_review")
            self.assertEqual(result["normalized_document_count"], 1)
            self.assertEqual(result["training_eligibility"], "NOT_APPROVED")
            self.assertEqual(result["training_status"], "NOT_TRAINED")
            self.assertIsNone(result["model_checkpoint"])
            record = json.loads((output / result["output_file"]).read_text().splitlines()[0])
            self.assertEqual(record["license_status"], "unknown")
            self.assertEqual(record["review_status"], "pending")
            self.assertEqual(record["verification_status"], "not_run")
            self.assertEqual(record["split_assignment_status"], "not_assigned")
            self.assertEqual(record["training_eligibility"], "not_approved")
            self.assertEqual(record["source_id"], "SRC-SQLITE")
            self.assertEqual(record["source_version"], "3.50.4")
            self.assertEqual(record["source_document_path"], "docs/select.html")
            self.assertEqual(record["source_corpus_id"], "ADGI-TECH-DOCS-SQLITE-3.50.4-POSTGRESQL-REL_18_1")
            self.assertEqual(record["split_family_id"], "SRC-SQLITE:docs/select.html")
            self.assertEqual(record["acquisition_ref"], "SRC-SQLITE@3.50.4:docs/select.html")
            self.assertEqual(record["collected_at"], "2026-12-24T00:00:00+00:00")
            self.assertIn("\n", record["text"])
            self.assertNotIn("\\n", record["text"])
            self.assertEqual(record["provenance"]["content_hash"],
                             hashlib.sha256((root / "SRC-SQLITE/docs/select.html").read_bytes()).hexdigest())


    def test_normalize_acquisition_uses_plain_text_mode_for_sql_files(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "raw"
            root.mkdir()
            payload = b"-- literal markup-looking text <keep>\nSELECT value FROM sample WHERE a < b AND b > c;\n"
            write_fixture(root, payload, filename="query.sql")
            output = Path(temp) / "normalized"
            result = normalize_acquisition(root, output)
            record = json.loads((output / result["output_file"]).read_text().splitlines()[0])
            self.assertIn("<keep>", record["text"])
            self.assertIn("a < b", record["text"])
            self.assertIn("b > c", record["text"])
            self.assertIn("\n", record["text"])
            self.assertEqual(record["normalization"]["version"], "1.0.1")

    def test_tampered_source_file_fails_hash_validation(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "raw"
            root.mkdir()
            source_file = write_fixture(root)
            source_file.write_text("changed after acquisition", encoding="utf-8")
            with self.assertRaises(NormalizationError):
                normalize_acquisition(root, Path(temp) / "out")

    def test_unsafe_source_path_fails_closed(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "raw"
            root.mkdir()
            source_file = write_fixture(root)
            manifest_path = root / "SRC-SQLITE/source-manifest.json"
            manifest = json.loads(manifest_path.read_text())
            manifest["files"][0]["relative_path"] = "docs/../../outside.html"
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaises(NormalizationError):
                normalize_acquisition(root, Path(temp) / "out")

    def test_missing_acquisition_manifest_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaises(NormalizationError):
                normalize_acquisition(Path(temp), Path(temp) / "out")


if __name__ == "__main__":
    unittest.main()
