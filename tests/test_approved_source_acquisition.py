from __future__ import annotations

import io
import json
import tarfile
import tempfile
import unittest
import zipfile
from pathlib import Path

from scripts.acquire_approved_technical_sources import (
    AcquisitionError,
    SOURCES,
    _extract_postgresql,
    _extract_sqlite,
    acquire_sources,
)


def sqlite_zip() -> bytes:
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("sqlite-doc-3500400/index.html", "<html>SQLite docs</html>")
        archive.writestr("sqlite-doc-3500400/lang_select.html", "<html>SELECT</html>")
        archive.writestr("sqlite-doc-3500400/image.png", b"not selected")
    return stream.getvalue()


def postgres_tar() -> bytes:
    stream = io.BytesIO()
    with tarfile.open(fileobj=stream, mode="w:gz") as archive:
        for name, payload in (
            ("postgres/COPYRIGHT", b"PostgreSQL License notice"),
            ("postgres/doc/src/sgml/ref/select.sgml", b"<refentry>SELECT</refentry>"),
            ("postgres/doc/src/sgml/tutorial.sgml", b"<chapter>tutorial</chapter>"),
            ("postgres/src/backend/not-doc.c", b"not documentation"),
        ):
            info = tarfile.TarInfo(name)
            info.size = len(payload)
            archive.addfile(info, io.BytesIO(payload))
    return stream.getvalue()


def catalog() -> dict:
    return {
        "sources": [
            {
                "id": "SRC-SQLITE",
                "publisher": "SQLite Authors",
                "url": "https://www.sqlite.org/docs.html",
                "license_url": "https://www.sqlite.org/copyright.html",
                "status": "approved_reuse",
                "reuse_allowed": True,
            },
            {
                "id": "SRC-POSTGRESQL",
                "publisher": "PostgreSQL Global Development Group",
                "url": "https://www.postgresql.org/docs/current/",
                "license_url": "https://www.postgresql.org/about/licence/",
                "status": "approved_reuse",
                "reuse_allowed": True,
            },
        ]
    }


class ApprovedSourceAcquisitionTests(unittest.TestCase):
    def test_sqlite_extracts_only_documentation_text_formats_and_hashes(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            rows = _extract_sqlite(sqlite_zip(), root)
            self.assertEqual([row["relative_path"] for row in rows],
                             ["docs/index.html", "docs/lang_select.html"])
            self.assertTrue((root / "docs/index.html").is_file())
            self.assertEqual(len(rows[0]["sha256"]), 64)

    def test_postgresql_extracts_docs_and_copyright_only(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            rows = _extract_postgresql(postgres_tar(), root)
            paths = {row["relative_path"] for row in rows}
            self.assertEqual(paths, {
                "LICENSES/COPYRIGHT", "docs/ref/select.sgml", "docs/tutorial.sgml"
            })
            self.assertFalse((root / "src/backend/not-doc.c").exists())

    def test_archive_path_traversal_is_rejected(self):
        stream = io.BytesIO()
        with tarfile.open(fileobj=stream, mode="w:gz") as archive:
            payload = b"escape"
            info = tarfile.TarInfo("postgres/doc/src/sgml/../../../../escape.sgml")
            info.size = len(payload)
            archive.addfile(info, io.BytesIO(payload))
            notice = b"license"
            info = tarfile.TarInfo("postgres/COPYRIGHT")
            info.size = len(notice)
            archive.addfile(info, io.BytesIO(notice))
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaises(AcquisitionError):
                _extract_postgresql(stream.getvalue(), Path(temp))

    def test_corrupt_archives_fail_closed(self):
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaises(AcquisitionError):
                _extract_sqlite(b"not-a-zip", Path(temp))
            with self.assertRaises(AcquisitionError):
                _extract_postgresql(b"not-a-tar", Path(temp))

    def test_acquisition_records_pins_hashes_and_non_training_status(self):
        payloads = {"sqlite": sqlite_zip(), "postgres": postgres_tar()}
        def downloader(url: str) -> bytes:
            return payloads["sqlite"] if "sqlite.org" in url else payloads["postgres"]

        with tempfile.TemporaryDirectory() as temp:
            catalog_path = Path(temp) / "catalog.json"
            catalog_path.write_text(json.dumps(catalog()), encoding="utf-8")
            output = Path(temp) / "acquired"
            result = acquire_sources(output, catalog_path=catalog_path, downloader=downloader)
            self.assertEqual(result["status"], "acquired_pending_normalization_review")
            self.assertEqual(result["source_count"], 2)
            self.assertEqual(result["file_count"], 5)
            self.assertEqual(result["training_eligibility"], "NOT_APPROVED")
            self.assertEqual(result["training_status"], "NOT_TRAINED")
            self.assertIsNone(result["model_checkpoint"])
            self.assertEqual(result["sources"][0]["source_version"], "3.50.4")
            self.assertEqual(result["sources"][1]["source_version"], "REL_18_1")
            self.assertTrue(all(len(row["archive_sha256"]) == 64 for row in result["sources"]))
            self.assertTrue((output / "acquisition-manifest.json").is_file())
            self.assertTrue((output / "SRC-POSTGRESQL/source-manifest.json").is_file())
            self.assertTrue((output / "SRC-SQLITE/source-archive.zip").is_file())
            self.assertTrue((output / "SRC-POSTGRESQL/source-archive.tar.gz").is_file())
            self.assertEqual(
                result["sources"][0]["archive_relative_path"],
                "SRC-SQLITE/source-archive.zip",
            )

    def test_unapproved_source_is_rejected_before_download(self):
        source_catalog = catalog()
        source_catalog["sources"][0]["reuse_allowed"] = False
        calls = []
        def downloader(url: str) -> bytes:
            calls.append(url)
            return sqlite_zip()
        with tempfile.TemporaryDirectory() as temp:
            catalog_path = Path(temp) / "catalog.json"
            catalog_path.write_text(json.dumps(source_catalog), encoding="utf-8")
            with self.assertRaises(AcquisitionError):
                acquire_sources(Path(temp) / "out", catalog_path=catalog_path, downloader=downloader)
        self.assertEqual(calls, [])

    def test_license_evidence_url_must_match_catalog_exactly(self):
        source_catalog = catalog()
        source_catalog["sources"][0]["license_url"] = "https://example.invalid/license"
        with tempfile.TemporaryDirectory() as temp:
            catalog_path = Path(temp) / "catalog.json"
            catalog_path.write_text(json.dumps(source_catalog), encoding="utf-8")
            with self.assertRaises(AcquisitionError):
                acquire_sources(Path(temp) / "out", catalog_path=catalog_path,
                                downloader=lambda _: sqlite_zip())

    def test_catalog_must_contain_unique_source_identity(self):
        source_catalog = catalog()
        source_catalog["sources"].append(dict(source_catalog["sources"][0]))
        with tempfile.TemporaryDirectory() as temp:
            catalog_path = Path(temp) / "catalog.json"
            catalog_path.write_text(json.dumps(source_catalog), encoding="utf-8")
            with self.assertRaises(AcquisitionError):
                acquire_sources(Path(temp) / "out", catalog_path=catalog_path,
                                downloader=lambda _: sqlite_zip())


if __name__ == "__main__":
    unittest.main()
