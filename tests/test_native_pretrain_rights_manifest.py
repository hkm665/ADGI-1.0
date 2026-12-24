from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from adgi.native_data import TextDocument, corpus_fingerprint
from adgi.native_pretrain import _load_approved_corpus_manifest


def fixture():
    document = TextDocument(
        document_id="doc-1",
        text="A technical document with verified source content.",
        source="source/docs/doc-1.txt",
        license_status="cc0",
        license_ref="https://example.test/license/doc-1",
        acquisition_ref="SRC-EXAMPLE@1.0:docs/doc-1.txt",
        source_corpus_id="ADGI-EXAMPLE-CORPUS-1",
        source_id="SRC-EXAMPLE",
        source_version="1.0",
        source_document_path="docs/doc-1.txt",
        source_content_sha256="a" * 64,
        source_archive_sha256="b" * 64,
    )
    approval = {
        "schema": "adgi-corpus-rights-approval-v1",
        "approval_status": "approved",
        "training_rights_approved": True,
        "approved_by": "Named corpus rights authority",
        "approval_ref": "RIGHTS-APPROVAL-001",
        "approved_at": "2026-12-24T01:00:00Z",
        "jurisdictions": ["NL", "US"],
        "permitted_uses": ["model_training"],
        "corpus_fingerprint": corpus_fingerprint([document]),
        "document_approvals": [{
            "document_id": document.document_id,
            "approval_status": "approved",
            "training_rights_approved": True,
            "reviewer": "Named file-level reviewer",
            "reviewed_at": "2026-12-24T00:55:00Z",
            "evidence_reference": "RIGHTS-EVIDENCE-DOC-1",
            "license_status": document.license_status,
            "license_ref": document.license_ref,
            "content_sha256": hashlib.sha256(document.text.encode("utf-8")).hexdigest(),
            "source_id": document.source_id,
            "source_version": document.source_version,
            "source_document_path": document.source_document_path,
            "source_content_sha256": document.source_content_sha256,
            "source_archive_sha256": document.source_archive_sha256,
        }],
    }
    return document, approval


class NativePretrainRightsManifestTests(unittest.TestCase):
    def _validate(self, approval, document=None):
        document = document or fixture()[0]
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "rights.json"
            path.write_text(json.dumps(approval), encoding="utf-8")
            return _load_approved_corpus_manifest(path, [document])

    def test_exact_corpus_with_per_document_evidence_is_accepted(self):
        document, approval = fixture()
        result = self._validate(approval, document)
        self.assertTrue(result["training_rights_approved"])
        self.assertEqual(result["document_approval_count"], 1)
        self.assertEqual(result["approval_status"], "approved")
        self.assertEqual(result["approval_manifest"], approval)
        canonical = json.dumps(approval, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
        self.assertEqual(result["approval_manifest_sha256"], hashlib.sha256(canonical.encode("utf-8")).hexdigest())

    def test_missing_document_approval_is_rejected(self):
        _, approval = fixture()
        approval["document_approvals"] = []
        with self.assertRaises(PermissionError):
            self._validate(approval)

    def test_document_approval_must_be_explicitly_for_training(self):
        _, approval = fixture()
        approval["document_approvals"][0]["training_rights_approved"] = False
        with self.assertRaises(PermissionError):
            self._validate(approval)

    def test_document_content_hash_must_match_exact_loaded_text(self):
        _, approval = fixture()
        approval["document_approvals"][0]["content_sha256"] = "0" * 64
        with self.assertRaises(PermissionError):
            self._validate(approval)

    def test_document_license_reference_must_match_loaded_metadata(self):
        _, approval = fixture()
        approval["document_approvals"][0]["license_ref"] = "https://example.test/other"
        with self.assertRaises(PermissionError):
            self._validate(approval)

    def test_unknown_license_status_is_rejected_even_with_document_row(self):
        document, approval = fixture()
        from dataclasses import replace
        document = replace(document, license_status="unknown")
        approval["corpus_fingerprint"] = corpus_fingerprint([document])
        approval["document_approvals"][0]["license_status"] = "unknown"
        with self.assertRaises(PermissionError):
            self._validate(approval, document)

    def test_duplicate_document_approval_is_rejected(self):
        _, approval = fixture()
        approval["document_approvals"].append(dict(approval["document_approvals"][0]))
        with self.assertRaises(PermissionError):
            self._validate(approval)

    def test_unknown_document_id_is_rejected(self):
        _, approval = fixture()
        approval["document_approvals"][0]["document_id"] = "other-doc"
        with self.assertRaises(PermissionError):
            self._validate(approval)

    def test_source_file_hash_must_match_exact_acquired_file(self):
        _, approval = fixture()
        approval["document_approvals"][0]["source_content_sha256"] = "0" * 64
        with self.assertRaises(PermissionError):
            self._validate(approval)

    def test_source_document_path_must_match_rights_review(self):
        _, approval = fixture()
        approval["document_approvals"][0]["source_document_path"] = "docs/other.txt"
        with self.assertRaises(PermissionError):
            self._validate(approval)

    def test_reviewer_timestamp_requires_timezone(self):
        _, approval = fixture()
        approval["document_approvals"][0]["reviewed_at"] = "2026-12-24T00:55:00"
        with self.assertRaises(PermissionError):
            self._validate(approval)


if __name__ == "__main__":
    unittest.main()
