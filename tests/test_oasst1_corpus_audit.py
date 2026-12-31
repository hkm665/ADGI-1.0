from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import audit_oasst1_corpus


def test_audit_counts_unicode_classes_and_verifies_document_digest(tmp_path):
    documents = tmp_path / "documents.jsonl"
    rows = [
        {"id": "d1", "text": "Hello world! 你好。"},
        {"id": "d2", "text": "こんにちは 안녕"},
    ]
    payload = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    documents.write_text(payload, encoding="utf-8")
    digest = hashlib.sha256(documents.read_bytes()).hexdigest()
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({
        "source": "fixture",
        "source_revision": "fixture-rev",
        "documents_sha256": digest,
        "license_declared": "test-only",
        "training_eligibility": "TEST_ONLY",
        "production_training_eligibility": "NOT_APPROVED",
        "filters": {},
    }), encoding="utf-8")

    report = audit_oasst1_corpus.run(documents, manifest, tmp_path / "out")

    assert report["corpus"]["document_count"] == 2
    assert report["corpus"]["utf8_bytes"] == len("Hello world! 你好。こんにちは 안녕".encode("utf-8"))
    assert report["unicode_script_and_class_counts"]["latin"]["codepoints"] == 10
    assert report["unicode_script_and_class_counts"]["han"]["codepoints"] == 2
    assert report["unicode_script_and_class_counts"]["hiragana"]["codepoints"] == 5
    assert report["unicode_script_and_class_counts"]["hangul"]["codepoints"] == 2
    assert (tmp_path / "out" / "corpus-coverage.json").exists()
    assert (tmp_path / "out" / "corpus-coverage.md").exists()


def test_audit_fails_closed_on_document_digest_mismatch(tmp_path):
    documents = tmp_path / "documents.jsonl"
    documents.write_text(json.dumps({"id": "d1", "text": "text"}) + "\n", encoding="utf-8")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"documents_sha256": "0" * 64}), encoding="utf-8")

    try:
        audit_oasst1_corpus.run(documents, manifest, tmp_path / "out")
    except SystemExit as exc:
        assert "SHA-256 mismatch" in str(exc)
    else:
        raise AssertionError("digest mismatch must fail closed")


def test_audit_rejects_duplicate_document_ids(tmp_path):
    documents = tmp_path / "documents.jsonl"
    row = json.dumps({"id": "same", "text": "text"}) + "\n"
    documents.write_text(row + row, encoding="utf-8")
    digest = hashlib.sha256(documents.read_bytes()).hexdigest()
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"documents_sha256": digest}), encoding="utf-8")

    try:
        audit_oasst1_corpus.run(documents, manifest, tmp_path / "out")
    except SystemExit as exc:
        assert "duplicate document id" in str(exc)
    else:
        raise AssertionError("duplicate IDs must fail closed")


def test_unassigned_cjk_gap_is_not_classified_as_han():
    assert audit_oasst1_corpus.script_bucket("\\U0002A6E0") == "control_or_unassigned"
    assert audit_oasst1_corpus.script_bucket("中") == "han"
