import json
from pathlib import Path

from scripts.audit_base_pretraining_corpus import build_audit_report


def _write_corpus(path: Path, *, omit_source_for_last: bool = False) -> None:
    rows = []
    languages = ["zh", "en", "zh", "en", "zh", "en"]
    sources = ["source-a", "source-b", "source-c", "source-a", "source-b", "source-c"]
    domains = ["general", "science", "history", "general", "science", "history"]
    for index in range(6):
        words = [f"topic{(index * 7 + offset) % 31}" for offset in range(45)]
        if languages[index] == "zh":
            text = f"第{index}篇中文文档讨论科学、历史与日常知识。编号{index}。" + "，".join(words) + "。"
        else:
            text = f"Document {index} covers science, history and everyday knowledge. Unique marker {index}. " + " ".join(words) + " " + " ".join(reversed(words))
        full_text = (text + " ") * 3
        content_hash = __import__("hashlib").sha256(full_text.encode("utf-8")).hexdigest()
        row = {
            "id": f"doc-{index}",
            "text": full_text,
            "language": languages[index],
            "domain": domains[index],
            "source_id": None if omit_source_for_last and index == 5 else sources[index],
            "source_version": "fixture-v1",
            "source_document_path": f"fixture/doc-{index}.txt",
            "source_content_sha256": content_hash,
            "source_archive_sha256": __import__("hashlib").sha256(b"fixture-archive").hexdigest(),
            "acquisition_ref": "https://example.invalid/fixture",
            "license_status": "cc_by_sa",
            "license_ref": "https://creativecommons.org/licenses/by-sa/4.0/",
            "quality_score": 0.9,
        }
        if row["source_id"] is None:
            row.pop("source_id")
            for key in ("source_version", "source_document_path", "source_content_sha256", "source_archive_sha256"):
                row.pop(key)
        rows.append(row)
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def _audit(path: Path, *, minimum_ratio: float = 0.0):
    return build_audit_report(
        path,
        max_seq_len=128,
        vocab_size=260,
        tokenizer_sample_bytes=100_000,
        minimum_tokens_per_parameter=minimum_ratio,
        minimum_source_count=3,
        minimum_domain_count=3,
        minimum_language_share=0.01,
        required_languages=("zh", "en"),
    )


def test_corpus_audit_reports_scale_language_and_source_coverage(tmp_path):
    corpus = tmp_path / "corpus.jsonl"
    _write_corpus(corpus)
    report = _audit(corpus)
    assert report["readiness"] == "READY_FOR_RIGHTS_GATED_PRETRAINING"
    assert report["model"]["layers"] == 48
    assert report["model"]["parameter_count"] > 0
    assert report["data"]["train_token_count"] > 0
    assert report["data"]["distinct_train_source_count"] == 3
    assert set(report["data"]["required_language_token_shares"]) == {"zh", "en"}
    assert report["rights_gate"].startswith("NOT_EVALUATED")


def test_corpus_audit_blocks_under_sized_pretraining_corpus(tmp_path):
    corpus = tmp_path / "corpus.jsonl"
    _write_corpus(corpus)
    report = _audit(corpus, minimum_ratio=1_000_000.0)
    assert report["readiness"] == "BLOCKED"
    assert any("below required floor" in item for item in report["blockers"])


def test_corpus_audit_blocks_missing_source_lineage(tmp_path):
    corpus = tmp_path / "corpus.jsonl"
    _write_corpus(corpus, omit_source_for_last=True)
    report = _audit(corpus)
    assert report["readiness"] == "BLOCKED"
    assert any("source coverage" in item for item in report["blockers"])
