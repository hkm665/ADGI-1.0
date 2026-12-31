from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import benchmark_bpe_capacity


def test_benchmark_fits_only_train_and_reports_validation_metrics(tmp_path):
    documents = tmp_path / "documents.jsonl"
    rows = [
        {"id": f"d{i}", "text": f"中文对话 repeated phrase {i % 3} English words"}
        for i in range(20)
    ]
    documents.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )
    digest = hashlib.sha256(documents.read_bytes()).hexdigest()
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({
        "documents_sha256": digest,
        "source_revision": "fixture",
        "training_eligibility": "TEST_ONLY",
        "production_training_eligibility": "NOT_APPROVED",
    }), encoding="utf-8")

    report = benchmark_bpe_capacity.run(
        documents, manifest, tmp_path / "out", [260, 300, 400], seed=17
    )

    assert report["tokenizer_fit"]["fit_partition"] == "train only"
    assert report["split"]["train_documents"] + report["split"]["validation_documents"] == 20
    assert report["tokenizer_fit"]["fit_documents"] == report["split"]["train_documents"]
    assert len(report["capacity_results"]) == 3
    assert report["capacity_results"][0]["actual_vocab_size"] == 260
    assert report["capacity_results"][-1]["actual_vocab_size"] <= 400
    assert report["capacity_results"][-1]["validation"]["tokens"] > 0
    assert report["capacity_results"][-1]["validation"]["timing_repeats"] == 3
    assert report["capacity_results"][-1]["validation"]["encode_bytes_per_second_median"] > 0
    assert "latin" in report["capacity_results"][-1]["validation_by_contiguous_unicode_script_run"]
    assert (tmp_path / "out" / "bpe-capacity-benchmark.json").exists()
    assert (tmp_path / "out" / "bpe-capacity-benchmark.md").exists()


def test_benchmark_fails_closed_on_source_digest_mismatch(tmp_path):
    documents = tmp_path / "documents.jsonl"
    documents.write_text(json.dumps({"id": "d1", "text": "one"}) + "\n", encoding="utf-8")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"documents_sha256": "f" * 64}), encoding="utf-8")
    try:
        benchmark_bpe_capacity.run(documents, manifest, tmp_path / "out", [260])
    except SystemExit as exc:
        assert "SHA-256 mismatch" in str(exc)
    else:
        raise AssertionError("source digest mismatch must fail closed")
