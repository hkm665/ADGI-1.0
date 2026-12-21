"""Tests for paired normalization benchmark report invariants."""
import json
from pathlib import Path
import tempfile
import unittest

from experiments.adgi_model_output.benchmark_native_corpus_normalization_paired import (
    _inspect_jsonl_source,
    _paired_shard_hashes_match,
)


class PairedNormalizationReportTests(unittest.TestCase):
    def test_accepts_identical_shard_hashes_for_each_pair(self):
        runs = []
        for pair in (1, 2, 3):
            hashes = {"train": f"t{pair}", "validation": f"v{pair}", "test": f"x{pair}"}
            runs.extend([
                {"pair": pair, "mode": "baseline", "shard_hashes": hashes},
                {"pair": pair, "mode": "optimized", "shard_hashes": dict(hashes)},
            ])
        self.assertTrue(_paired_shard_hashes_match(runs, 3))


    def test_inspects_external_jsonl_and_counts_utf8_bytes(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "corpus.jsonl"
            rows = [
                {"document_id": "doc-1", "text": "ASCII text"},
                {"document_id": "doc-2", "text": "中文 café"},
            ]
            source.write_text(
                "".join(json.dumps(row, ensure_ascii=False) + "\\n" for row in rows),
                encoding="utf-8",
            )
            metadata = _inspect_jsonl_source(source)
            self.assertEqual(metadata["source_document_count"], 2)
            self.assertEqual(
                metadata["source_text_utf8_bytes"],
                sum(len(row["text"].encode("utf-8")) for row in rows),
            )
            self.assertEqual(metadata["source_corpus_bytes"], source.stat().st_size)
            self.assertEqual(len(metadata["source_corpus_sha256"]), 64)

    def test_rejects_blank_or_malformed_external_jsonl(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "corpus.jsonl"
            source.write_text('{"document_id":"a","text":"ok"}\\n\\n', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "blank JSONL record"):
                _inspect_jsonl_source(source)
            source.write_text('{"document_id":', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "invalid UTF-8 JSON object"):
                _inspect_jsonl_source(source)

    def test_rejects_external_jsonl_without_required_fields(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "corpus.jsonl"
            source.write_text('{"id":"a","text":"missing id"}\\n', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "document_id"):
                _inspect_jsonl_source(source)

    def test_rejects_mismatched_hashes(self):
        runs = [
            {"pair": 1, "mode": "baseline", "shard_hashes": {"train": "a"}},
            {"pair": 1, "mode": "optimized", "shard_hashes": {"train": "b"}},
        ]
        self.assertFalse(_paired_shard_hashes_match(runs, 1))

    def test_rejects_missing_or_duplicate_pair_member(self):
        self.assertFalse(_paired_shard_hashes_match([
            {"pair": 1, "mode": "baseline", "shard_hashes": {"train": "a"}},
        ], 1))
        self.assertFalse(_paired_shard_hashes_match([
            {"pair": 1, "mode": "baseline", "shard_hashes": {"train": "a"}},
            {"pair": 1, "mode": "baseline", "shard_hashes": {"train": "a"}},
            {"pair": 1, "mode": "optimized", "shard_hashes": {"train": "a"}},
        ], 1))


if __name__ == "__main__":
    unittest.main()
