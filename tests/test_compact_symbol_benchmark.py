import json
import tempfile
import unittest
from pathlib import Path

from adgi.compact_symbol_codec import ADGICompactSymbolCodec
from adgi.natural_language_codec import (
    DICTIONARY_CODE_BASE,
    FixedWidthNaturalLanguageCodec,
    InformationUnit,
)
from experiments.adgi_model_output.benchmark_compact_symbol_codec import (
    benchmark,
    load_measurement_corpus,
)


class CompactSymbolBenchmarkTests(unittest.TestCase):
    def setUp(self):
        self.codec = FixedWidthNaturalLanguageCodec([
            InformationUnit("bank", DICTIONARY_CODE_BASE + 701, language="en", kind="word"),
            InformationUnit("river", DICTIONARY_CODE_BASE + 702, language="en", kind="word"),
            InformationUnit("and", DICTIONARY_CODE_BASE + 703, language="en", kind="word"),
        ])
        self.rows = [
            {"document_id": "d1", "text": "bank river bank"},
            {"document_id": "d2", "text": "river and bank"},
            {"document_id": "d3", "text": "and bank river"},
        ]

    def test_benchmark_reports_full_storage_and_frequency_coverage(self):
        report = benchmark(self.rows, self.codec)
        self.assertEqual(report["document_count"], 3)
        self.assertEqual(report["dictionary_entry_count"], 3)
        self.assertEqual(report["symbol_mapping_count"], 3)
        self.assertEqual(report["mapped_dictionary_occurrence_coverage"], 1.0)
        self.assertEqual(
            report["total_storage_bytes_including_codebooks"],
            report["compact_stream_bytes"] + report["total_codebook_metadata_bytes"],
        )
        self.assertEqual(
            report["fixed_width_code_bytes"],
            report["information_unit_count"] * 4,
        )
        self.assertTrue(report["all_round_trips_exact"])
        self.assertEqual(len(report["symbol_mapping"]), 3)
        self.assertEqual(
            report["symbol_codebook_metadata"]["codebook_sha256"],
            report["codebook_sha256"],
        )
        restored = ADGICompactSymbolCodec.from_metadata(
            self.codec, report["symbol_codebook_metadata"]
        )
        self.assertTrue(restored.decode(restored.encode("bankriverand")) == "bankriverand")

    def test_heldout_benchmark_uses_disjoint_frequency_calibration(self):
        calibration = [
            {"document_id": "cal-1", "text": "bank bank river"},
            {"document_id": "cal-2", "text": "bank river bank"},
        ]
        evaluation = [
            {"document_id": "eval-1", "text": "river and river"},
            {"document_id": "eval-2", "text": "and river"},
        ]
        report = benchmark(evaluation, self.codec, frequency_rows=calibration)
        self.assertTrue(report["frequency_fit_is_separate_from_evaluation"])
        self.assertEqual(report["frequency_source_document_count"], 2)
        self.assertEqual(report["dictionary_occurrence_count"], 5)
        self.assertEqual(report["mapped_dictionary_occurrence_coverage"], 0.6)

    def test_heldout_benchmark_rejects_document_and_content_overlap(self):
        evaluation = [{"document_id": "same", "text": "river and"}]
        with self.assertRaisesRegex(ValueError, "document IDs must be disjoint"):
            benchmark(
                evaluation,
                self.codec,
                frequency_rows=[{"document_id": "same", "text": "bank river"}],
            )
        with self.assertRaisesRegex(ValueError, "content-disjoint"):
            benchmark(
                evaluation,
                self.codec,
                frequency_rows=[{"document_id": "other", "text": " river   and "}],
            )

    def test_measurement_corpus_loader_rejects_duplicate_document_ids(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "corpus.jsonl"
            path.write_text(
                json.dumps(self.rows[0]) + "\n" + json.dumps(self.rows[0]) + "\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "duplicate document_id"):
                load_measurement_corpus(path)

    def test_measurement_corpus_loader_rejects_empty_file(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "empty.jsonl"
            path.write_text("", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "at least one document"):
                load_measurement_corpus(path)


if __name__ == "__main__":
    unittest.main()
