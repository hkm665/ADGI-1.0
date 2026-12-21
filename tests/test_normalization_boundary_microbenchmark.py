from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from experiments.adgi_model_output.benchmark_streaming_normalization_boundary import (
    _measure_category,
    _sample_pairs,
    legacy_safe_boundary,
    optimized_safe_boundary,
)


class NormalizationBoundaryMicrobenchmarkTests(unittest.TestCase):
    def test_ascii_fastpath_matches_legacy_and_skips_unicode_normalize(self):
        with mock.patch(
            "experiments.adgi_model_output.benchmark_streaming_normalization_boundary.unicodedata.normalize",
            side_effect=AssertionError("ASCII fastpath must not normalize"),
        ):
            self.assertTrue(optimized_safe_boundary(("a",), "b"))
            self.assertTrue(optimized_safe_boundary((" ",), "x"))
            self.assertFalse(optimized_safe_boundary((), "x"))

    def test_non_ascii_boundary_matches_legacy(self):
        pairs = [
            (("e",), "\u0301"),
            (("\u1100",), "\u1161"),
            (("a",), "\u4e2d"),
            (("\u0f73",), "x"),
        ]
        for segment, char in pairs:
            self.assertEqual(
                legacy_safe_boundary(segment, char),
                optimized_safe_boundary(segment, char),
            )

    def test_corpus_sampling_is_bounded_and_separates_ascii(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "corpus.jsonl"
            rows = [
                {"document_id": "1", "text": "abcdef" * 10},
                {"document_id": "2", "text": "中文e\u0301" * 30},
            ]
            source.write_text(
                "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
                encoding="utf-8",
            )
            samples, seen, scanned = _sample_pairs(source, limit=100, seed=7, scan_limit=120)
            self.assertEqual(scanned, 120)
            self.assertLessEqual(len(samples["ascii"]), 100)
            self.assertLessEqual(len(samples["non_ascii"]), 100)
            self.assertGreater(seen["ascii"], 0)
            self.assertGreater(seen["non_ascii"], 0)

    def test_microbenchmark_requires_identical_decision_checksum(self):
        pairs = [(("a",), "b")] * 100
        report = _measure_category(pairs, repeats=5)
        self.assertEqual(report["status"], "VALIDATED")
        self.assertEqual(report["samples"], 100)
        self.assertGreater(report["optimized_over_baseline"], 0)


if __name__ == "__main__":
    unittest.main()
