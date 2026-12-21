"""Tests for paired normalization benchmark report invariants."""
import unittest

from experiments.adgi_model_output.benchmark_native_corpus_normalization_paired import (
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
