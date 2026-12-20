import tempfile
import unittest
from pathlib import Path

from experiments.adgi_model_output.benchmark_native_corpus_residual_sharding import run_benchmark


class NativeCorpusResidualShardingScaleTests(unittest.TestCase):
    def test_integrated_residual_benchmark_replays_and_conserves_docs_and_bytes(self):
        with tempfile.TemporaryDirectory() as temp:
            report = run_benchmark(
                Path(temp) / "balanced",
                documents=600,
                byte_balance_weight=0.5,
            )
            self.assertEqual(report["status"], "VALIDATED")
            self.assertEqual(report["strategy"], "group_aware_residual")
            self.assertEqual(report["algorithm"], "smallest-seed-largest-first-multidimensional-residual-v3")
            self.assertTrue(report["independent_replay_verified"])
            self.assertEqual(report["replayed_component_count"], report["component_count"])
            self.assertEqual(sum(report["document_actual"].values()), 600)
            self.assertEqual(sum(report["byte_actual"].values()), report["source_corpus_bytes"])
            self.assertEqual(report["shard_bytes"], report["byte_actual"])
            self.assertEqual(set(report["document_counts"]), {"train", "validation", "test"})

    def test_one_indivisible_component_fails_closed(self):
        with tempfile.TemporaryDirectory() as temp:
            report = run_benchmark(
                Path(temp) / "one-component",
                documents=600,
                giant_component_fraction=1.0,
            )
            self.assertEqual(report["status"], "FAILED_CLOSED_EMPTY_PARTITION")
            self.assertIsNone(report["verification_seconds"])
            self.assertIn("at least three components", report["error"])


if __name__ == "__main__":
    unittest.main()
