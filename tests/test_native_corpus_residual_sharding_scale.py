import tempfile
import unittest
from pathlib import Path

from experiments.adgi_model_output.benchmark_native_corpus_residual_sharding import _sqlite_bytes, run_benchmark


class NativeCorpusResidualShardingScaleTests(unittest.TestCase):
    def test_sqlite_sampler_finds_nested_shard_database_files(self):
        with tempfile.TemporaryDirectory() as temp:
            nested = Path(temp) / "residual-shards"
            nested.mkdir()
            database = nested / "adgi-split-test.sqlite"
            database.write_bytes(b"x" * 1234)
            self.assertEqual(_sqlite_bytes(Path(temp)), 1234)

    def test_integrated_residual_benchmark_replays_and_conserves_docs_and_bytes(self):
        with tempfile.TemporaryDirectory() as temp:
            report = run_benchmark(
                Path(temp) / "balanced",
                documents=600,
                byte_balance_weight=0.5,
            )
            self.assertEqual(report["status"], "VALIDATED")
            self.assertEqual(report["strategy"], "group_aware_residual")
            self.assertEqual(report["algorithm"], "smallest-seed-largest-first-multidimensional-residual-v6-bounded-128-anchor-pairwise-refinement")
            self.assertGreaterEqual(report["refinement_passes"], 1)
            self.assertGreaterEqual(report["pairwise_refinement_passes"], 1)
            self.assertGreater(report["peak_sqlite_file_bytes_sampled"], 0)
            self.assertLess(report["document_max_abs_residual_fraction"], 0.01)
            self.assertLess(report["byte_max_abs_residual_fraction"], 0.01)
            self.assertTrue(report["independent_replay_verified"])
            self.assertEqual(report["replayed_component_count"], report["component_count"])
            self.assertEqual(sum(report["document_actual"].values()), 600)
            self.assertEqual(sum(report["byte_actual"].values()), report["source_corpus_bytes"])
            self.assertEqual(report["shard_bytes"], report["byte_actual"])
            self.assertEqual(set(report["document_counts"]), {"train", "validation", "test"})


    def test_disabled_sampler_uses_one_final_scan_and_records_cpu_metrics(self):
        with tempfile.TemporaryDirectory() as temp:
            report = run_benchmark(
                Path(temp) / "sampler-disabled",
                documents=600,
                resource_sampler_enabled=False,
            )
            self.assertEqual(report["status"], "VALIDATED")
            self.assertEqual(report["sqlite_sampler_measurement_mode"], "single_final_scan_after_cleanup_not_a_peak")
            self.assertEqual(report["sqlite_sampler_sample_count"], 1)
            self.assertFalse(report["sqlite_sampler_peak_measurement_available"])
            self.assertIsNone(report["peak_sqlite_file_bytes_sampled"])
            self.assertEqual(report["sqlite_file_bytes_at_final_scan"], 0)
            self.assertGreaterEqual(report["sqlite_sampler_total_scan_seconds"], 0.0)
            self.assertGreater(report["preparation_cpu_seconds"], 0.0)
            self.assertGreater(report["verification_cpu_seconds"], 0.0)

    def test_sampler_rejects_nonpositive_interval(self):
        from experiments.adgi_model_output.benchmark_native_corpus_residual_sharding import _ResourceSampler
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaises(ValueError):
                _ResourceSampler(Path(temp), interval_seconds=0)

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
