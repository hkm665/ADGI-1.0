import json
from pathlib import Path
import tempfile
import unittest

from experiments.adgi_model_output.benchmark_native_corpus_group_aware_scale import (
    run_benchmark,
)


class NativeCorpusScaleBenchmarkTests(unittest.TestCase):
    def test_synthetic_scale_run_prepares_and_independently_replays_v5(self):
        with tempfile.TemporaryDirectory() as temp:
            report = run_benchmark(Path(temp) / "valid", documents=600)
            self.assertEqual(report["status"], "VALIDATED")
            self.assertTrue(report["independent_replay_verified"])
            self.assertEqual(report["replayed_component_count"], report["component_count"])
            self.assertEqual(sum(report["document_counts"].values()), 600)
            self.assertGreater(report["peak_sqlite_file_bytes_sampled"], 0)
            self.assertGreater(report["preparation_seconds"], 0)
            saved = json.loads(Path(report["report_path"]).read_text(encoding="utf-8"))
            self.assertEqual(saved["schema"], "adgi-native-corpus-group-aware-scale-benchmark-v1")
            self.assertEqual(saved["input_kind"], "synthetic_only")

    def test_single_giant_component_fails_closed_instead_of_splitting(self):
        with tempfile.TemporaryDirectory() as temp:
            report = run_benchmark(
                Path(temp) / "giant",
                documents=600,
                giant_component_fraction=1.0,
            )
            self.assertEqual(report["status"], "FAILED_CLOSED_EMPTY_PARTITION")
            self.assertIn("did not populate all partitions", report["error"])
            self.assertIsNone(report.get("component_count"))
            self.assertIsNone(report["verification_seconds"])


if __name__ == "__main__":
    unittest.main()
