import unittest

from experiments.adgi_model_output.benchmark_native_corpus_residual_split import run_comparison


class NativeCorpusResidualComparisonTests(unittest.TestCase):
    def test_hash_and_residual_comparison_covers_balanced_long_tail_and_giant(self):
        report = run_comparison()
        self.assertEqual(report["input_kind"], "synthetic_only")
        self.assertEqual(set(report["scenarios"]), {"balanced", "long_tail", "giant_5pct"})
        for scenario in report["scenarios"].values():
            for strategy in ("hash_baseline", "residual_aware"):
                metrics = scenario[strategy]
                self.assertEqual(sum(metrics["actual_documents"].values()), scenario["total_documents"])
                self.assertEqual(sum(metrics["actual_bytes"].values()), scenario["total_bytes"])
                self.assertGreaterEqual(metrics["max_abs_document_residual_fraction"], 0)
                self.assertGreaterEqual(metrics["max_abs_byte_residual_fraction"], 0)
        giant = report["scenarios"]["giant_5pct"]
        self.assertEqual(giant["largest_component_documents"], 5000)
        self.assertEqual(giant["total_documents"], 100000)
        self.assertEqual(report["adoption_status"], "NOT_ADOPTED")


if __name__ == "__main__":
    unittest.main()
