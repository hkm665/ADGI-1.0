import unittest

from scripts.analyze_training_trace_matrix import compare_documents


def _document(runtime, losses, hashes):
    return {
        "environment": {
            "github_sha": "abc",
            "torch_version": "2.15.0+cpu",
            "cpu_runtime_details": {"torch_cpu_capability": runtime},
        },
        "experiment": "five_seed_context_test",
        "per_seed": [{
            "seed": 65537,
            "training_trace": {
                "content_only": [
                    {
                        "step": step,
                        "loss_before_update": loss,
                        "gradient_norm_before_clipping": loss / 2,
                        "parameter_l2_norm_after_update": 10.0 + step / 100,
                        "parameter_sha256_after_update": digest,
                    }
                    for step, loss, digest in zip((1, 2, 5), losses, hashes)
                ]
            },
        }],
    }


class TrainingTraceMatrixTests(unittest.TestCase):
    def test_hash_divergence_can_precede_scalar_divergence(self):
        left = _document("AVX512", [4.0, 3.0, 0.3], ["a", "b", "c"])
        right = _document("DEFAULT", [4.0, 3.0, 0.3], ["x", "y", "z"])
        cell = compare_documents({"left": left, "right": right})["comparisons"][0]
        self.assertEqual(cell["first_exact_parameter_hash_divergence_step"], 1)
        self.assertIsNone(cell["first_loss_difference_step"])
        self.assertEqual(cell["max_loss_spread"], 0.0)

    def test_reports_late_numeric_bifurcation_without_claiming_cause(self):
        left = _document("AVX512", [4.0, 3.0, 0.00001], ["a", "b", "c"])
        right = _document("DEFAULT", [4.0, 3.0, 0.3466], ["x", "y", "z"])
        report = compare_documents({"left": left, "right": right})
        cell = report["comparisons"][0]
        self.assertEqual(cell["first_exact_parameter_hash_divergence_step"], 1)
        self.assertEqual(cell["first_loss_difference_step"], 5)
        self.assertAlmostEqual(cell["max_loss_spread"], 0.34659, places=5)
        self.assertIn("descriptive only", report["interpretation"])

    def test_rejects_artifacts_from_different_commits(self):
        left = _document("AVX512", [4.0, 3.0, 0.3], ["a", "b", "c"])
        right = _document("DEFAULT", [4.0, 3.0, 0.3], ["x", "y", "z"])
        right["environment"]["github_sha"] = "different"
        with self.assertRaisesRegex(ValueError, "same commit SHA"):
            compare_documents({"left": left, "right": right})

    def test_rejects_artifacts_without_shared_trace_cells(self):
        left = _document("AVX512", [4.0, 3.0, 0.3], ["a", "b", "c"])
        right = _document("DEFAULT", [4.0, 3.0, 0.3], ["x", "y", "z"])
        right["per_seed"][0]["seed"] = 1729
        with self.assertRaisesRegex(ValueError, "no shared"):
            compare_documents({"left": left, "right": right})

    def test_requires_two_artifacts(self):
        with self.assertRaises(ValueError):
            compare_documents({"only": _document("AVX512", [1, 2, 3], ["a", "b", "c"])})


if __name__ == "__main__":
    unittest.main()
