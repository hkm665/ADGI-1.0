import json
import tempfile
import unittest
from pathlib import Path
from scripts.compare_t3_experiments import compare_experiments
from scripts.validate_t3_dataset import DatasetValidationError

class T3ExperimentComparisonTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.paths = {"A0": [], "A1": []}
        for arm, scores in {"A0": [0.50, 0.52, 0.48], "A1": [0.60, 0.62, 0.58]}.items():
            for seed, score in zip((11, 17, 23), scores):
                name = f"{arm}-{seed}.json"
                report = {
                    "schema": "adgi-t3-score-v1", "dataset_id": "t3-main",
                    "split": "sealed_test", "split_sha256": "a" * 64,
                    "prediction_artifact_sha256": str(seed % 10) * 64,
                    "example_count": 120,
                    "run_metadata": {"checkpoint_sha256": str(seed % 10) * 64,
                        "model_config_sha256": "b" * 64, "tokenizer_sha256": "c" * 64,
                        "code_revision": "d" * 40, "seed": seed},
                    "exact_semantic_match_accuracy": score,
                    "expected_action_accuracy": score + 0.05,
                }
                (self.root / name).write_text(json.dumps(report), encoding="utf-8")
                self.paths[arm].append(name)
        self.bundle = self.root / "bundle.json"
        self.write_bundle()

    def write_bundle(self):
        self.bundle.write_text(json.dumps({"schema": "adgi-t3-experiment-bundle-v1",
            "baseline_arm": "A0", "arms": self.paths}), encoding="utf-8")

    def tearDown(self):
        self.temp.cleanup()

    def test_matched_seed_comparison_reports_deltas_and_no_auto_promotion(self):
        result = compare_experiments(self.bundle)
        self.assertEqual(result["schema"], "adgi-t3-experiment-comparison-v1")
        self.assertEqual(result["arms"]["A1"]["seed_count"], 3)
        self.assertAlmostEqual(result["arms"]["A1"]["delta_vs_baseline"]["exact_semantic_match_accuracy"], 0.10)
        paired = result["arms"]["A1"]["metrics"]["exact_semantic_match_accuracy"]["paired_delta_vs_A0"]
        self.assertAlmostEqual(paired["mean"], 0.10)
        self.assertAlmostEqual(paired["sample_std"], 0.0)
        self.assertEqual([row["seed"] for row in paired["per_seed"]], [11, 17, 23])
        self.assertEqual(result["promotion_decision"], "NOT_AUTOMATIC")

    def test_paired_statistics_align_by_seed_not_input_order(self):
        a1_reports = []
        for seed, score in zip((11, 17, 23), (0.60, 0.50, 0.58)):
            path = self.root / f"A1-{seed}.json"
            report = json.loads(path.read_text(encoding="utf-8"))
            report["exact_semantic_match_accuracy"] = score
            path.write_text(json.dumps(report), encoding="utf-8")
            a1_reports.append(path.name)
        self.paths["A1"] = list(reversed(a1_reports))
        self.write_bundle()
        result = compare_experiments(self.bundle)
        paired = result["arms"]["A1"]["metrics"]["exact_semantic_match_accuracy"]["paired_delta_vs_A0"]
        rows = paired["per_seed"]
        self.assertEqual([row["seed"] for row in rows], [11, 17, 23])
        self.assertAlmostEqual(rows[0]["delta"], 0.10)
        self.assertAlmostEqual(rows[1]["delta"], -0.02)
        self.assertAlmostEqual(rows[2]["delta"], 0.10)
        self.assertAlmostEqual(paired["mean"], 0.06)
        self.assertAlmostEqual(paired["sample_std"], 0.0692820323027551)

    def test_rejects_seed_set_mismatch_between_arms(self):
        path = self.root / self.paths["A1"][0]
        report = json.loads(path.read_text(encoding="utf-8"))
        report["run_metadata"]["seed"] = 99
        path.write_text(json.dumps(report), encoding="utf-8")
        with self.assertRaisesRegex(DatasetValidationError, "same seed set"):
            compare_experiments(self.bundle)

    def test_rejects_split_digest_mismatch(self):
        path = self.root / self.paths["A1"][0]
        report = json.loads(path.read_text(encoding="utf-8"))
        report["split_sha256"] = "e" * 64
        path.write_text(json.dumps(report), encoding="utf-8")
        with self.assertRaisesRegex(DatasetValidationError, "share dataset, split digest"):
            compare_experiments(self.bundle)

    def test_rejects_denominator_mismatch_between_arms(self):
        path = self.root / self.paths["A1"][0]
        report = json.loads(path.read_text(encoding="utf-8"))
        report["example_count"] = 121
        path.write_text(json.dumps(report), encoding="utf-8")
        with self.assertRaisesRegex(DatasetValidationError, "share dataset, split digest"):
            compare_experiments(self.bundle)

    def test_rejects_path_traversal(self):
        self.paths["A1"][0] = "../outside.json"
        self.write_bundle()
        with self.assertRaisesRegex(DatasetValidationError, "escapes experiment bundle"):
            compare_experiments(self.bundle)

if __name__ == "__main__":
    unittest.main()
