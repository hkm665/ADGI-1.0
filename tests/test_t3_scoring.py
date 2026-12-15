import json
import tempfile
import unittest
from pathlib import Path

from scripts.score_t3_predictions import score_predictions
from scripts.validate_t3_dataset import DatasetValidationError
from tests.test_t3_dataset_validation import T3DatasetValidationTests


class T3ScoringTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.manifest, self.rows, self.data = T3DatasetValidationTests()._fixture(self.root)
        self.predictions = self.root / "predictions.json"
        labels = self.rows["public_regression"][0]["annotation_a"]["labels"]
        self.predictions.write_text(
            json.dumps([{"case_id": "pu-1", "labels": labels}], ensure_ascii=False),
            encoding="utf-8",
        )

    def tearDown(self):
        self.temp.cleanup()

    def test_exact_predictions_score_perfect_and_emit_no_gold(self):
        report = score_predictions(self.manifest, self.predictions)
        self.assertEqual(report["schema"], "adgi-t3-score-v1")
        self.assertEqual(report["exact_semantic_match_accuracy"], 1.0)
        self.assertEqual(report["expected_action_accuracy"], 1.0)
        self.assertEqual(report["slot_value_micro"]["f1"], 1.0)
        self.assertFalse(report["raw_text_or_gold_labels_emitted"])

    def test_partial_semantic_prediction_reports_field_level_errors(self):
        prediction = json.loads(self.predictions.read_text(encoding="utf-8"))
        prediction[0]["labels"]["expected_action"] = "answer"
        self.predictions.write_text(json.dumps(prediction), encoding="utf-8")
        report = score_predictions(self.manifest, self.predictions)
        self.assertEqual(report["expected_action_accuracy"], 0.0)
        self.assertEqual(report["field_exact_match_accuracy"]["intent"], 1.0)
        self.assertEqual(report["exact_semantic_match_accuracy"], 0.0)

    def test_sealed_test_requires_explicit_evaluation_permission(self):
        sealed = self.root / "sealed-predictions.json"
        labels = self.rows["sealed_test"][0]["annotation_a"]["labels"]
        sealed.write_text(json.dumps([{"case_id": "te-1", "labels": labels}]), encoding="utf-8")
        with self.assertRaisesRegex(DatasetValidationError, "explicit allow_sealed_evaluation"):
            score_predictions(self.manifest, sealed, split="sealed_test")
        report = score_predictions(
            self.manifest, sealed, split="sealed_test", allow_sealed_evaluation=True,
        )
        self.assertEqual(report["split"], "sealed_test")

    def test_rejects_missing_or_extra_prediction_ids(self):
        self.predictions.write_text("[]", encoding="utf-8")
        with self.assertRaisesRegex(DatasetValidationError, "coverage mismatch"):
            score_predictions(self.manifest, self.predictions)

    def test_rejects_duplicate_prediction_ids(self):
        prediction = json.loads(self.predictions.read_text(encoding="utf-8"))
        self.predictions.write_text(json.dumps(prediction * 2), encoding="utf-8")
        with self.assertRaisesRegex(DatasetValidationError, "duplicated"):
            score_predictions(self.manifest, self.predictions)


if __name__ == "__main__":
    unittest.main()
