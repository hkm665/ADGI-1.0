import hashlib
import json
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

from scripts.score_t3_predictions import score_predictions
from scripts.validate_t3_dataset import DatasetValidationError


class T3ScoringTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        source = {
            "source_id": "src-1", "permission_status": "approved",
            "privacy_status": "reviewed", "provenance_note": "consented collection",
            "permission_evidence_ref": "consent-001", "permission_basis": "explicit_consent",
            "privacy_review_id": "review-001", "privacy_reviewer_id": "reviewer-01",
            "privacy_reviewed_at": "2026-12-01T10:00:00Z",
        }
        labels = {
            "semantic_frame": {"speech_act": "request"}, "intent": "clarify",
            "slots": {"target": None}, "negation_scope": [],
            "temporal_qualifiers": [], "coreferences": [],
            "expected_action": "clarify", "required_clarification": ["target"],
            "forbidden_completion": ["invent_target"], "unresolved_slots": ["target"],
            "provenance_requirements": ["user_confirmation"],
        }
        rows = {
            "train": [{"case_id": "tr", "source_id": "src-1", "source_item_id": "item-tr",
                       "template_family": "orders", "text": "查订单",
                       "annotation_a": {"annotator_id": "a", "labels": labels},
                       "annotation_b": {"annotator_id": "b", "labels": labels}}],
            "validation": [{"case_id": "va", "source_id": "src-1", "source_item_id": "item-va",
                            "template_family": "applications", "text": "改申请",
                            "annotation_a": {"annotator_id": "a", "labels": labels},
                            "annotation_b": {"annotator_id": "b", "labels": labels}}],
            "public_regression": [{"case_id": "pu", "source_id": "src-1", "source_item_id": "item-pu",
                                   "template_family": "scheduling", "text": "改排班",
                                   "annotation_a": {"annotator_id": "a", "labels": labels},
                                   "annotation_b": {"annotator_id": "b", "labels": labels}}],
            "sealed_test": [{"case_id": "te", "source_id": "src-1", "source_item_id": "item-te",
                             "template_family": "retraction", "text": "不要执行",
                             "annotation_a": {"annotator_id": "a", "labels": labels},
                             "annotation_b": {"annotator_id": "b", "labels": labels}}],
        }
        split_files = {}
        for split, records in rows.items():
            path = self.root / (split + ".json")
            path.write_text(json.dumps(records, ensure_ascii=False), encoding="utf-8")
            split_files[split] = {
                "path": path.name,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
        manifest = {
            "schema_version": "adgi-t3-dataset-v1", "dataset_id": "score-fixture",
            "annotation_guide_version": "guide-v1", "sealed_test_access": "evaluation_only",
            "sources": [source], "split_files": split_files,
        }
        self.manifest = self.root / "manifest.json"
        self.manifest.write_text(json.dumps(manifest), encoding="utf-8")
        self.labels = labels
        self.metadata = {
            "checkpoint_sha256": "a" * 64,
            "model_config_sha256": "b" * 64,
            "tokenizer_sha256": "c" * 64,
            "code_revision": "d" * 40,
            "training_protocol_sha256": "e" * 64,
            "execution_environment_sha256": "f" * 64,
            "inference_protocol_sha256": "1" * 64,
            "seed": 17,
        }
        self.predictions = self.root / "predictions.json"
        self.write_predictions([{"case_id": "pu", "labels": labels}])

    def write_predictions(self, rows):
        payload = {
            "schema": "adgi-t3-predictions-v1",
            "run_metadata": self.metadata,
            "predictions": rows,
        }
        self.predictions.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    def tearDown(self):
        self.temp.cleanup()

    def test_preserves_optional_canonical_protocol_records_for_comparator_audit(self):
        records = {
            "training_protocol": {"optimizer": {"name": "adamw"}},
            "execution_environment": {"accelerator": "cpu"},
            "inference_protocol": {"decoding_algorithm": "greedy"},
        }
        metadata = json.loads(json.dumps(self.metadata))
        metadata.update(records)
        self.metadata = metadata
        self.write_predictions([{"case_id": "pu", "labels": self.labels}])
        report = score_predictions(self.manifest, self.predictions)
        for key, value in records.items():
            self.assertEqual(report["run_metadata"][key], value)

    def test_exact_predictions_score_perfect_and_emit_no_gold(self):
        report = score_predictions(self.manifest, self.predictions)
        self.assertEqual(report["schema"], "adgi-t3-score-v1")
        self.assertEqual(report["exact_semantic_match_accuracy"], 1.0)
        self.assertEqual(report["expected_action_accuracy"], 1.0)
        self.assertEqual(report["slot_value_micro"]["f1"], 1.0)
        self.assertEqual(len(report["split_sha256"]), 64)
        self.assertEqual(len(report["prediction_artifact_sha256"]), 64)
        self.assertEqual(report["run_metadata"]["seed"], 17)
        self.assertFalse(report["raw_text_or_gold_labels_emitted"])

    def test_partial_semantic_prediction_reports_field_level_errors(self):
        prediction = json.loads(self.predictions.read_text(encoding="utf-8"))
        prediction["predictions"][0]["labels"]["expected_action"] = "answer"
        self.predictions.write_text(json.dumps(prediction), encoding="utf-8")
        report = score_predictions(self.manifest, self.predictions)
        self.assertEqual(report["expected_action_accuracy"], 0.0)
        self.assertEqual(report["field_exact_match_accuracy"]["intent"], 1.0)
        self.assertEqual(report["exact_semantic_match_accuracy"], 0.0)

    def test_ignores_non_semantic_prediction_metadata_for_exact_match(self):
        prediction = json.loads(self.predictions.read_text(encoding="utf-8"))
        prediction["predictions"][0]["metadata"] = {"model_confidence": 0.91}
        self.predictions.write_text(json.dumps(prediction), encoding="utf-8")
        report = score_predictions(self.manifest, self.predictions)
        self.assertEqual(report["exact_semantic_match_accuracy"], 1.0)

    def test_rejects_unknown_semantic_prediction_fields(self):
        prediction = json.loads(self.predictions.read_text(encoding="utf-8"))
        prediction["predictions"][0]["labels"]["model_confidence"] = 0.91
        self.predictions.write_text(json.dumps(prediction), encoding="utf-8")
        with self.assertRaisesRegex(DatasetValidationError, "unknown fields"):
            score_predictions(self.manifest, self.predictions)

    def test_rejects_unknown_prediction_envelope_fields(self):
        prediction = json.loads(self.predictions.read_text(encoding="utf-8"))
        prediction["predictions"][0]["debug_dump"] = "not-allowed"
        self.predictions.write_text(json.dumps(prediction), encoding="utf-8")
        with self.assertRaisesRegex(DatasetValidationError, "unsupported top-level fields"):
            score_predictions(self.manifest, self.predictions)

    def test_rejects_unknown_prediction_artifact_fields(self):
        prediction = json.loads(self.predictions.read_text(encoding="utf-8"))
        prediction["raw_text_dump"] = "not-allowed"
        self.predictions.write_text(json.dumps(prediction), encoding="utf-8")
        with self.assertRaisesRegex(DatasetValidationError, "unsupported fields"):
            score_predictions(self.manifest, self.predictions)

    def test_rejects_malformed_training_protocol_digest(self):
        prediction = json.loads(self.predictions.read_text(encoding="utf-8"))
        prediction["run_metadata"]["training_protocol_sha256"] = "not-a-digest"
        self.predictions.write_text(json.dumps(prediction), encoding="utf-8")
        with self.assertRaisesRegex(DatasetValidationError, "training_protocol_sha256"):
            score_predictions(self.manifest, self.predictions)

    def test_rejects_unknown_run_metadata_fields(self):
        prediction = json.loads(self.predictions.read_text(encoding="utf-8"))
        prediction["run_metadata"]["prompt_dump"] = "not-allowed"
        self.predictions.write_text(json.dumps(prediction), encoding="utf-8")
        with self.assertRaisesRegex(DatasetValidationError, "run_metadata contains unsupported fields"):
            score_predictions(self.manifest, self.predictions)

    def test_rejects_unknown_per_prediction_metadata_fields(self):
        prediction = json.loads(self.predictions.read_text(encoding="utf-8"))
        prediction["predictions"][0]["metadata"] = {"raw_response": "not-allowed"}
        self.predictions.write_text(json.dumps(prediction), encoding="utf-8")
        with self.assertRaisesRegex(DatasetValidationError, "prediction metadata contains unsupported fields"):
            score_predictions(self.manifest, self.predictions)

    def test_refuses_split_replacement_between_validation_and_scoring(self):
        from scripts.score_t3_predictions import validate_dataset as real_validate
        def validate_then_replace(path):
            report = real_validate(path)
            manifest = json.loads(Path(path).read_text(encoding="utf-8"))
            split_path = Path(path).parent / manifest["split_files"]["public_regression"]["path"]
            split_path.write_text("[]", encoding="utf-8")
            return report
        with patch("scripts.score_t3_predictions.validate_dataset", side_effect=validate_then_replace):
            with self.assertRaisesRegex(DatasetValidationError, "selected split changed after validation"):
                score_predictions(self.manifest, self.predictions)

    def test_refuses_manifest_replacement_between_validation_and_scoring(self):
        from scripts.score_t3_predictions import validate_dataset as real_validate
        def validate_then_replace(path):
            report = real_validate(path)
            manifest = json.loads(Path(path).read_text(encoding="utf-8"))
            manifest["dataset_id"] = "replaced"
            Path(path).write_text(json.dumps(manifest), encoding="utf-8")
            return report
        with patch("scripts.score_t3_predictions.validate_dataset", side_effect=validate_then_replace):
            with self.assertRaisesRegex(DatasetValidationError, "manifest changed after validation"):
                score_predictions(self.manifest, self.predictions)

    def test_sealed_test_requires_explicit_evaluation_permission(self):
        sealed = self.root / "sealed-predictions.json"
        payload = {
            "schema": "adgi-t3-predictions-v1",
            "run_metadata": self.metadata,
            "predictions": [{"case_id": "te", "labels": self.labels}],
        }
        sealed.write_text(json.dumps(payload), encoding="utf-8")
        with self.assertRaisesRegex(DatasetValidationError, "explicit allow_sealed_evaluation"):
            score_predictions(self.manifest, sealed, split="sealed_test")
        report = score_predictions(
            self.manifest, sealed, split="sealed_test", allow_sealed_evaluation=True,
        )
        self.assertEqual(report["split"], "sealed_test")

    def test_rejects_missing_or_extra_prediction_ids(self):
        self.write_predictions([])
        with self.assertRaisesRegex(DatasetValidationError, "coverage mismatch"):
            score_predictions(self.manifest, self.predictions)

    def test_rejects_duplicate_prediction_ids(self):
        self.write_predictions([{"case_id": "pu", "labels": self.labels}] * 2)
        with self.assertRaisesRegex(DatasetValidationError, "duplicated"):
            score_predictions(self.manifest, self.predictions)

    def test_requires_checkpoint_code_tokenizer_and_seed_provenance(self):
        payload = json.loads(self.predictions.read_text(encoding="utf-8"))
        del payload["run_metadata"]["checkpoint_sha256"]
        self.predictions.write_text(json.dumps(payload), encoding="utf-8")
        with self.assertRaisesRegex(DatasetValidationError, "run_metadata missing fields"):
            score_predictions(self.manifest, self.predictions)


if __name__ == "__main__":
    unittest.main()
