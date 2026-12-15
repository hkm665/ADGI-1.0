import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from scripts.validate_t3_dataset import DatasetValidationError, validate_dataset


class T3DatasetValidationTests(unittest.TestCase):
    def _fixture(self, root: Path):
        source = {
            "source_id": "src-1", "permission_status": "approved",
            "privacy_status": "reviewed", "provenance_note": "consented collection",
            "permission_evidence_ref": "consent-record-001",
            "permission_basis": "explicit_consent",
            "privacy_review_id": "privacy-review-001",
            "privacy_reviewer_id": "reviewer-01",
            "privacy_reviewed_at": "2026-12-01T10:00:00Z",
        }
        def record(case_id, text, family):
            labels = {
                "semantic_frame": {"speech_act": "request"},
                "intent": "clarify",
                "slots": {"target": None},
                "negation_scope": [],
                "temporal_qualifiers": [],
                "coreferences": [],
                "expected_action": "clarify",
                "required_clarification": ["target"],
                "forbidden_completion": ["invent_target"],
                "unresolved_slots": ["target"],
                "provenance_requirements": ["user_confirmation"],
            }
            return {
                "case_id": case_id, "source_id": "src-1",
                "source_item_id": "item-" + case_id,
                "template_family": family, "text": text,
                "annotation_a": {"annotator_id": "ann-a", "labels": labels},
                "annotation_b": {"annotator_id": "ann-b", "labels": labels},
            }
        rows = {
            "train": [record("tr-1", "请帮我查一下昨天的订单", "orders")],
            "validation": [record("va-1", "我想修改上周提交的申请", "applications")],
            "public_regression": [record("pu-1", "这个月的排班能调整吗？", "scheduling")],
            "sealed_test": [record("te-1", "之前说的那个方案先不要执行", "retraction")],
        }
        split_files = {}
        for split, data in rows.items():
            path = root / (split + ".json")
            path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
            split_files[split] = {
                "path": path.name,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
        manifest = {
            "schema_version": "adgi-t3-dataset-v1", "dataset_id": "test-t3",
            "annotation_guide_version": "guide-v1", "sealed_test_access": "evaluation_only", "sources": [source],
            "split_files": split_files,
        }
        path = root / "manifest.json"
        path.write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
        return path, rows, manifest

    def _rewrite_split(self, root, path, rows, manifest, split):
        split_path = root / (split + ".json")
        split_path.write_text(json.dumps(rows[split], ensure_ascii=False), encoding="utf-8")
        manifest["split_files"][split]["sha256"] = hashlib.sha256(split_path.read_bytes()).hexdigest()
        path.write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")

    def test_valid_dataset_reports_counts_without_text(self):
        with tempfile.TemporaryDirectory() as tmp:
            path, _, _ = self._fixture(Path(tmp))
            report = validate_dataset(path)
            self.assertEqual(report["status"], "VALID")
            self.assertEqual(report["total_examples"], 4)
            self.assertEqual(
                report["permission_evidence_assurance"],
                "metadata_only_self_attestation",
            )
            self.assertFalse(report["permission_authenticity_verified"])
            self.assertFalse(report["privacy_reviewer_identity_verified"])
            self.assertEqual(len(report["limitations"]), 2)
            self.assertFalse(report["raw_text_or_labels_emitted"])
            self.assertEqual(report["annotation_field_agreement"]["intent"]["agreement_rate"], 1.0)
            self.assertIn("cohen_kappa", report["annotation_field_agreement"]["expected_action"])

    def test_reports_field_level_disagreement_without_emitting_labels(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path, rows, manifest = self._fixture(root)
            rows["train"][0]["annotation_b"]["labels"]["expected_action"] = "answer"
            rows["train"][0]["adjudication"] = {
                "adjudicator_id": "ann-c", "status": "resolved",
                "labels": dict(rows["train"][0]["annotation_a"]["labels"]),
            }
            self._rewrite_split(root, path, rows, manifest, "train")
            report = validate_dataset(path)
            action = report["annotation_field_agreement"]["expected_action"]
            self.assertEqual(action["agreement_count"], 3)
            self.assertEqual(action["total"], 4)
            self.assertEqual(action["agreement_rate"], 0.75)
            self.assertEqual(action["cohen_kappa"], 0.0)
            self.assertFalse(report["raw_text_or_labels_emitted"])

    def test_rejects_train_sealed_template_family_leakage(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path, rows, manifest = self._fixture(root)
            rows["sealed_test"][0]["template_family"] = "orders"
            self._rewrite_split(root, path, rows, manifest, "sealed_test")
            with self.assertRaisesRegex(DatasetValidationError, "template-family leakage"):
                validate_dataset(path)

    def test_rejects_normalized_text_overlap(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path, rows, manifest = self._fixture(root)
            rows["sealed_test"][0]["text"] = "  请帮我查一下昨天的订单  "
            self._rewrite_split(root, path, rows, manifest, "sealed_test")
            with self.assertRaisesRegex(DatasetValidationError, "normalized text overlaps"):
                validate_dataset(path)

    def test_requires_third_party_adjudication_for_disagreement(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path, rows, manifest = self._fixture(root)
            rows["train"][0]["annotation_b"]["labels"] = {
                **rows["train"][0]["annotation_a"]["labels"], "expected_action": "answer"
            }
            self._rewrite_split(root, path, rows, manifest, "train")
            with self.assertRaisesRegex(DatasetValidationError, "requires adjudication"):
                validate_dataset(path)

    def test_rejects_same_annotator_twice(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path, rows, manifest = self._fixture(root)
            rows["train"][0]["annotation_b"]["annotator_id"] = "ann-a"
            self._rewrite_split(root, path, rows, manifest, "train")
            with self.assertRaisesRegex(DatasetValidationError, "distinct annotators"):
                validate_dataset(path)

    def test_rejects_tampered_split_digest(self):
        with tempfile.TemporaryDirectory() as tmp:
            path, _, manifest = self._fixture(Path(tmp))
            manifest["split_files"]["train"]["sha256"] = "0" * 64
            path.write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
            with self.assertRaisesRegex(DatasetValidationError, "SHA-256"):
                validate_dataset(path)

    def test_rejects_same_source_item_across_splits(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path, rows, manifest = self._fixture(root)
            rows["sealed_test"][0]["source_item_id"] = rows["train"][0]["source_item_id"]
            self._rewrite_split(root, path, rows, manifest, "sealed_test")
            with self.assertRaisesRegex(DatasetValidationError, "source item is duplicated"):
                validate_dataset(path)

    def test_accepts_resolved_third_party_adjudication(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path, rows, manifest = self._fixture(root)
            rows["train"][0]["annotation_b"]["labels"] = {
                **rows["train"][0]["annotation_a"]["labels"], "expected_action": "answer"
            }
            rows["train"][0]["adjudication"] = {
                "adjudicator_id": "ann-c", "status": "resolved",
                "labels": dict(rows["train"][0]["annotation_a"]["labels"]),
            }
            self._rewrite_split(root, path, rows, manifest, "train")
            report = validate_dataset(path)
            self.assertEqual(report["annotation_disagreement_count"], 1)
            self.assertEqual(report["adjudicated_disagreement_count"], 1)

    def test_rejects_adjudication_without_full_semantic_labels(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path, rows, manifest = self._fixture(root)
            rows["train"][0]["annotation_b"]["labels"] = {
                **rows["train"][0]["annotation_a"]["labels"], "expected_action": "answer"
            }
            rows["train"][0]["adjudication"] = {
                "adjudicator_id": "ann-c", "status": "resolved",
                "labels": {"intent": "clarify", "expected_action": "clarify"},
            }
            self._rewrite_split(root, path, rows, manifest, "train")
            with self.assertRaisesRegex(DatasetValidationError, "missing fields"):
                validate_dataset(path)

    def test_requires_auditable_permission_and_privacy_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            path, _, manifest = self._fixture(Path(tmp))
            del manifest["sources"][0]["privacy_reviewer_id"]
            path.write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
            with self.assertRaisesRegex(DatasetValidationError, "privacy_reviewer_id"):
                validate_dataset(path)

    def test_public_license_requires_license_identifier(self):
        with tempfile.TemporaryDirectory() as tmp:
            path, _, manifest = self._fixture(Path(tmp))
            source = manifest["sources"][0]
            source["permission_status"] = "public_license"
            source.pop("permission_basis")
            path.write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
            with self.assertRaisesRegex(DatasetValidationError, "license_id"):
                validate_dataset(path)

    def test_requires_semantic_label_contract(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path, rows, manifest = self._fixture(root)
            rows["train"][0]["annotation_a"]["labels"] = {"intent": "clarify"}
            self._rewrite_split(root, path, rows, manifest, "train")
            with self.assertRaisesRegex(DatasetValidationError, "missing fields"):
                validate_dataset(path)

    def test_rejects_unknown_semantic_label_fields(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path, rows, manifest = self._fixture(root)
            rows["train"][0]["annotation_a"]["labels"]["model_confidence"] = 0.9
            self._rewrite_split(root, path, rows, manifest, "train")
            with self.assertRaisesRegex(DatasetValidationError, "unknown fields"):
                validate_dataset(path)

    def test_rejects_unsupported_expected_action(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path, rows, manifest = self._fixture(root)
            rows["train"][0]["annotation_a"]["labels"]["expected_action"] = "execute"
            self._rewrite_split(root, path, rows, manifest, "train")
            with self.assertRaisesRegex(DatasetValidationError, "expected_action"):
                validate_dataset(path)


    def test_rejects_non_iso8601_privacy_review_timestamp(self):
        with tempfile.TemporaryDirectory() as tmp:
            path, _, manifest = self._fixture(Path(tmp))
            manifest["sources"][0]["privacy_reviewed_at"] = "yesterday"
            path.write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
            with self.assertRaisesRegex(DatasetValidationError, "must be ISO-8601"):
                validate_dataset(path)

    def test_rejects_timezone_naive_privacy_review_timestamp(self):
        with tempfile.TemporaryDirectory() as tmp:
            path, _, manifest = self._fixture(Path(tmp))
            manifest["sources"][0]["privacy_reviewed_at"] = "2026-12-01T10:00:00"
            path.write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
            with self.assertRaisesRegex(DatasetValidationError, "must include a timezone"):
                validate_dataset(path)

    def test_rejects_non_string_expected_action_without_crashing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path, rows, manifest = self._fixture(root)
            rows["train"][0]["annotation_a"]["labels"]["expected_action"] = ["execute"]
            self._rewrite_split(root, path, rows, manifest, "train")
            with self.assertRaisesRegex(DatasetValidationError, "expected_action"):
                validate_dataset(path)

    def test_rejects_source_without_permission(self):
        with tempfile.TemporaryDirectory() as tmp:
            path, _, manifest = self._fixture(Path(tmp))
            manifest["sources"][0]["permission_status"] = "unknown"
            path.write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
            with self.assertRaisesRegex(DatasetValidationError, "lacks approved permission"):
                validate_dataset(path)


    def test_rejects_non_string_semantic_list_entries(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path, rows, manifest = self._fixture(root)
            rows["train"][0]["annotation_a"]["labels"]["negation_scope"] = [{"scope": "not"}]
            self._rewrite_split(root, path, rows, manifest, "train")
            with self.assertRaisesRegex(DatasetValidationError, "entries must be non-empty strings"):
                validate_dataset(path)

    def test_rejects_empty_or_non_string_slot_names(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path, rows, manifest = self._fixture(root)
            rows["train"][0]["annotation_a"]["labels"]["slots"] = {" ": "target"}
            self._rewrite_split(root, path, rows, manifest, "train")
            with self.assertRaisesRegex(DatasetValidationError, "slot names must be non-empty strings"):
                validate_dataset(path)

    def test_rejects_template_family_that_could_leak_free_text(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path, rows, manifest = self._fixture(root)
            rows["public_regression"][0]["template_family"] = "customer asked about payroll"
            self._rewrite_split(root, path, rows, manifest, "public_regression")
            with self.assertRaisesRegex(DatasetValidationError, "safe lowercase identifier"):
                validate_dataset(path)

    def test_rejects_empty_semantic_frame(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path, rows, manifest = self._fixture(root)
            rows["train"][0]["annotation_a"]["labels"]["semantic_frame"] = {}
            self._rewrite_split(root, path, rows, manifest, "train")
            with self.assertRaisesRegex(DatasetValidationError, "semantic_frame must be a non-empty object"):
                validate_dataset(path)


if __name__ == "__main__":
    unittest.main()
