import json
import tempfile
import unittest
from pathlib import Path

from adgi.annotation_audit import AnnotationAuditError, audit_annotation_dataset
from adgi.runtime import _HANDLERS, run_workflow

ROOT = Path(__file__).resolve().parents[1]


class AnnotationAuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.original = json.loads((ROOT / "examples/language_grounding_zh/alpha65_5000_dataset.json").read_text(encoding="utf-8"))
        cls.clean = json.loads((ROOT / "examples/language_grounding_zh/alpha66_5000_leakfree_dataset.json").read_text(encoding="utf-8"))

    def test_original_dataset_audit_finds_exact_text_leakage(self):
        report = audit_annotation_dataset(self.original)
        self.assertEqual(report["integrity"]["invalid_annotation_count"], 0)
        self.assertGreater(len(report["integrity"]["cross_split_exact_text_leakage"]), 0)
        self.assertGreater(report["integrity"]["duplicate_texts_within_split_count"], 0)
        self.assertEqual(report["human_annotation_status"], "explicitly_not_human_annotated")
        self.assertEqual(report["release_readiness"], "blocked")

    def test_derived_dataset_has_no_exact_text_leakage_or_duplicates(self):
        report = audit_annotation_dataset(self.clean)
        self.assertEqual(report["integrity"]["invalid_annotation_count"], 0)
        self.assertEqual(report["integrity"]["duplicate_ids"], {})
        self.assertEqual(report["integrity"]["duplicate_texts_within_split_count"], 0)
        self.assertEqual(report["integrity"]["cross_split_exact_text_leakage"], {})
        self.assertEqual(report["integrity"]["fixed_oov_example_count"], 70)
        self.assertEqual(report["integrity"]["fixed_oov_unique_skeletons"], 26)
        self.assertEqual(report["split_summary"]["training"]["examples"], 3943)
        self.assertEqual(report["split_summary"]["holdout"]["examples"], 980)
        self.assertEqual(report["release_readiness"], "blocked")  # synthetic provenance remains a hard gate

    def test_audit_rejects_missing_required_splits(self):
        with self.assertRaisesRegex(AnnotationAuditError, "training and holdout"):
            audit_annotation_dataset({"training": []})

    def test_audit_flags_invalid_span_boundaries(self):
        data = {"provenance": "human annotated by reviewer", "training": [
            {"id":"t1","text":"甲乙","spans":[{"start":0,"end":3,"label":"ACTOR"}]}],
            "holdout": [{"id":"h1","text":"丙丁","spans":[]}]}
        report = audit_annotation_dataset(data)
        self.assertEqual(report["integrity"]["invalid_annotation_count"], 1)

    def test_audit_handles_nested_tree_annotations(self):
        data = json.loads((ROOT / "examples/language_grounding_zh/nested_structure_toy.json").read_text(encoding="utf-8"))
        report = audit_annotation_dataset(data)
        self.assertEqual(report["totals"]["nested_examples"], 6)
        self.assertEqual(report["integrity"]["invalid_annotation_count"], 0)

    def test_annotation_audit_is_runtime_registered(self):
        self.assertIn("annotation_dataset_audit", _HANDLERS)
        workflow = {"schema_version":1,"name":"annotation-audit-smoke","tasks":[
            {"id":"audit","type":"annotation_dataset_audit","input":{"dataset":self.clean}}]}
        with tempfile.TemporaryDirectory() as tmp:
            report = run_workflow(workflow, state_path=Path(tmp) / "state.json", run_id="annotation-audit-smoke")
        self.assertEqual(report["summary"]["failed"], 0)


if __name__ == "__main__":
    unittest.main()
