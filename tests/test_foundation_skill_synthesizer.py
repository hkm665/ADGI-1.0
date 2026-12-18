import unittest

from adgi.foundation_skill_synthesizer import (
    FoundationSynthesisError, screen_rule_candidate_on_validation,
    synthesize_and_record_candidate, synthesize_rule_skill, source_example_digest,
)
from adgi.foundation_skill_ledger import _empty_ledger, load_active_skill


def record(record_id, split, payload, expected_valid):
    row = {"id": record_id, "task_family": "employee_payload",
           "partition": split, "split_family": f"{split}-family-{record_id}",
           "input": payload, "expected_valid": expected_valid}
    row["record_sha256"] = source_example_digest(row)
    return row


def source_examples():
    return [
        record("tr-001", "synthesis_input", {"status": "active", "age": 25, "department": "A"}, True),
        record("tr-002", "synthesis_input", {"status": "inactive", "age": 30, "department": "B"}, True),
        record("tr-003", "synthesis_input", {"status": "active", "age": 35, "department": "A"}, True),
        record("tr-004", "synthesis_input", {"status": "pending", "age": 30, "department": "A"}, False),
        record("tr-005", "synthesis_input", {"status": "active", "age": 15, "department": "A"}, False),
        record("tr-006", "synthesis_input", {"age": 30, "department": "A"}, False),
    ]


def synthesis_args():
    return {"skill_id": "employee-payload", "task_family": "employee_payload",
            "description": "Validate employee payload fields and observed boundaries.",
            "dataset_id": "employee-source-example-v1", "dataset_version": "1.0",
            "code_version": "git:test", "dependency_version": "stdlib",
            "validator_version": "adgi-validator-v1", "generator_id": "foundation-synthesizer-v1"}


class FoundationSkillSynthesizerTests(unittest.TestCase):
    def test_synthesizes_candidate_from_source_examples_and_retains_lineage(self):
        report = synthesize_rule_skill(source_examples(), **synthesis_args())
        self.assertEqual(report["status"], "rule_candidate_synthesized")
        self.assertEqual(report["counts"], {"source_examples": 6, "positive": 3, "negative": 3})
        self.assertEqual(report["inference"]["enums"]["status"], ["active", "inactive"])
        self.assertEqual(report["inference"]["ranges"]["age"], {"minimum": 25})
        self.assertIn("status", report["inference"]["required"])
        skill = report["candidate"]
        self.assertEqual(skill["provenance"]["source_partition"], "synthesis_input")
        self.assertEqual(len(skill["provenance"]["source_example_ids"]), 6)
        self.assertTrue(all(item["matched"] for item in report["source_example_fit"]))
        self.assertIn("not eligible", " ".join(skill["failure_boundaries"]))

    def test_ledger_receives_only_synthesized_candidate_and_no_auto_promotion(self):
        ledger = _empty_ledger()
        report = synthesize_and_record_candidate(ledger, source_examples(), **synthesis_args())
        self.assertEqual(report["status"], "rule_candidate_synthesized")
        self.assertEqual(report["ledger_candidate"]["state"], "synthesized")
        self.assertEqual(ledger["active"], {})
        with self.assertRaises(Exception):
            load_active_skill(ledger, "employee-payload")

    def test_validation_screening_uses_unseen_validation_records_only(self):
        candidate = synthesize_rule_skill(source_examples(), **synthesis_args())["candidate"]
        validation = [
            record("va-001", "validation", {"status": "active", "age": 28, "department": "B"}, True),
            record("va-002", "validation", {"status": "archived", "age": 28, "department": "B"}, False),
        ]
        report = screen_rule_candidate_on_validation(candidate, validation, validation_run_id="validation-run-001")
        self.assertEqual(report["status"], "passed")
        self.assertEqual(report["validation_count"], 2)
        self.assertTrue(report["independent_oracle_required"])
        self.assertEqual(report["validation_run_id"], "validation-run-001")
        self.assertEqual(report["validation_split"], "validation")
        self.assertEqual(report["validation_pass_count"], 2)
        self.assertEqual(len(report["validation_report_sha256"]), 64)
        self.assertEqual(len(report["validation_dataset_sha256"]), 64)
        self.assertFalse(report["sealed_test_accessed"])
        self.assertFalse(report["promotion_performed"])

    def test_induction_rejects_validation_or_sealed_rows(self):
        rows = source_examples() + [
            record("sealed-001", "sealed_test", {"status": "active", "age": 99, "department": "A"}, False)
        ]
        with self.assertRaisesRegex(FoundationSynthesisError, "SYNTHESIS_INPUT examples only"):
            synthesize_rule_skill(rows, **synthesis_args())

    def test_validation_evaluator_rejects_sealed_rows(self):
        candidate = synthesize_rule_skill(source_examples(), **synthesis_args())["candidate"]
        sealed = [record("sealed-001", "sealed_test",
                         {"status": "active", "age": 28, "department": "A"}, True)]
        with self.assertRaisesRegex(FoundationSynthesisError, "VALIDATION records only"):
            screen_rule_candidate_on_validation(candidate, sealed, validation_run_id="sealed-should-reject")

    def test_record_hash_tampering_is_rejected(self):
        rows = source_examples()
        rows[0]["input"]["age"] = 100
        with self.assertRaisesRegex(FoundationSynthesisError, "hash mismatch"):
            synthesize_rule_skill(rows, **synthesis_args())

    def test_insufficient_evidence_is_underdetermined_not_a_candidate(self):
        rows = source_examples()[:3]
        report = synthesize_rule_skill(rows, **synthesis_args())
        self.assertEqual(report["status"], "underdetermined")
        self.assertIsNone(report["candidate"])


    def test_source_example_lineage_ids_and_hashes_keep_record_order_aligned(self):
        rows = source_examples()
        report = synthesize_rule_skill(rows, **synthesis_args())
        provenance = report["candidate"]["provenance"]
        self.assertEqual(provenance["source_example_ids"], [row["id"] for row in rows])
        self.assertEqual(provenance["source_example_hashes"], [row["record_sha256"] for row in rows])

    def test_nested_json_values_do_not_crash_value_domain_inference(self):
        rows = [
            record("tr-n1", "synthesis_input", {"status": "active", "age": 25, "meta": {"region": "A"}}, True),
            record("tr-n2", "synthesis_input", {"status": "inactive", "age": 30, "meta": {"region": "B"}}, True),
            record("tr-n3", "synthesis_input", {"status": "active", "age": 35, "meta": {"region": "A"}}, True),
            record("tr-n4", "synthesis_input", {"status": "pending", "age": 30, "meta": {"region": "A"}}, False),
            record("tr-n5", "synthesis_input", {"status": "active", "age": 15, "meta": {"region": "A"}}, False),
        ]
        report = synthesize_rule_skill(rows, **synthesis_args())
        self.assertEqual(report["status"], "rule_candidate_synthesized")


    def test_validation_family_must_be_disjoint_from_source_example_families(self):
        candidate = synthesize_rule_skill(source_examples(), **synthesis_args())["candidate"]
        leaked = [record("va-leak", "validation",
                         {"status": "active", "age": 28, "department": "A"}, True)]
        leaked[0]["split_family"] = "synthesis_input-family-tr-001"
        leaked[0]["record_sha256"] = source_example_digest(leaked[0])
        with self.assertRaisesRegex(FoundationSynthesisError, "overlaps SYNTHESIS_INPUT lineage"):
            screen_rule_candidate_on_validation(candidate, leaked, validation_run_id="leaked-family-run")

    def test_validation_hash_tampering_is_rejected(self):
        candidate = synthesize_rule_skill(source_examples(), **synthesis_args())["candidate"]
        rows = [record("va-001", "validation",
                       {"status": "active", "age": 28, "department": "A"}, True)]
        rows[0]["input"]["age"] = 29
        with self.assertRaisesRegex(FoundationSynthesisError, "hash mismatch"):
            screen_rule_candidate_on_validation(candidate, rows, validation_run_id="tampered-validation-run")


if __name__ == "__main__":
    unittest.main()
