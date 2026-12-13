import unittest

from adgi.foundation_skill_learner import (
    FoundationLearnerError, evaluate_validation_candidate,
    induce_and_record_candidate, induce_validation_skill, record_digest,
)
from adgi.foundation_skill_ledger import _empty_ledger, load_active_skill


def record(record_id, split, payload, expected_valid):
    row = {"id": record_id, "task_family": "employee_payload",
           "split": split, "split_family": f"{split}-family-{record_id}",
           "input": payload, "expected_valid": expected_valid}
    row["record_sha256"] = record_digest(row)
    return row


def training_rows():
    return [
        record("tr-001", "train", {"status": "active", "age": 25, "department": "A"}, True),
        record("tr-002", "train", {"status": "inactive", "age": 30, "department": "B"}, True),
        record("tr-003", "train", {"status": "active", "age": 35, "department": "A"}, True),
        record("tr-004", "train", {"status": "pending", "age": 30, "department": "A"}, False),
        record("tr-005", "train", {"status": "active", "age": 15, "department": "A"}, False),
        record("tr-006", "train", {"age": 30, "department": "A"}, False),
    ]


def learner_args():
    return {"skill_id": "employee-payload", "task_family": "employee_payload",
            "description": "Validate employee payload fields and observed boundaries.",
            "dataset_id": "employee-training-v1", "dataset_version": "1.0",
            "code_version": "git:test", "dependency_version": "stdlib",
            "validator_version": "adgi-validator-v1", "generator_id": "foundation-learner-v1"}


class FoundationSkillLearnerTests(unittest.TestCase):
    def test_induces_candidate_from_train_examples_and_retains_lineage(self):
        report = induce_validation_skill(training_rows(), **learner_args())
        self.assertEqual(report["status"], "candidate_induced")
        self.assertEqual(report["counts"], {"train": 6, "positive": 3, "negative": 3})
        self.assertEqual(report["inference"]["enums"]["status"], ["active", "inactive"])
        self.assertEqual(report["inference"]["ranges"]["age"], {"minimum": 25})
        self.assertIn("status", report["inference"]["required"])
        skill = report["candidate"]
        self.assertEqual(skill["provenance"]["split"], "train")
        self.assertEqual(len(skill["provenance"]["training_record_ids"]), 6)
        self.assertTrue(all(item["matched"] for item in report["training_fit"]))
        self.assertIn("not eligible", " ".join(skill["failure_boundaries"]))

    def test_ledger_receives_only_synthesized_candidate_and_no_auto_promotion(self):
        ledger = _empty_ledger()
        report = induce_and_record_candidate(ledger, training_rows(), **learner_args())
        self.assertEqual(report["status"], "candidate_induced")
        self.assertEqual(report["ledger_candidate"]["state"], "synthesized")
        self.assertEqual(ledger["active"], {})
        with self.assertRaises(Exception):
            load_active_skill(ledger, "employee-payload")

    def test_validation_screening_uses_unseen_validation_records_only(self):
        candidate = induce_validation_skill(training_rows(), **learner_args())["candidate"]
        validation = [
            record("va-001", "validation", {"status": "active", "age": 28, "department": "B"}, True),
            record("va-002", "validation", {"status": "archived", "age": 28, "department": "B"}, False),
        ]
        report = evaluate_validation_candidate(candidate, validation, validation_run_id="validation-run-001")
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
        rows = training_rows() + [
            record("sealed-001", "sealed_test", {"status": "active", "age": 99, "department": "A"}, False)
        ]
        with self.assertRaisesRegex(FoundationLearnerError, "TRAIN records only"):
            induce_validation_skill(rows, **learner_args())

    def test_validation_evaluator_rejects_sealed_rows(self):
        candidate = induce_validation_skill(training_rows(), **learner_args())["candidate"]
        sealed = [record("sealed-001", "sealed_test",
                         {"status": "active", "age": 28, "department": "A"}, True)]
        with self.assertRaisesRegex(FoundationLearnerError, "VALIDATION records only"):
            evaluate_validation_candidate(candidate, sealed, validation_run_id="sealed-should-reject")

    def test_record_hash_tampering_is_rejected(self):
        rows = training_rows()
        rows[0]["input"]["age"] = 100
        with self.assertRaisesRegex(FoundationLearnerError, "hash mismatch"):
            induce_validation_skill(rows, **learner_args())

    def test_insufficient_evidence_is_underdetermined_not_a_candidate(self):
        rows = training_rows()[:3]
        report = induce_validation_skill(rows, **learner_args())
        self.assertEqual(report["status"], "underdetermined")
        self.assertIsNone(report["candidate"])


    def test_training_lineage_ids_and_hashes_keep_record_order_aligned(self):
        rows = training_rows()
        report = induce_validation_skill(rows, **learner_args())
        provenance = report["candidate"]["provenance"]
        self.assertEqual(provenance["training_record_ids"], [row["id"] for row in rows])
        self.assertEqual(provenance["training_record_hashes"], [row["record_sha256"] for row in rows])

    def test_nested_json_values_do_not_crash_value_domain_inference(self):
        rows = [
            record("tr-n1", "train", {"status": "active", "age": 25, "meta": {"region": "A"}}, True),
            record("tr-n2", "train", {"status": "inactive", "age": 30, "meta": {"region": "B"}}, True),
            record("tr-n3", "train", {"status": "active", "age": 35, "meta": {"region": "A"}}, True),
            record("tr-n4", "train", {"status": "pending", "age": 30, "meta": {"region": "A"}}, False),
            record("tr-n5", "train", {"status": "active", "age": 15, "meta": {"region": "A"}}, False),
        ]
        report = induce_validation_skill(rows, **learner_args())
        self.assertEqual(report["status"], "candidate_induced")


    def test_validation_family_must_be_disjoint_from_train_families(self):
        candidate = induce_validation_skill(training_rows(), **learner_args())["candidate"]
        leaked = [record("va-leak", "validation",
                         {"status": "active", "age": 28, "department": "A"}, True)]
        leaked[0]["split_family"] = "train-family-tr-001"
        leaked[0]["record_sha256"] = record_digest(leaked[0])
        with self.assertRaisesRegex(FoundationLearnerError, "overlaps TRAIN lineage"):
            evaluate_validation_candidate(candidate, leaked, validation_run_id="leaked-family-run")

    def test_validation_hash_tampering_is_rejected(self):
        candidate = induce_validation_skill(training_rows(), **learner_args())["candidate"]
        rows = [record("va-001", "validation",
                       {"status": "active", "age": 28, "department": "A"}, True)]
        rows[0]["input"]["age"] = 29
        with self.assertRaisesRegex(FoundationLearnerError, "hash mismatch"):
            evaluate_validation_candidate(candidate, rows, validation_run_id="tampered-validation-run")


if __name__ == "__main__":
    unittest.main()
