import json
import tempfile
import unittest
from pathlib import Path

from adgi.foundation_corpus import build_manifest, validate_records, CorpusError, prepare_file


def sample(**overrides):
    row = {
        "id": "sample-1",
        "domain": "python",
        "topic": "resource-lifecycle",
        "task_type": "debugging",
        "difficulty": "L2",
        "scenario": "A file handle remains open after an exception.",
        "prompt": "Identify the resource leak and propose a safe fix.",
        "reference_answer": "Use a context manager so the file is closed on all exits.",
        "verification": {"status": "passed", "method": "unit_test", "evidence": "test-close",
                        "negative_case": {"input": {"path": "missing"}, "expected_failure_kind": "FileNotFoundError",
                                          "status": "passed", "evidence": "test-negative-close"}},
        "provenance": {
            "source_id": "ORIGINAL-001",
            "source_url": "https://example.invalid/original",
            "source_version": "1",
            "content_hash": "a" * 64,
        },
        "license": {
            "status": "approved_reuse",
            "reuse_allowed": True,
            "spdx": "CC0-1.0",
            "evidence_url": "https://example.invalid/license",
        },
        "review": {"status": "approved", "reviewer_class": "domain_expert"},
        "split": "train",
        "split_family": "python-resource-lifecycle-family-1",
    }
    row.update(overrides)
    if row.get("split") == "sealed_test" and "custody" not in row:
        row["custody"] = {"status": "LOCAL_NOT_BLIND"}
    return row


class FoundationCorpusTests(unittest.TestCase):
    def test_approved_and_verified_record_is_eligible(self):
        report = validate_records([sample()])
        self.assertEqual(report["training_eligible_count"], 1)
        self.assertEqual(report["quarantined_count"], 0)
        self.assertEqual(report["training_eligible"][0]["eligibility"], "training_eligible")

    def test_unknown_license_is_quarantined(self):
        row = sample()
        row["license"] = {"status": "review_required", "reuse_allowed": False, "spdx": "NOASSERTION",
                          "evidence_url": "https://example.invalid/license"}
        report = validate_records([row])
        self.assertEqual(report["status"], "no_eligible_records")
        self.assertEqual(report["training_eligible_count"], 0)
        self.assertIn("license_not_approved", report["quarantined"][0]["quarantine_reasons"])

    def test_generic_license_text_url_is_not_record_evidence(self):
        row = sample()
        row["license"]["evidence_url"] = "https://creativecommons.org/publicdomain/zero/1.0/"
        reasons = validate_records([row])["quarantined"][0]["quarantine_reasons"]
        self.assertIn("invalid_license_evidence_url", reasons)

    def test_approved_license_status_without_explicit_reuse_permission_is_quarantined(self):
        row = sample()
        row["license"]["reuse_allowed"] = False
        reasons = validate_records([row])["quarantined"][0]["quarantine_reasons"]
        self.assertIn("reuse_not_explicitly_allowed", reasons)

    def test_positive_only_verification_is_quarantined(self):
        row = sample()
        del row["verification"]["negative_case"]
        reasons = validate_records([row])["quarantined"][0]["quarantine_reasons"]
        self.assertIn("missing_negative_case", reasons)

    def test_negative_case_must_pass_with_evidence(self):
        row = sample()
        row["verification"]["negative_case"]["status"] = "not_run"
        reasons = validate_records([row])["quarantined"][0]["quarantine_reasons"]
        self.assertIn("negative_case_not_passed", reasons)

    def test_unreviewed_or_unverified_record_is_quarantined(self):
        row = sample()
        row["review"] = {"status": "pending"}
        row["verification"] = {"status": "not_run"}
        reasons = validate_records([row])["quarantined"][0]["quarantine_reasons"]
        self.assertIn("not_expert_reviewed", reasons)
        self.assertIn("not_independently_verified", reasons)

    def test_split_family_cannot_cross_splits(self):
        first = sample()
        second = sample(id="sample-2", split="sealed_test")
        report = validate_records([first, second])
        self.assertEqual(report["training_eligible_count"], 1)
        self.assertIn("split_family_leakage", report["quarantined"][0]["quarantine_reasons"])

    def test_exact_duplicate_is_quarantined(self):
        first = sample()
        second = sample(id="sample-2")
        report = validate_records([first, second])
        self.assertEqual(report["training_eligible_count"], 1)
        self.assertTrue(any(x.startswith("exact_duplicate_of:") for x in
                            report["quarantined"][0]["quarantine_reasons"]))

    def test_near_duplicate_is_quarantined(self):
        first = sample()
        second = sample(id="sample-2", prompt=first["prompt"] + " Please.")
        report = validate_records([first, second])
        self.assertEqual(report["training_eligible_count"], 1)
        self.assertTrue(any(x.startswith("near_duplicate_of:") for x in
                            report["quarantined"][0]["quarantine_reasons"]))

    def test_manifest_is_explicitly_not_trained(self):
        manifest = build_manifest(validate_records([sample()]))
        self.assertEqual(manifest["training_status"], "NOT_TRAINED")
        self.assertIsNone(manifest["model_checkpoint"])

    def test_local_sealed_test_is_never_claimed_as_blind(self):
        rows = [
            sample(id="train", split="train", split_family="family-train",
                   prompt="Train partition: validate local custody boundaries."),
            sample(id="validation", split="validation", split_family="family-validation",
                   prompt="Validation partition: verify the independent evaluation path."),
            sample(id="sealed", split="sealed_test", split_family="family-sealed",
                   prompt="Sealed partition: custody metadata must not imply blind status."),
        ]
        manifest = build_manifest(validate_records(rows))
        self.assertFalse(manifest["sealed_test_blind_ready"])
        self.assertEqual(manifest["sealed_test_custody_status"], {"LOCAL_NOT_BLIND": 1})
        self.assertTrue(manifest["external_custodian_required_for_blind_claims"])

    def test_sealed_test_without_custody_metadata_is_quarantined(self):
        row = sample(id="sealed-missing-custody", split="sealed_test", split_family="family-sealed")
        del row["custody"]
        report = validate_records([row])
        self.assertIn("missing_sealed_test_custody_metadata",
                      report["quarantined"][0]["quarantine_reasons"])

    def test_manifest_marks_missing_validation_and_sealed_test_as_incomplete(self):
        manifest = build_manifest(validate_records([sample()]))
        self.assertEqual(manifest["split_protocol_status"], "incomplete")
        self.assertEqual(manifest["training_readiness"], "blocked_missing_validation_or_sealed_test")
        self.assertEqual(manifest["training_status"], "NOT_TRAINED")
        self.assertEqual(manifest["training_eligibility_status"], "eligible_records_present")

    def test_training_and_evaluation_partitions_are_physically_separated(self):
        rows = [
            sample(id="train-1", split="train", split_family="family-train",
                   prompt="Train-only task: identify the resource leak."),
            sample(id="validation-1", split="validation", split_family="family-validation",
                   prompt="Validation-only task: identify the resource leak."),
            sample(id="sealed-1", split="sealed_test", split_family="family-sealed",
                   prompt="Sealed-only task: identify the resource leak."),
        ]
        report = validate_records(rows)
        self.assertEqual(report["training_eligible_count"], 1)
        self.assertEqual(report["validation_eligible_count"], 1)
        self.assertEqual(report["sealed_test_eligible_count"], 1)
        self.assertEqual({row["split"] for row in report["training_eligible"]}, {"train"})
        self.assertEqual({row["split"] for row in report["validation_eligible"]}, {"validation"})
        self.assertEqual({row["split"] for row in report["sealed_test_eligible"]}, {"sealed_test"})
        manifest = build_manifest(report)
        self.assertEqual(manifest["training_readiness"], "ready_for_training_data_review")
        self.assertEqual(manifest["training_eligible_count"], 1)
        self.assertEqual(manifest["eligible_split_counts"],
                         {"sealed_test": 1, "train": 1, "validation": 1})

    def test_prepared_files_never_mix_sealed_rows_into_training_file(self):
        rows = [
            sample(id="train-file", split="train", split_family="family-train",
                   prompt="Training file contains only this training case."),
            sample(id="validation-file", split="validation", split_family="family-validation",
                   prompt="Validation file contains only this validation case."),
            sample(id="sealed-file", split="sealed_test", split_family="family-sealed",
                   prompt="Sealed file contains only this sealed case."),
        ]
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "input.jsonl"
            source.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
            output = root / "prepared"
            manifest = prepare_file(source, output)
            training = [json.loads(line) for line in (output / "training_eligible.jsonl").read_text().splitlines()]
            validation = [json.loads(line) for line in (output / "validation_eligible.jsonl").read_text().splitlines()]
            sealed = [json.loads(line) for line in (output / "sealed_test_eligible.jsonl").read_text().splitlines()]
            self.assertEqual([row["id"] for row in training], ["train-file"])
            self.assertEqual([row["id"] for row in validation], ["validation-file"])
            self.assertEqual([row["id"] for row in sealed], ["sealed-file"])
            self.assertEqual(manifest["training_input_scope"], "TRAIN partition only; validation and sealed_test are emitted to separate files and must never be passed to a trainer.")

    def test_quarantined_validation_or_sealed_rows_do_not_make_training_ready(self):
        rows = [
            sample(id="train-ready", split="train", split_family="family-train",
                   prompt="Training record eligible."),
            sample(id="validation-blocked", split="validation", split_family="family-validation",
                   prompt="Validation record awaiting review.",
                   review={"status": "pending", "reviewer_class": None}),
            sample(id="sealed-blocked", split="sealed_test", split_family="family-sealed",
                   prompt="Sealed record awaiting review.",
                   verification={"status": "not_run", "method": "manual", "evidence": None}),
        ]
        manifest = build_manifest(validate_records(rows))
        self.assertEqual(manifest["training_readiness"], "blocked_missing_validation_or_sealed_test")
        self.assertEqual(manifest["eligible_split_counts"], {"train": 1})

    def test_invalid_input_and_threshold_rejected(self):
        with self.assertRaises(CorpusError):
            validate_records({})
        with self.assertRaises(CorpusError):
            validate_records([], near_duplicate_threshold=0.1)


if __name__ == "__main__":
    unittest.main()
