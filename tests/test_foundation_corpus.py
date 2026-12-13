import unittest

from adgi.foundation_corpus import build_manifest, validate_records, CorpusError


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
        "verification": {"status": "passed", "method": "unit_test", "evidence": "test-close"},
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

    def test_approved_license_status_without_explicit_reuse_permission_is_quarantined(self):
        row = sample()
        row["license"]["reuse_allowed"] = False
        reasons = validate_records([row])["quarantined"][0]["quarantine_reasons"]
        self.assertIn("reuse_not_explicitly_allowed", reasons)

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

    def test_manifest_marks_missing_validation_and_sealed_test_as_incomplete(self):
        manifest = build_manifest(validate_records([sample()]))
        self.assertEqual(manifest["split_protocol_status"], "incomplete")
        self.assertEqual(manifest["training_readiness"], "blocked_missing_validation_or_sealed_test")
        self.assertEqual(manifest["training_status"], "NOT_TRAINED")
        self.assertEqual(manifest["training_eligibility_status"], "eligible_records_present")

    def test_invalid_input_and_threshold_rejected(self):
        with self.assertRaises(CorpusError):
            validate_records({})
        with self.assertRaises(CorpusError):
            validate_records([], near_duplicate_threshold=0.1)


if __name__ == "__main__":
    unittest.main()
