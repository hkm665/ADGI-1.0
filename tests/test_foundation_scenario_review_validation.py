import unittest

from scripts.validate_foundation_scenario_reviews import validate_review_packet


def approved_row(rid="case-1"):
    return {
        "id": rid,
        "review": {
            "decision": "approved",
            "reviewer": "expert@example.org",
            "reviewed_at": "2026-12-24T08:00:00Z",
            "case_specific_acceptance_criteria": ["Observed output matches expected invariant"],
            "review_reference": "review-ticket-123",
        },
        "independent_verification": {
            "status": "passed",
            "validator": "validator@example.org",
            "environment": "isolated CI image",
            "tool_versions": {"python": "3.12"},
            "input_fixture_ref": "fixture:case-1",
            "execution_command": "python verify_case.py",
            "observed_output_ref": "artifact:case-1",
            "evidence_sha256": "a" * 64,
        },
    }


class ReviewValidationTests(unittest.TestCase):
    def test_complete_human_review_is_valid_but_not_training_approved(self):
        result = validate_review_packet({"records": [approved_row()]})
        self.assertTrue(result["review_evidence_valid"])
        self.assertEqual(result["review_approved_ids"], ["case-1"])
        self.assertEqual(result["training_eligible_ids"], [])
        self.assertEqual(result["training_eligibility"], "NOT_GRANTED_BY_REVIEW_VALIDATOR")

    def test_approval_without_independent_verification_fails_closed(self):
        row = approved_row()
        row["independent_verification"]["status"] = "not_run"
        result = validate_review_packet({"records": [row]})
        self.assertFalse(result["review_evidence_valid"])
        self.assertEqual(result["review_approved_ids"], [])
        self.assertTrue(any(x["field"] == "independent_verification.status" for x in result["errors"]))

    def test_rejection_does_not_require_approval_evidence(self):
        result = validate_review_packet({"records": [{
            "id": "case-x", "review": {"decision": "rejected"}
        }]})
        self.assertTrue(result["review_evidence_valid"])
        self.assertEqual(result["review_rejected_ids"], ["case-x"])

    def test_pending_decision_is_not_silently_accepted(self):
        result = validate_review_packet({"records": [{
            "id": "case-x", "review": {"decision": "pending"}
        }]})
        self.assertFalse(result["review_evidence_valid"])

    def test_duplicate_ids_are_rejected(self):
        with self.assertRaises(ValueError):
            validate_review_packet({"records": [{"id": "x"}, {"id": "x"}]})


if __name__ == "__main__":
    unittest.main()
