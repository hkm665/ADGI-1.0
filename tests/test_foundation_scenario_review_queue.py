import unittest

from scripts.build_foundation_scenario_review_queue import build_review_queue


class FoundationScenarioReviewQueueTests(unittest.TestCase):
    def test_builds_pending_queue_without_approving_or_mutating_source(self):
        source = {
            "dataset": "batch",
            "version": "1.0",
            "records": [{
                "id": "PY-001", "domain": "Python", "scenario": "Race",
                "context": "Two workers race.", "task": {"type": "diagnose", "prompt": "Explain."},
                "expected_solution": "Use a lock.", "verification": {"method": "Barrier test",
                "acceptance": "generic"}, "difficulty": "intermediate",
                "provenance": {"review_status": "needs_domain_expert_review"},
                "failure_modes": ["Both workers may enter the critical section."],
            }],
        }
        original = repr(source)
        queue = build_review_queue(source)
        self.assertEqual(repr(source), original)
        self.assertEqual(queue["queue_record_count"], 1)
        item = queue["records"][0]
        self.assertEqual(item["review"]["decision"], "pending")
        self.assertIsNone(item["review"]["case_specific_acceptance_criteria"])
        self.assertEqual(item["independent_verification"]["status"], "not_run")
        self.assertEqual(item["training_eligibility"], "not_approved")
        self.assertFalse(queue["policy"]["training_eligibility_granted"])
        draft = item["acceptance_criteria_draft"]
        self.assertEqual(draft["status"], "machine_drafted_pending_expert_review")
        rendered = " ".join(check["observable"] for check in draft["criteria"])
        self.assertIn("Barrier test", rendered)
        self.assertIn("Use a lock.", rendered)
        self.assertIn("Both workers may enter", rendered)
        self.assertFalse(queue["policy"]["machine_drafted_criteria_are_approved"])

    def test_case_specific_drafts_change_with_case_evidence(self):
        records = [
            {"id": "A", "expected_solution": "Use a lock.",
             "verification": {"method": "Barrier concurrency test"},
             "failure_modes": ["double entry"]},
            {"id": "B", "expected_solution": "Use Decimal from strings.",
             "verification": {"method": "decimal boundary and rounding test"},
             "failure_modes": ["binary float drift"]},
        ]
        queue = build_review_queue({"records": records})
        first = queue["records"][0]["acceptance_criteria_draft"]["criteria"]
        second = queue["records"][1]["acceptance_criteria_draft"]["criteria"]
        self.assertNotEqual(first, second)
        self.assertIn("Barrier concurrency test", " ".join(x["observable"] for x in first))
        self.assertIn("Decimal from strings", " ".join(x["observable"] for x in second))

    def test_missing_evidence_is_explicit_not_invented(self):
        queue = build_review_queue({"records": [{"id": "C"}]})
        draft = queue["records"][0]["acceptance_criteria_draft"]
        rendered = " ".join(check["observable"] for check in draft["criteria"])
        self.assertIn("must specify an executable verification method", rendered)
        self.assertIn("must supply and review an expected solution", rendered)
        self.assertIn("must define relevant negative cases", rendered)

    def test_rejects_duplicate_ids(self):
        row = {"id": "same"}
        with self.assertRaisesRegex(ValueError, "unique"):
            build_review_queue({"records": [row, row]})

    def test_rejects_non_object_record(self):
        with self.assertRaisesRegex(ValueError, "object"):
            build_review_queue({"records": ["not-a-record"]})


if __name__ == "__main__":
    unittest.main()
