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

    def test_rejects_duplicate_ids(self):
        row = {"id": "same"}
        with self.assertRaisesRegex(ValueError, "unique"):
            build_review_queue({"records": [row, row]})

    def test_rejects_non_object_record(self):
        with self.assertRaisesRegex(ValueError, "object"):
            build_review_queue({"records": ["not-a-record"]})


if __name__ == "__main__":
    unittest.main()
