import unittest

from scripts.build_foundation_cognitive_task_proposals import build_cognitive_task_proposals


class FoundationCognitiveTaskProposalTests(unittest.TestCase):
    def test_derives_multiple_reviewable_modes_from_case_evidence(self):
        source = {
            "dataset": "batch",
            "version": "1.0",
            "records": [{
                "id": "PY-001", "domain": "Python", "scenario": "Race",
                "context": "Two workers race to claim one task.",
                "task": {"type": "diagnose_design_verify", "prompt": "Explain the race."},
                "expected_solution": "Use a lock for threads, or a database uniqueness constraint across processes.",
                "failure_modes": ["Both workers may observe the task as free."],
                "verification": {"method": "Barrier-synchronized concurrent test"},
                "difficulty": "intermediate",
            }],
        }
        original = repr(source)
        result = build_cognitive_task_proposals(source)
        self.assertEqual(repr(source), original)
        item = result["records"][0]
        modes = {x["mode"] for x in item["task_variants"]}
        self.assertIn("causal_trace_and_failure_prediction", modes)
        self.assertIn("counterfactual_condition_change", modes)
        self.assertIn("tradeoff_and_boundary_comparison", modes)
        self.assertIn("independent_verification_design", modes)
        self.assertEqual(item["review"]["status"], "pending")
        self.assertEqual(item["training_eligibility"], "not_approved")
        self.assertIsNone(item["difficulty_review"]["proposed_level"])
        self.assertFalse(result["policy"]["difficulty_is_inferred"])

    def test_missing_source_evidence_does_not_create_factual_variants(self):
        result = build_cognitive_task_proposals({"records": [{"id": "EMPTY"}]})
        item = result["records"][0]
        self.assertEqual(
            [x["mode"] for x in item["task_variants"]],
            ["expert_completion_required"],
        )
        self.assertIsNone(item["difficulty_review"]["proposed_level"])
        self.assertEqual(item["training_eligibility"], "not_approved")

    def test_difficulty_output_is_transparent_signals_not_a_level(self):
        result = build_cognitive_task_proposals({"records": [{
            "id": "A", "context": "Context",
            "task": {"prompt": "Prompt"},
            "expected_solution": "Use A or B.",
            "failure_modes": ["one", "two"],
            "verification": {"method": "Run a test"},
        }]})
        review = result["records"][0]["difficulty_review"]
        self.assertTrue(review["signals"]["has_multiple_failure_modes"])
        self.assertTrue(review["signals"]["solution_mentions_conditional_or_alternative_paths"])
        self.assertTrue(review["signals"]["verification_method_present"])
        self.assertIsNone(review["proposed_level"])

    def test_rejects_duplicate_ids_and_non_object_records(self):
        with self.assertRaisesRegex(ValueError, "unique"):
            build_cognitive_task_proposals({"records": [{"id": "x"}, {"id": "x"}]})
        with self.assertRaisesRegex(ValueError, "object"):
            build_cognitive_task_proposals({"records": ["bad"]})


if __name__ == "__main__":
    unittest.main()
