import unittest

from scripts.audit_native_dialogue_outputs import audit, longest_run


class DialogueOutputAuditTests(unittest.TestCase):
    def test_detects_utf8_replacement_and_repetition(self):
        report = audit([{
            "id": "bad-1",
            "tree_id": "tree-1",
            "language": "zh",
            "generated": "\ufffd" * 24,
        }])
        self.assertEqual(report["overall_status"], "MECHANICAL_TRIAGE_ONLY")
        self.assertEqual(report["flagged_sample_count"], 1)
        flags = report["samples"][0]["flags"]
        self.assertIn("invalid_utf8_replacement_characters", flags)
        self.assertIn("long_single_character_run", flags)
        self.assertIn("low_character_diversity", flags)
        self.assertEqual(report["acceptance_status"], "NOT_EVALUATED")

    def test_empty_output_is_flagged_but_not_semantically_scored(self):
        report = audit([{"generated": "  \n", "language": "en"}])
        self.assertEqual(report["flagged_sample_count"], 1)
        self.assertIn("empty", report["samples"][0]["flags"])
        self.assertEqual(report["semantic_quality_status"], "NOT_EVALUATED")

    def test_unflagged_gibberish_is_not_a_quality_pass(self):
        report = audit([{
            "id": "gibberish",
            "tree_id": "tree-gibberish",
            "language": "en",
            "generated": "Bomeniy in Eranring tueesicing Butora tripy fulet fuition.",
        }])
        self.assertEqual(report["flagged_sample_count"], 0)
        self.assertEqual(report["samples"][0]["screen"], "NO_SIMPLE_RULE_TRIGGERED")
        self.assertEqual(report["overall_status"], "MECHANICAL_TRIAGE_ONLY")
        self.assertEqual(report["semantic_quality_status"], "NOT_EVALUATED")
        self.assertEqual(report["acceptance_status"], "NOT_EVALUATED")
        self.assertTrue(report["human_review_required"])

    def test_longest_run(self):
        self.assertEqual(longest_run("abbbbbc"), 5)


if __name__ == "__main__":
    unittest.main()
