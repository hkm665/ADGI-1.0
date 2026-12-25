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
        self.assertEqual(report["overall_status"], "REVIEW_REQUIRED")
        self.assertEqual(report["acceptance_status"], "MECHANICAL_FAILURE")
        self.assertFalse(report["automatic_acceptance"])
        self.assertEqual(report["flagged_sample_count"], 1)
        flags = report["samples"][0]["flags"]
        self.assertIn("invalid_utf8_replacement_characters", flags)
        self.assertIn("long_single_character_run", flags)
        self.assertIn("low_character_diversity", flags)

    def test_empty_output_is_flagged(self):
        report = audit([{"generated": "  \n", "language": "en"}])
        self.assertEqual(report["flagged_sample_count"], 1)
        self.assertIn("empty", report["samples"][0]["flags"])

    def test_varied_output_has_no_simple_integrity_flag_but_requires_human_review(self):
        report = audit([{
            "generated": "A varied sentence with several different words.",
            "language": "en",
        }])
        self.assertEqual(report["flagged_sample_count"], 0)
        self.assertEqual(report["overall_status"], "HUMAN_REVIEW_REQUIRED")
        self.assertTrue(report["human_review_required"])
        self.assertEqual(report["acceptance_status"], "PENDING_HUMAN_REVIEW")
        self.assertFalse(report["automatic_acceptance"])

    def test_longest_run(self):
        self.assertEqual(longest_run("abbbbbc"), 5)


if __name__ == "__main__":
    unittest.main()
