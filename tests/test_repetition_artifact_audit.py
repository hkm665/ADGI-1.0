import unittest

from scripts.audit_repetition_artifact import longest_periodic_run, normalize_document


class RepetitionArtifactAuditTests(unittest.TestCase):
    def test_detects_exact_periodic_token_loop(self):
        self.assertEqual(
            longest_periodic_run([8, 9, 8, 9, 8, 9, 8, 9]),
            {
                "start_token": 0,
                "period_tokens": 2,
                "span_tokens": 8,
                "approx_cycles": 4.0,
            },
        )

    def test_detects_loop_after_non_repeating_prefix(self):
        result = longest_periodic_run([4, 5, 6, 7, 7, 7, 7, 7])
        self.assertEqual(result["start_token"], 3)
        self.assertEqual(result["period_tokens"], 1)

    def test_ignores_runs_shorter_than_three_cycles(self):
        self.assertIsNone(longest_periodic_run([1, 2, 1, 2, 3]))

    def test_normalizes_unicode_and_whitespace_for_duplicate_audit(self):
        self.assertEqual(normalize_document("Ａ  B\nC"), normalize_document("a b c"))


if __name__ == "__main__":
    unittest.main()
