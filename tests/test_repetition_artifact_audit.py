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


    def test_character_shingles_normalize_unicode_and_whitespace(self):
        from scripts.audit_repetition_artifact import character_shingles

        self.assertEqual(character_shingles("Ａ B", size=2), character_shingles("a  b", size=2))

    def test_near_duplicate_documents_detects_small_edit(self):
        from scripts.audit_repetition_artifact import near_duplicate_documents

        base = "This is a sufficiently long repeated passage for detecting similar documents. " * 5
        edited = base.replace("similar documents", "similar document", 1)
        docs = [
            {"id": "a", "text": base},
            {"id": "b", "text": edited},
        ]
        matches = near_duplicate_documents(docs, threshold=0.8)
        self.assertEqual(len(matches), 1)
        self.assertGreaterEqual(matches[0]["character_shingle_jaccard"], 0.8)

    def test_repeated_paragraph_summary_separates_cross_doc_and_within_doc(self):
        from scripts.audit_repetition_artifact import repeated_paragraph_summary

        paragraph = "A repeated paragraph long enough to be included in this audit. " * 3
        result = repeated_paragraph_summary([
            {"id": "a", "text": paragraph + "\n\n" + paragraph},
            {"id": "b", "text": paragraph},
        ])
        self.assertEqual(result["cross_document_repeated_paragraph_groups"], 1)
        self.assertEqual(result["within_document_repeated_paragraph_extra_occurrences"], 1)

    def test_ignores_runs_shorter_than_three_cycles(self):
        self.assertIsNone(longest_periodic_run([1, 2, 1, 2, 3]))

    def test_normalizes_unicode_and_whitespace_for_duplicate_audit(self):
        self.assertEqual(normalize_document("Ａ  B\nC"), normalize_document("a b c"))


if __name__ == "__main__":
    unittest.main()
