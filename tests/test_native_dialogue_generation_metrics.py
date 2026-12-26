import unittest
from scripts.evaluate_native_dialogue_sft import repeated_ngram_rate, summarize_generation_rows

class DialogueGenerationMetricTests(unittest.TestCase):
    def test_repeated_ngram_rate_counts_repeated_occurrences(self):
        self.assertEqual(repeated_ngram_rate([1, 2, 1, 2, 1, 2], 2), 3 / 5)
        self.assertEqual(repeated_ngram_rate([1, 2], 3), 0.0)

    def test_invalid_ngram_size_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "positive"):
            repeated_ngram_rate([1, 2], 0)

    def test_summary_reports_overall_and_language_metrics(self):
        rows = [
            {"language": "zh", "stopped_on_eos": True, "truncated": False, "empty_output": False, "generated_token_count": 5, "repeated_3gram_rate": 0.2},
            {"language": "en", "stopped_on_eos": False, "truncated": True, "empty_output": True, "generated_token_count": 8, "repeated_3gram_rate": 0.4},
        ]
        report = summarize_generation_rows(rows)
        self.assertEqual(report["overall"]["count"], 2)
        self.assertEqual(report["overall"]["eos_stop_rate"], 0.5)
        self.assertEqual(report["overall"]["truncation_rate"], 0.5)
        self.assertEqual(report["by_language"]["zh"]["eos_stop_rate"], 1.0)
        self.assertEqual(report["by_language"]["en"]["empty_output_rate"], 1.0)

if __name__ == "__main__":
    unittest.main()