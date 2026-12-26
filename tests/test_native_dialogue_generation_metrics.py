import unittest
import math
import tempfile
from pathlib import Path
import torch
from types import SimpleNamespace
from scripts.evaluate_native_dialogue_sft import (repeated_ngram_rate, summarize_generation_rows, score_reference_targets, summarize_reference_rows, verify_tree_split, sha256_file)

class DialogueGenerationMetricTests(unittest.TestCase):
    def test_repeated_ngram_rate_counts_repeated_occurrences(self):
        self.assertEqual(repeated_ngram_rate([1, 2, 1, 2, 1, 2], 2), 3 / 5)
        self.assertEqual(repeated_ngram_rate([1, 2], 3), 0.0)

    def test_tree_split_verifier_accepts_disjoint_sources(self):
        train = [SimpleNamespace(tree_id="train-a"), SimpleNamespace(tree_id="train-b")]
        validation = [SimpleNamespace(tree_id="val-a")]
        result = verify_tree_split(train, validation)
        self.assertEqual(result["status"], "verified_disjoint")
        self.assertEqual(result["overlapping_trees"], 0)

    def test_tree_split_verifier_rejects_conversation_leakage(self):
        train = [SimpleNamespace(tree_id="shared")]
        validation = [SimpleNamespace(tree_id="shared")]
        with self.assertRaisesRegex(ValueError, "leakage"):
            verify_tree_split(train, validation)

    def test_file_sha256_is_stable(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "data.jsonl"
            path.write_bytes(b"adgi")
            first = sha256_file(path)
            self.assertEqual(first, sha256_file(path))
            self.assertEqual(len(first), 64)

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

    def test_reference_scoring_counts_assistant_targets_and_eos_only(self):
        class FakeTokenizer:
            EOS = 9
            def encode(self, text, add_bos=False, add_eos=False):
                if add_eos:
                    return [2, 3, 9]
                return ([1] if add_bos else []) + ([5, 6] if "assistant:" in text else [4])
        class FakeModel:
            config = SimpleNamespace(max_seq_len=10)
            def __call__(self, input_ids):
                return {"logits": torch.zeros((1, input_ids.shape[1], 10))}
        score = score_reference_targets(FakeModel(), FakeTokenizer(), (("user", "question"), ("assistant", "answer")), device="cpu")
        self.assertTrue(score["scored"])
        self.assertEqual(score["target_tokens"], 3)
        self.assertAlmostEqual(score["nll_sum"], 3 * math.log(10), places=5)
        self.assertEqual(score["top1_correct"], 0)
        self.assertEqual(score["first_divergence_position"], 0)
        self.assertEqual(score["eos_false_negative"], 1)

    def test_reference_summary_reports_token_weighted_nll_by_language(self):
        rows = [
            {"language": "zh", "scored": True, "target_tokens": 2, "nll_sum": 4.0, "top1_correct": 1, "first_divergence_position": 1, "eos_true_positive": 1, "eos_false_positive": 0, "eos_false_negative": 0},
            {"language": "en", "scored": True, "target_tokens": 1, "nll_sum": 3.0, "top1_correct": 0, "first_divergence_position": 0, "eos_true_positive": 0, "eos_false_positive": 1, "eos_false_negative": 1},
            {"language": "en", "scored": False, "target_tokens": 20, "reason": "target_exceeds_context"},
        ]
        report = summarize_reference_rows(rows)
        self.assertEqual(report["overall"]["target_tokens"], 3)
        self.assertAlmostEqual(report["overall"]["nll"], 7 / 3)
        self.assertEqual(report["by_language"]["zh"]["top1_accuracy"], 0.5)
        self.assertEqual(report["by_language"]["en"]["scored_examples"], 1)
        self.assertEqual(report["overall"]["eos_precision"], 0.5)
        self.assertEqual(report["overall"]["eos_recall"], 0.5)
        self.assertEqual(report["overall"]["mean_first_divergence_position"], 0.5)

    def test_reference_ppl_is_not_silently_capped(self):
        rows = [{
            "language": "en", "scored": True, "target_tokens": 1,
            "nll_sum": 21.0, "top1_correct": 0,
            "first_divergence_position": 0,
        }]
        report = summarize_reference_rows(rows)["overall"]
        self.assertAlmostEqual(report["ppl"], math.exp(21.0))
        self.assertFalse(report["ppl_overflow"])

    def test_reference_ppl_reports_overflow_instead_of_fabricating_a_cap(self):
        rows = [{
            "language": "en", "scored": True, "target_tokens": 1,
            "nll_sum": 1000.0, "top1_correct": 0,
            "first_divergence_position": 0,
        }]
        report = summarize_reference_rows(rows)["overall"]
        self.assertIsNone(report["ppl"])
        self.assertTrue(report["ppl_overflow"])

if __name__ == "__main__":
    unittest.main()
