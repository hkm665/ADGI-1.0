import unittest

from adgi.native_data import TextDocument
from adgi.native_tokenizer import ByteBPETokenizer
from scripts.audit_turn_anchored_question_visibility import (
    _fast_encode,
    audit_turn_anchored_question_visibility,
)


class TurnAnchoredQuestionVisibilityTests(unittest.TestCase):
    def test_fast_encoder_matches_reference_bpe_encoder(self):
        tokenizer = ByteBPETokenizer.train(
            ["hello hello world", "hello there", "worldwide hello"],
            vocab_size=300,
        )
        for text in ("hello hello", "worldwide", "你好，世界", "line one\\nline two"):
            for add_bos, add_eos in ((False, False), (True, False), (False, True), (True, True)):
                self.assertEqual(
                    _fast_encode(tokenizer, text, add_bos=add_bos, add_eos=add_eos),
                    tokenizer.encode(text, add_bos=add_bos, add_eos=add_eos),
                )


    def _document(self, question):
        text = f"User:\n{question}\n\nAssistant:\nAnswer."
        return TextDocument(
            "question-visibility",
            text,
            "test",
            assistant_turn_end_offsets=(len(text),),
        )

    def test_suffix_budget_can_drop_user_marker_and_question_prefix(self):
        document = self._document("Q" * 100)
        report = audit_turn_anchored_question_visibility(
            [document],
            ByteBPETokenizer(),
            max_seq_len=128,
            question_context_tokens=32,
            answer_history_tokens=0,
        )
        self.assertEqual(report["assistant_turns"], 1)
        self.assertEqual(report["matching_user_marker_visible_fraction"], 0.0)
        self.assertEqual(report["targets_with_full_question_visible_fraction"], 0.0)
        self.assertGreater(report["mean_question_content_visible_fraction"], 0.0)
        self.assertLess(report["mean_question_content_visible_fraction"], 1.0)
        self.assertEqual(report["targets_with_any_question_visible_fraction"], 1.0)

    def test_sufficient_suffix_budget_preserves_short_question_and_marker(self):
        document = self._document("What is two plus two?")
        report = audit_turn_anchored_question_visibility(
            [document],
            ByteBPETokenizer(),
            max_seq_len=128,
            question_context_tokens=64,
            answer_history_tokens=0,
        )
        self.assertEqual(report["matching_user_marker_visible_fraction"], 1.0)
        self.assertEqual(report["mean_question_content_visible_fraction"], 1.0)
        self.assertEqual(report["targets_with_full_question_visible_fraction"], 1.0)


if __name__ == "__main__":
    unittest.main()
