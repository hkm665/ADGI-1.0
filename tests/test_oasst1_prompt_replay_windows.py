import unittest

from scripts.audit_oasst1_prompt_replay_windows import _prompt_replay_turn


class PromptReplayWindowTests(unittest.TestCase):
    def test_short_question_is_repeated_and_all_answer_targets_are_retained(self):
        result = _prompt_replay_turn(
            question_count=10, header_count=3, answer_count=10, max_seq_len=16
        )
        self.assertEqual(result["kept_question_tokens_per_chunk"], 10)
        self.assertEqual(result["question_visible_fraction"], 1.0)
        self.assertEqual(result["answer_target_tokens"], 10)
        self.assertEqual(result["answer_tokens_per_chunk"], 3)
        self.assertEqual(result["answer_chunks"], 4)
        self.assertEqual(result["replayed_prompt_tokens"], 52)
        self.assertEqual(result["extra_prompt_tokens_vs_once"], 39)

    def test_long_question_is_truncated_but_answer_targets_are_preserved(self):
        result = _prompt_replay_turn(
            question_count=100, header_count=3, answer_count=7, max_seq_len=16
        )
        self.assertEqual(result["kept_question_tokens_per_chunk"], 11)
        self.assertAlmostEqual(result["question_visible_fraction"], 0.12)
        self.assertEqual(result["answer_target_tokens"], 7)
        self.assertEqual(result["answer_tokens_per_chunk"], 1)
        self.assertEqual(result["answer_chunks"], 7)

    def test_rejects_window_that_cannot_hold_role_headers_and_one_target(self):
        with self.assertRaises(ValueError):
            _prompt_replay_turn(
                question_count=0, header_count=8, answer_count=1, max_seq_len=8
            )


if __name__ == "__main__":
    unittest.main()
