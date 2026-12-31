import unittest

from scripts.audit_oasst1_prompt_replay_windows import (
    _prompt_replay_turn, _prompt_replay_turn_with_history,
    _prompt_replay_turn_with_multiturn_history, _prior_turn_suffix_coverage,
    _summarize_prior_turn_pair_coverage,
)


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
        self.assertEqual(result["kept_question_tokens_per_chunk"], 12)
        self.assertAlmostEqual(result["question_visible_fraction"], 0.12)
        self.assertEqual(result["answer_target_tokens"], 7)
        self.assertEqual(result["answer_tokens_per_chunk"], 1)
        self.assertEqual(result["answer_chunks"], 7)

    def test_rejects_window_that_cannot_hold_role_headers_and_one_target(self):
        with self.assertRaises(ValueError):
            _prompt_replay_turn(
                question_count=0, header_count=8, answer_count=1, max_seq_len=8
            )


    def test_rolling_history_is_replayed_without_dropping_answer_targets(self):
        result = _prompt_replay_turn_with_history(
            question_count=2, header_count=2, answer_count=10,
            max_seq_len=8, history_cap=2,
        )
        self.assertEqual(result["answer_target_tokens"], 10)
        self.assertEqual(result["answer_chunks"], 4)
        self.assertEqual(result["replayed_previous_answer_history_tokens"], 6)
        self.assertEqual(result["replayed_question_tokens"], 8)
        self.assertEqual(result["replayed_role_header_tokens"], 8)
        self.assertEqual(result["total_model_input_tokens"], 28)
        self.assertEqual(result["model_input_tokens_per_supervised_target_token"], 2.8)

    def test_long_question_and_history_share_the_fixed_context_budget(self):
        result = _prompt_replay_turn_with_history(
            question_count=20, header_count=2, answer_count=10,
            max_seq_len=8, history_cap=2,
        )
        self.assertEqual(result["answer_target_tokens"], 10)
        self.assertEqual(result["answer_chunks"], 10)
        self.assertEqual(result["minimum_question_tokens_kept_per_chunk"], 3)
        self.assertEqual(result["replayed_previous_answer_history_tokens"], 17)
        self.assertAlmostEqual(result["question_tokens_kept_weighted_fraction"], 0.165)

    def test_zero_history_matches_prompt_replay_chunking(self):
        plain = _prompt_replay_turn(
            question_count=10, header_count=3, answer_count=10, max_seq_len=16
        )
        replay = _prompt_replay_turn_with_history(
            question_count=10, header_count=3, answer_count=10,
            max_seq_len=16, history_cap=0,
        )
        self.assertEqual(replay["answer_chunks"], plain["answer_chunks"])
        self.assertEqual(
            replay["replayed_question_tokens"],
            plain["answer_chunks"] * plain["kept_question_tokens_per_chunk"],
        )
        self.assertEqual(replay["replayed_previous_answer_history_tokens"], 0)
    def test_question_first_policy_does_not_sacrifice_question_for_history(self):
        result = _prompt_replay_turn_with_history(
            question_count=20, header_count=2, answer_count=10,
            max_seq_len=8, history_cap=2, history_priority="question_first",
        )
        self.assertEqual(result["question_tokens_kept_weighted_fraction"], 0.25)
        self.assertEqual(result["replayed_previous_answer_history_tokens"], 0)
        self.assertEqual(result["answer_target_tokens"], 10)
        self.assertEqual(result["answer_chunks"], 10)
    def test_multiturn_history_is_context_only_and_answer_targets_are_preserved(self):
        result = _prompt_replay_turn_with_multiturn_history(
            question_count=2, header_count=2, prior_dialogue_count=3,
            answer_count=4, max_seq_len=8, prior_history_cap=2,
            same_answer_history_cap=1, min_answer_targets=1,
        )
        self.assertEqual(result["answer_target_tokens"], 4)
        self.assertEqual(result["answer_chunks"], 3)
        self.assertEqual(result["mean_prior_dialogue_history_tokens_per_chunk"], 2)
        self.assertAlmostEqual(result["mean_same_answer_history_tokens_per_chunk"], 2 / 3)
        self.assertEqual(result["total_model_input_tokens"], 21)
        self.assertEqual(result["model_input_tokens_per_supervised_target_token"], 5.25)
        self.assertEqual(result["question_tokens_kept_weighted_fraction"], 1.0)

    def test_multiturn_history_reports_exact_chunk_target_and_history_counts(self):
        result = _prompt_replay_turn_with_multiturn_history(
            question_count=2, header_count=2, prior_dialogue_count=12,
            answer_count=20, max_seq_len=12, prior_history_cap=6,
            same_answer_history_cap=2, min_answer_targets=4,
        )
        self.assertEqual(sum(result["chunk_target_tokens"]), 20)
        self.assertEqual(len(result["chunk_target_tokens"]), result["answer_chunks"])
        self.assertEqual(len(result["prior_history_tokens_per_chunk"]), result["answer_chunks"])

    def test_pair_coverage_summary_is_target_weighted(self):
        assistant_only = _prior_turn_suffix_coverage(10, (0, 4), (4, 10), 4)
        full_pair = _prior_turn_suffix_coverage(10, (0, 4), (4, 10), 10)
        summary = _summarize_prior_turn_pair_coverage([
            {
                "prior_turn_pair_coverage_per_chunk": [assistant_only, full_pair],
                "chunk_target_tokens": [3, 1],
            }
        ])
        self.assertAlmostEqual(
            summary["target_weighted_previous_user_content_retention"], 0.25
        )
        self.assertEqual(
            summary["target_weighted_previous_assistant_content_retention"], 0.75
        )
        self.assertEqual(
            summary["target_fraction_with_both_previous_turn_sides_present"], 0.25
        )
        self.assertEqual(
            summary["target_fraction_with_complete_previous_question_answer_pair"], 0.25
        )

    def test_multiturn_history_caps_are_non_negative(self):
        with self.assertRaises(ValueError):
            _prompt_replay_turn_with_multiturn_history(
                question_count=2, header_count=2, prior_dialogue_count=3,
                answer_count=4, max_seq_len=8, prior_history_cap=-1,
            )
    def test_multiturn_history_reserves_minimum_answer_chunk(self):
        result = _prompt_replay_turn_with_multiturn_history(
            question_count=2, header_count=2, prior_dialogue_count=100,
            answer_count=40, max_seq_len=32, prior_history_cap=256,
            same_answer_history_cap=32, min_answer_targets=16,
        )
        self.assertEqual(result["answer_target_tokens"], 40)
        self.assertEqual(result["answer_chunks"], 3)
        self.assertEqual(result["minimum_answer_targets_per_nonfinal_chunk"], 16)
        self.assertEqual(result["mean_prior_dialogue_history_tokens_per_chunk"], 44 / 3)
        self.assertEqual(result["mean_same_answer_history_tokens_per_chunk"], 0)
        self.assertEqual(result["total_model_input_tokens"], 93)

    def test_multiturn_history_rejects_zero_minimum_answer_targets(self):
        with self.assertRaises(ValueError):
            _prompt_replay_turn_with_multiturn_history(
                question_count=2, header_count=2, prior_dialogue_count=3,
                answer_count=4, max_seq_len=8, prior_history_cap=2,
                min_answer_targets=0,
            )

    def test_prior_turn_suffix_can_retain_only_assistant_answer_tail(self):
        result = _prior_turn_suffix_coverage(
            total_prior_tokens=20, previous_user_range=(2, 8),
            previous_assistant_range=(8, 20), retained_tokens=5,
        )
        self.assertEqual(result["previous_user"]["status"], "absent")
        self.assertEqual(result["previous_assistant"]["status"], "partial")
        self.assertFalse(result["both_sides_present"])
        self.assertFalse(result["complete_pair"])

    def test_prior_turn_suffix_can_retain_only_question_tail(self):
        result = _prior_turn_suffix_coverage(
            total_prior_tokens=20, previous_user_range=(10, 20),
            previous_assistant_range=(0, 0), retained_tokens=4,
        )
        self.assertEqual(result["previous_user"]["retained_tokens"], 4)
        self.assertEqual(result["previous_user"]["status"], "partial")
        self.assertEqual(result["previous_assistant"]["status"], "absent")
        self.assertFalse(result["both_sides_present"])

    def test_prior_turn_suffix_can_retain_complete_question_answer_pair(self):
        result = _prior_turn_suffix_coverage(
            total_prior_tokens=20, previous_user_range=(8, 12),
            previous_assistant_range=(12, 18), retained_tokens=12,
        )
        self.assertTrue(result["both_sides_present"])
        self.assertTrue(result["complete_pair"])
        self.assertEqual(result["previous_user"]["retained_fraction"], 1.0)
        self.assertEqual(result["previous_assistant"]["retained_fraction"], 1.0)

    def test_prior_turn_suffix_rejects_invalid_ranges(self):
        with self.assertRaises(ValueError):
            _prior_turn_suffix_coverage(10, (8, 12), (0, 4), 5)

if __name__ == "__main__":
    unittest.main()
