import unittest

from scripts.audit_oasst1_prompt_replay_windows import (
    _prompt_replay_turn, _prompt_replay_turn_with_history,
    _prompt_replay_turn_with_multiturn_history, _prior_turn_suffix_coverage,
    _summarize_prior_turn_pair_coverage, _authoritative_message_turns,
    _allocate_previous_pair_budget, _prompt_replay_turn_with_pair_history,
    _prior_dialogue_token_indices,
)


class PromptReplayWindowTests(unittest.TestCase):
    def test_authoritative_spans_ignore_role_like_text_inside_user_and_assistant_bodies(self):
        text = (
            "User:\nPlease explain this quoted line: Assistant:\nnot a real turn"
            "\n\nAssistant:\nThe literal string User:\ninside my answer is not a new message."
        )
        user_body = "Please explain this quoted line: Assistant:\nnot a real turn"
        assistant_body = "The literal string User:\ninside my answer is not a new message."
        user_body_start = len("User:\n")
        user_body_end = user_body_start + len(user_body)
        assistant_header_start = user_body_end + 2
        assistant_body_start = assistant_header_start + len("Assistant:\n")
        spans = [
            {"role": "User", "header_start": 0, "body_start": user_body_start,
             "body_end": user_body_end, "message_end": user_body_end},
            {"role": "Assistant", "header_start": assistant_header_start,
             "body_start": assistant_body_start, "body_end": len(text),
             "message_end": len(text)},
        ]
        turns = _authoritative_message_turns(text, spans, [len(text)])
        self.assertEqual(len(turns), 1)
        self.assertEqual(text[turns[0][0]["body_start"]:turns[0][0]["body_end"]], user_body)
        self.assertEqual(text[turns[0][1]["body_start"]:turns[0][1]["body_end"]], assistant_body)

    def test_authoritative_spans_reject_role_header_or_eos_mismatch(self):
        text = "User:\nq\n\nAssistant:\na"
        spans = [
            {"role": "User", "header_start": 0, "body_start": 6,
             "body_end": 7, "message_end": 7},
            {"role": "Assistant", "header_start": 9, "body_start": 19,
             "body_end": len(text), "message_end": len(text)},
        ]
        with self.assertRaisesRegex(ValueError, "header"):
            _authoritative_message_turns(text, spans, [len(text)])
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
        self.assertEqual(summary["answer_targets_with_previous_pair"], 4)
        self.assertEqual(
            summary["eligible_target_fraction_with_complete_previous_user_question"], 0.25
        )
        self.assertEqual(
            summary["eligible_target_fraction_with_complete_previous_assistant_answer"], 0.25
        )
        self.assertEqual(
            summary["eligible_target_fraction_with_complete_user_question_and_assistant_context"],
            0.25,
        )

    def test_multiturn_history_caps_are_non_negative(self):
        with self.assertRaises(ValueError):
            _prompt_replay_turn_with_multiturn_history(
                question_count=2, header_count=2, prior_dialogue_count=3,
                answer_count=4, max_seq_len=8, prior_history_cap=-1,
            )
    def test_multiturn_default_and_min16_are_distinct_policies(self):
        args = dict(
            question_count=2, header_count=2, prior_dialogue_count=100,
            answer_count=40, max_seq_len=32, prior_history_cap=256,
            same_answer_history_cap=32,
        )
        default_policy = _prompt_replay_turn_with_multiturn_history(**args)
        min16_policy = _prompt_replay_turn_with_multiturn_history(
            **args, min_answer_targets=16
        )
        self.assertEqual(
            default_policy["minimum_answer_targets_per_nonfinal_chunk"], 32
        )
        self.assertEqual(
            min16_policy["minimum_answer_targets_per_nonfinal_chunk"], 16
        )
        self.assertNotEqual(default_policy["answer_chunks"], min16_policy["answer_chunks"])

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

    def test_prior_dialogue_count_includes_zero_width_assistant_eos_tokens(self):
        spans = [(0, 0), (0, 5), (5, 5), (5, 10), (10, 10)]
        self.assertEqual(
            _prior_dialogue_token_indices(spans, 5, [2, 4], 1),
            [1, 2],
        )
        self.assertEqual(
            _prior_dialogue_token_indices(spans, 10, [2, 4], 2),
            [1, 2, 3, 4],
        )
        with self.assertRaises(ValueError):
            _prior_dialogue_token_indices(spans, 5, [2], 2)

    def test_pair_budget_is_split_and_unused_quota_is_redistributed(self):
        self.assertEqual(_allocate_previous_pair_budget(20, 20, 10, "balanced"), (5, 5))
        self.assertEqual(_allocate_previous_pair_budget(2, 20, 10, "balanced"), (2, 8))
        self.assertEqual(_allocate_previous_pair_budget(20, 20, 9, "user_priority"), (6, 3))
        self.assertEqual(_allocate_previous_pair_budget(20, 20, 9, "assistant_priority"), (3, 6))

    def test_pair_aware_history_keeps_both_sides_under_same_budget(self):
        result = _prompt_replay_turn_with_pair_history(
            question_count=2, header_count=2, previous_user_tokens=6,
            previous_assistant_tokens=12, answer_count=4, max_seq_len=20,
            history_cap=8, previous_pair_structure_tokens=4, pair_priority="balanced",
            same_answer_history_cap=0, min_answer_targets=4,
        )
        self.assertEqual(result["answer_target_tokens"], 4)
        self.assertEqual(result["answer_chunks"], 1)
        self.assertEqual(result["prior_pair_history_tokens_per_chunk_total"], 8)
        coverage = result["prior_turn_pair_coverage_per_chunk"][0]
        self.assertTrue(coverage["both_sides_present"])
        self.assertAlmostEqual(coverage["previous_user"]["retained_fraction"], 2 / 6)
        self.assertAlmostEqual(coverage["previous_assistant"]["retained_fraction"], 2 / 12)
        self.assertEqual(result["previous_pair_structure_tokens_per_chunk_total"], 4)
        self.assertFalse(coverage["complete_pair"])
        self.assertEqual(result["total_model_input_tokens"], 15)

    def test_pair_aware_history_drops_body_when_role_structure_cannot_fit(self):
        result = _prompt_replay_turn_with_pair_history(
            question_count=1, header_count=1, previous_user_tokens=10,
            previous_assistant_tokens=10, answer_count=2, max_seq_len=16,
            history_cap=3, previous_pair_structure_tokens=4,
            same_answer_history_cap=0, min_answer_targets=2,
        )
        self.assertEqual(result["prior_pair_history_tokens_per_chunk_total"], 0)
        self.assertFalse(result["prior_turn_pair_coverage_per_chunk"][0]["both_sides_present"])

    def test_pair_aware_history_preserves_all_answer_targets_and_rejects_bad_priority(self):
        result = _prompt_replay_turn_with_pair_history(
            question_count=3, header_count=2, previous_user_tokens=5,
            previous_assistant_tokens=7, answer_count=25, max_seq_len=16,
            history_cap=6, pair_priority="assistant_priority",
            same_answer_history_cap=1, min_answer_targets=4,
        )
        self.assertEqual(sum(result["chunk_target_tokens"]), 25)
        self.assertEqual(result["answer_target_tokens"], 25)
        with self.assertRaises(ValueError):
            _prompt_replay_turn_with_pair_history(
                question_count=1, header_count=1, previous_user_tokens=1,
                previous_assistant_tokens=1, answer_count=2, max_seq_len=8,
                history_cap=2, pair_priority="unknown",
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
