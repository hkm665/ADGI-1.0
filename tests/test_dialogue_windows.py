import unittest

from adgi.dialogue_windows import build_pair_aware_answer_windows


class PairAwareDialogueWindowTests(unittest.TestCase):
    def test_long_answer_chunks_replay_previous_answer_as_masked_context(self):
        windows = build_pair_aware_answer_windows(
            [{"user_ids": [50], "assistant_ids": [10, 11, 12, 13, 14, 15]}],
            bos_token_id=1,
            eos_token_id=2,
            user_header_ids=[60],
            assistant_header_ids=[70],
            max_seq_len=9,
            history_cap=0,
            continuation_context_cap=2,
        )
        self.assertEqual(len(windows), 2)
        first, second = windows
        self.assertEqual(first["input_ids"], [1, 60, 50, 70, 10, 11, 12, 13])
        self.assertEqual(first["labels"], [-100, -100, -100, -100, 10, 11, 12, 13])
        self.assertEqual(second["input_ids"], [1, 60, 50, 70, 12, 13, 14, 15, 2])
        self.assertEqual(second["labels"], [-100, -100, -100, -100, -100, -100, 14, 15, 2])
        self.assertEqual(second["continuation_context_tokens"], [2])
        supervised = [
            token
            for window in windows
            for token, label in zip(window["input_ids"], window["labels"])
            if label != -100
        ]
        self.assertEqual(supervised, [10, 11, 12, 13, 14, 15, 2])

    def test_prior_turn_pair_and_current_answer_continuation_keep_role_order(self):
        windows = build_pair_aware_answer_windows(
            [
                {"user_ids": [31], "assistant_ids": [41]},
                {"user_ids": [32], "assistant_ids": [51, 52, 53, 54]},
            ],
            bos_token_id=1,
            eos_token_id=2,
            user_header_ids=[60],
            assistant_header_ids=[70],
            max_seq_len=12,
            history_cap=5,
            continuation_context_cap=2,
        )
        later = [row for row in windows if row["turn_index"] == [1]]
        self.assertGreaterEqual(len(later), 2)
        # Prior user and assistant roles are kept in order, with the prior EOS
        # before the current question. Current answer continuation follows the
        # current assistant header and is masked from supervision.
        self.assertEqual(later[0]["input_ids"][:8], [1, 60, 31, 70, 41, 2, 60, 32])
        self.assertEqual(later[0]["input_ids"][8], 70)
        self.assertEqual(later[1]["input_ids"][-2:], [52, 53])
        self.assertEqual(later[1]["labels"][-2:], [-100, 53])


    def test_long_user_question_reserves_configured_answer_capacity(self):
        windows = build_pair_aware_answer_windows(
            [{"user_ids": list(range(100, 200)),
              "assistant_ids": list(range(300, 320))}],
            bos_token_id=1,
            eos_token_id=2,
            user_header_ids=[60],
            assistant_header_ids=[70],
            max_seq_len=64,
            history_cap=16,
            continuation_context_cap=4,
            min_answer_tokens_per_window=8,
        )
        self.assertEqual(len(windows), 3)
        self.assertEqual(windows[0]["user_tokens_original"], [100])
        self.assertEqual(windows[0]["user_tokens_retained"], [52])
        for window in windows[:-1]:
            supervised = sum(label != -100 for label in window["labels"][1:])
            self.assertEqual(supervised, 8)
        supervised_answer = [
            token for window in windows for token, label in zip(window["input_ids"], window["labels"])
            if label != -100 and token != 2
        ]
        self.assertEqual(supervised_answer, list(range(300, 320)))
        self.assertEqual(sum(
            token == 2 and label == 2
            for window in windows for token, label in zip(window["input_ids"], window["labels"])
        ), 1)

    def test_rejects_negative_continuation_context_cap(self):
        with self.assertRaisesRegex(ValueError, "continuation_context_cap"):
            build_pair_aware_answer_windows(
                [{"user_ids": [5], "assistant_ids": [6]}],
                bos_token_id=1,
                eos_token_id=2,
                user_header_ids=[3],
                assistant_header_ids=[4],
                max_seq_len=8,
                history_cap=0,
                continuation_context_cap=-1,
            )


if __name__ == "__main__":
    unittest.main()
