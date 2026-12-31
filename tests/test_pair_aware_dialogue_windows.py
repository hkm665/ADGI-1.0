import unittest

from adgi.dialogue_windows import build_pair_aware_answer_windows


class PairAwareDialogueWindowTests(unittest.TestCase):
    def setUp(self):
        self.kwargs = dict(
            bos_token_id=1, eos_token_id=2,
            user_header_ids=[10], assistant_header_ids=[11],
            max_seq_len=12, history_cap=6,
        )

    def test_answer_targets_are_supervised_once_and_context_is_masked(self):
        turns = [
            {"user_ids": [20,  21], "assistant_ids": [30, 31, 32, 33, 34, 35, 36]},
            {"user_ids": [22, 23], "assistant_ids": [40, 41, 42]},
        ]
        windows = build_pair_aware_answer_windows(turns, **self.kwargs)
        for turn_index, expected in enumerate(([30,31,32,33,34,35,36,2], [40,41,42,2])):
            supervised = [
                token for window in windows if window["turn_index"] == [turn_index]
                for token, label in zip(window["input_ids"], window["labels"])
                if label != -100
            ]
            self.assertEqual(supervised, list(expected))
        for window in windows:
            self.assertEqual(len(window["input_ids"]), len(window["labels"]))
            self.assertLessEqual(len(window["input_ids"]), self.kwargs["max_seq_len"])
            prefix_end = next(i for i, label in enumerate(window["labels"]) if label != -100)
            self.assertTrue(all(x == -100 for x in window["labels"][:prefix_end]))
            self.assertEqual(window["attention_mask"], [1] * len(window["input_ids"]))

    def test_previous_pair_serialization_keeps_roles_and_eos(self):
        turns = [
            {"user_ids": [20, 21], "assistant_ids": [30, 31]},
            {"user_ids": [22], "assistant_ids": [40]},
        ]
        windows = build_pair_aware_answer_windows(turns, **self.kwargs)
        second = windows[-1]
        self.assertEqual(second["input_ids"][:9], [1, 10, 21, 11, 30, 31, 2, 10, 22])
        self.assertEqual(second["labels"][:9], [-100] * 9)

    def test_long_answer_is_split_without_target_loss_or_duplication(self):
        turns = [{"user_ids": [20], "assistant_ids": list(range(50, 75))}]
        windows = build_pair_aware_answer_windows(turns, **self.kwargs)
        supervised = [label for w in windows for label in w["labels"] if label != -100]
        self.assertEqual(supervised, list(range(50, 75)) + [2])
        self.assertTrue(all(len(w["input_ids"]) <= 12 for w in windows))

    def test_oversized_current_question_fails_closed(self):
        turns = [{"user_ids": list(range(30)), "assistant_ids": [40]}]
        with self.assertRaisesRegex(ValueError, "leave no answer capacity"):
            build_pair_aware_answer_windows(turns, **self.kwargs)

    def test_later_answer_chunks_replay_previous_answer_tail_as_masked_context(self):
        turns = [{"user_ids": [20], "assistant_ids": list(range(50, 70))}]
        windows = build_pair_aware_answer_windows(
            turns, **{**self.kwargs, "answer_context_cap": 3}
        )
        self.assertGreater(len(windows), 2)
        first_targets = [
            x for x, y in zip(windows[0]["input_ids"], windows[0]["labels"])
            if y != -100
        ]
        second = windows[1]
        self.assertIn(first_targets[-1], second["input_ids"])
        self.assertNotIn(first_targets[-1], [
            x for x, y in zip(second["input_ids"], second["labels"]) if y != -100
        ])
        self.assertEqual(
            [x for x, y in zip(second["input_ids"], second["labels"]) if y != -100],
            list(range(first_targets[-1] + 1, first_targets[-1] + 4)),
        )

    def test_allocation_policies_retain_at_least_one_token_from_both_roles(self):
        previous = {"user_ids": [20, 21, 22], "assistant_ids": [30, 31, 32]}
        for allocation in ("balanced", "user_priority", "assistant_priority"):
            windows = build_pair_aware_answer_windows(
                [previous, {"user_ids": [23], "assistant_ids": [40]}],
                **{**self.kwargs, "allocation": allocation},
            )
            ids = windows[-1]["input_ids"]
            user_headers = [i for i, token in enumerate(ids) if token == 10]
            assistant_header = ids.index(11)
            prior_eos = ids.index(2)
            self.assertEqual(len(user_headers), 2)
            # Prior role markers and EOS precede the current user message.
            self.assertLess(user_headers[0], assistant_header)
            self.assertLess(assistant_header, prior_eos)
            self.assertLess(prior_eos, user_headers[1])

    def test_history_is_shrunk_to_preserve_current_question_and_answer_capacity(self):
        turns = [
            {"user_ids": [20, 21, 22], "assistant_ids": [30, 31]},
            {"user_ids": [23, 24], "assistant_ids": [40]},
        ]
        windows = build_pair_aware_answer_windows(turns, **self.kwargs)
        second = windows[-1]
        self.assertEqual(second["input_ids"][-2:], [40, 2])
        self.assertLessEqual(len(second["input_ids"]), self.kwargs["max_seq_len"])
        self.assertEqual(
            [x for x, y in zip(second["input_ids"], second["labels"]) if y != -100],
            [40, 2],
        )

    def test_invalid_history_allocation_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "unknown history allocation"):
            build_pair_aware_answer_windows(
                [{"user_ids": [20], "assistant_ids": [30]}],
                **{**self.kwargs, "allocation": "tail"},
            )


if __name__ == "__main__":
    unittest.main()
