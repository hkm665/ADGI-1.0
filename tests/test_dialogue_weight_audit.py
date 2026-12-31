import unittest

from adgi.dialogue_windows import build_pair_aware_answer_windows
from adgi.dialogue_weight_audit import audit_dialogue_window_exposure


class DialogueWeightAuditTests(unittest.TestCase):
    def _windows(self, dialogue_id, answer_length):
        return build_pair_aware_answer_windows(
            [{"user_ids": [20], "assistant_ids": list(range(30, 30 + answer_length))}],
            bos_token_id=1,
            eos_token_id=2,
            user_header_ids=[10],
            assistant_header_ids=[11],
            max_seq_len=8,
            history_cap=0,
            continuation_context_cap=1,
            dialogue_id=dialogue_id,
        )

    def test_reports_window_and_target_token_exposure_separately(self):
        short = self._windows("short", 2)
        long = self._windows("long", 10)
        report = audit_dialogue_window_exposure(short + long)
        by_id = {row["dialogue_id"]: row for row in report["dialogues"]}

        self.assertEqual(report["dialogue_count"], 2)
        self.assertGreater(by_id["long"]["windows"], by_id["short"]["windows"])
        self.assertGreater(
            by_id["long"]["target_token_share"],
            by_id["short"]["target_token_share"],
        )
        self.assertEqual(by_id["short"]["equal_dialogue_share"], 0.5)
        self.assertEqual(by_id["long"]["equal_dialogue_share"], 0.5)
        self.assertAlmostEqual(
            sum(row["target_token_share"] for row in report["dialogues"]), 1.0
        )

    def test_rejects_metadata_that_disagrees_with_shifted_labels(self):
        windows = self._windows("d1", 3)
        windows[0]["supervised_target_tokens"] = [999]
        with self.assertRaisesRegex(ValueError, "disagrees with shifted labels"):
            audit_dialogue_window_exposure(windows)

    def test_rejects_empty_input(self):
        with self.assertRaisesRegex(ValueError, "non-empty"):
            audit_dialogue_window_exposure([])


if __name__ == "__main__":
    unittest.main()
