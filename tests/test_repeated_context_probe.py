import unittest
from types import SimpleNamespace
import torch
from scripts.probe_repeated_context import score_context, select_control_span, select_natural_donor_segment, select_aligned_reference_segment, REFERENCE_CONTEXT_INTERPRETATION

class RepeatedContextProbeTests(unittest.TestCase):
    def test_reference_interpretation_describes_replacement_without_loop_suffix(self):
        self.assertIn("replaces the repeated loop-history segment", REFERENCE_CONTEXT_INTERPRETATION)
        self.assertIn("does not append any loop-span tokens", REFERENCE_CONTEXT_INTERPRETATION)
        self.assertIn("same loop-next target", REFERENCE_CONTEXT_INTERPRETATION)

    def test_score_reports_probability_of_expected_cycle_token(self):
        class FakeModel:
            config = SimpleNamespace(max_seq_len=8)
            def __call__(self, input_ids, use_cache=False):
                logits = torch.tensor([[[0.0, 2.0, 1.0, -1.0]]])
                return {"logits": logits}
        result = score_context(FakeModel(), [1, 2, 3], 1)
        self.assertEqual(result["target_token_id"], 1)
        self.assertTrue(0.0 <= result["target_probability"] <= 1.0)
        self.assertEqual(result["top1_token_id"], 1)
        self.assertTrue(result["target_is_top1"])
        self.assertEqual(result["context_tokens"], 3)

    def test_control_span_matches_width_and_differs_from_loop(self):
        selected = select_control_span([1, 2, 3, 4, 5, 6], [2, 3])
        self.assertEqual(len(selected), 2)
        self.assertNotEqual(selected, [2, 3])

    def test_control_span_returns_none_when_no_distinct_candidate(self):
        self.assertIsNone(select_control_span([7, 7, 7], [7]))

    def test_aligned_reference_segment_uses_loop_offset_and_exact_width(self):
        self.assertEqual(
            select_aligned_reference_segment([10, 11, 12, 13, 14], 2, 2),
            [12, 13],
        )

    def test_aligned_reference_segment_rejects_truncated_reference(self):
        self.assertIsNone(select_aligned_reference_segment([10, 11, 12], 2, 2))

    def test_zero_length_aligned_reference_segment_is_empty(self):
        self.assertEqual(select_aligned_reference_segment([10], 4, 0), [])

    def test_natural_donor_segment_is_exact_width_and_not_loop_repetition(self):
        selected = select_natural_donor_segment([[1, 2, 3, 4, 5]], [9, 8], 3)
        self.assertEqual(len(selected), 3)
        self.assertNotEqual(selected, [9, 8, 9])

    def test_zero_length_natural_donor_is_empty(self):
        self.assertEqual(select_natural_donor_segment([[1, 2]], [1], 0), [])

    def test_missing_natural_donor_returns_none(self):
        self.assertIsNone(select_natural_donor_segment([[1]], [2, 3], 2))

    def test_context_is_bounded_to_model_window(self):
        class FakeModel:
            config = SimpleNamespace(max_seq_len=2)
            def __call__(self, input_ids, use_cache=False):
                self.asserted_length = input_ids.shape[1]
                return {"logits": torch.zeros((1, 2, 4))}
        model = FakeModel()
        score_context(model, [0, 1, 2, 3], 0)
        self.assertEqual(model.asserted_length, 2)

if __name__ == "__main__":
    unittest.main()
