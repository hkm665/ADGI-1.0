import unittest

from adgi.native_transformer import NativeTransformerConfig, build_model
from adgi.open_growth_tokenizer import BoundaryAwarePhraseTokenizer
from adgi.bapl_predictive_utility import (
    candidate_occurrence_spans,
    score_candidate_continuations,
    token_byte_boundaries,
)


class PredictiveUtilityBoundaryTests(unittest.TestCase):
    def test_byte_boundaries_round_trip_ascii_and_multibyte(self):
        tokenizer = BoundaryAwarePhraseTokenizer([b"hello", "模型".encode("utf-8")])
        text = "hello模型x"
        ids, boundaries = token_byte_boundaries(tokenizer, text)
        self.assertEqual(tokenizer.decode(ids, errors="strict"), text)
        self.assertEqual(sorted(boundaries), [0, 5, 11, 12])
        self.assertEqual(boundaries[5], 1)
        self.assertEqual(boundaries[11], 2)

    def test_multibyte_utf8_byte_fallback_maps_exact_byte_token_edges(self):
        tokenizer = BoundaryAwarePhraseTokenizer()
        text = "模型x"
        ids, boundaries = token_byte_boundaries(tokenizer, text)
        self.assertEqual(tokenizer.decode(ids, errors="strict"), text)
        self.assertEqual(sorted(boundaries), list(range(8)))
        spans, skipped = candidate_occurrence_spans(tokenizer, text, "模型".encode("utf-8"))
        self.assertEqual(spans, [(0, 6, 0, 6)])
        self.assertEqual(skipped, 0)

    def test_exact_candidate_occurrence_maps_to_token_span(self):
        tokenizer = BoundaryAwarePhraseTokenizer()
        spans, skipped = candidate_occurrence_spans(tokenizer, "abcabc", b"bc")
        self.assertEqual(skipped, 0)
        self.assertEqual(spans, [(1, 3, 1, 3), (4, 6, 4, 6)])

    def test_occurrence_inside_atomic_token_is_skipped(self):
        tokenizer = BoundaryAwarePhraseTokenizer([b"foobar"])
        spans, skipped = candidate_occurrence_spans(tokenizer, "foobar foobar", b"oba")
        self.assertEqual(spans, [])
        self.assertEqual(skipped, 2)

    def test_occurrence_matching_full_atomic_token_is_scored(self):
        tokenizer = BoundaryAwarePhraseTokenizer([b"foobar"])
        spans, skipped = candidate_occurrence_spans(tokenizer, "foobar", b"foobar")
        self.assertEqual(spans, [(0, 6, 0, 1)])
        self.assertEqual(skipped, 0)

    def test_overlapping_occurrences_are_counted(self):
        tokenizer = BoundaryAwarePhraseTokenizer()
        spans, skipped = candidate_occurrence_spans(tokenizer, "aaaa", b"aa")
        self.assertEqual(len(spans), 3)
        self.assertEqual(skipped, 0)

    def test_frozen_transformer_scores_only_exactly_aligned_occurrences(self):
        tokenizer = BoundaryAwarePhraseTokenizer([b"foobar"])
        config = NativeTransformerConfig(
            vocab_size=tokenizer.vocab_size, d_model=16, n_layers=1,
            n_heads=2, n_kv_heads=1, d_ff=32, max_seq_len=32,
        )
        model = build_model(config)
        model.train()
        result = score_candidate_continuations(
            model, tokenizer, ["foobar foobar", "foobar"], b"foobar"
        )
        self.assertEqual(result["scored_occurrences"], 3)
        self.assertEqual(result["skipped_unaligned_occurrences"], 0)
        self.assertEqual(result["scored_documents"], 2)
        self.assertGreater(result["model_input_positions"], 0)
        self.assertGreater(result["mean_nll_nats_per_byte"], 0)
        self.assertGreaterEqual(result["std_nll_nats_per_byte"], 0)
        self.assertEqual(len(result["occurrence_nll_nats_per_byte"]), 3)
        self.assertTrue(model.training)

    def test_frozen_transformer_reports_internal_token_substring_as_skipped(self):
        tokenizer = BoundaryAwarePhraseTokenizer([b"foobar"])
        config = NativeTransformerConfig(
            vocab_size=tokenizer.vocab_size, d_model=16, n_layers=1,
            n_heads=2, n_kv_heads=1, d_ff=32, max_seq_len=32,
        )
        model = build_model(config)
        result = score_candidate_continuations(
            model, tokenizer, ["foobar foobar"], b"oba"
        )
        self.assertEqual(result["scored_occurrences"], 0)
        self.assertEqual(result["skipped_unaligned_occurrences"], 2)
        self.assertIsNone(result["mean_nll_nats_per_byte"])

    def test_scorer_rejects_document_over_model_context_limit(self):
        tokenizer = BoundaryAwarePhraseTokenizer()
        config = NativeTransformerConfig(
            vocab_size=tokenizer.vocab_size, d_model=16, n_layers=1,
            n_heads=2, n_kv_heads=1, d_ff=32, max_seq_len=4,
        )
        model = build_model(config)
        with self.assertRaisesRegex(ValueError, "exceeding max_seq_len"):
            score_candidate_continuations(model, tokenizer, ["abcdef"], b"ab")

    def test_scorer_rejects_requested_device_mismatch(self):
        tokenizer = BoundaryAwarePhraseTokenizer()
        config = NativeTransformerConfig(
            vocab_size=tokenizer.vocab_size, d_model=16, n_layers=1,
            n_heads=2, n_kv_heads=1, d_ff=32, max_seq_len=32,
        )
        model = build_model(config)
        with self.assertRaisesRegex(ValueError, "does not match model device"):
            score_candidate_continuations(
                model, tokenizer, ["abc"], b"ab", device="cuda"
            )


if __name__ == "__main__":
    unittest.main()
