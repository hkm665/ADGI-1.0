import unittest

from adgi.open_growth_tokenizer import BoundaryAwarePhraseTokenizer
from adgi.bapl_predictive_utility import (
    candidate_occurrence_spans,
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

    def test_exact_candidate_occurrence_maps_to_token_span(self):
        tokenizer = BoundaryAwarePhraseTokenizer()
        spans, skipped = candidate_occurrence_spans(tokenizer, "abcabc", b"bc")
        self.assertEqual(skipped, 0)
        self.assertEqual(
            spans,
            [(1, 3, 1, 3), (4, 6, 4, 6)],
        )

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


if __name__ == "__main__":
    unittest.main()
