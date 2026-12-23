"""alpha.72 tests: cross-generator transfer, bounded recursion, slot ceiling.

The point of these tests is to keep the *negative* results negative. If a future
change makes the reordered frame transfer again, or makes the unseen-content
corpus beat unigram, that is a real finding and this file must be updated on
purpose rather than by accident.
"""
import json
import unittest
from pathlib import Path

from adgi.abstract_patterns import (
    AbstractPatternError,
    evaluate_abstract_patterns,
    induce_abstract_patterns,
)
from adgi.recursive_patterns import (
    RecursivePatternError,
    catalan,
    canonical_bracketing,
    evaluate_recursive,
    induce_recursive_grammar,
    parse_recursive,
)
from adgi.transfer import per_position, transfer_ledger

ROOT = Path(__file__).resolve().parent.parent
EX = ROOT / "examples" / "structural_discovery"


def _load(name):
    return json.loads((EX / name).read_text())


def _a_model():
    return induce_abstract_patterns(_load("alpha72_gen_a.json"), min_support=5, max_slots=4,
                                    min_fixed=2, max_window=9)


class TestCrossGeneratorTransfer(unittest.TestCase):
    def test_reordered_frame_does_not_transfer_at_all(self):
        model = _a_model()
        row = transfer_ledger(model, {"b1": _load("alpha72_gen_b1_reordered.json")})["rows"][0]
        self.assertEqual(row["span_f1"], 0.0)
        self.assertEqual(row["predictable_positions"], 0)

    def test_disjoint_lexicon_does_not_transfer_at_all(self):
        model = _a_model()
        row = transfer_ledger(model, {"b2": _load("alpha72_gen_b2_disjoint.json")})["rows"][0]
        self.assertEqual(row["span_f1"], 0.0)
        self.assertEqual(row["predictable_positions"], 0)

    def test_same_frame_transfers_layout_but_not_vocabulary(self):
        """The uncomfortable case: perfect spans, zero lexical gain."""
        model = _a_model()
        row = transfer_ledger(model, {"b3": _load("alpha72_gen_b3_newcontent.json")})["rows"][0]
        self.assertEqual(row["span_f1"], 1.0)
        self.assertEqual(row["exact_match"], 1.0)
        # reconstruction on unseen content must not beat the unigram control
        self.assertAlmostEqual(row["conditional_top1"], row["unigram_top1"], places=4)

    def test_seen_content_still_gets_the_conditional_gain(self):
        model = _a_model()
        own = per_position(model, _load("alpha72_gen_a.json"), (2,))
        self.assertEqual(own["2"]["conditional_top1"], 1.0)
        self.assertLess(own["2"]["marginal_top1"], 1.0)

    def test_unseen_content_collapses_the_marker_dependency(self):
        model = _a_model()
        b3 = per_position(model, _load("alpha72_gen_b3_newcontent.json"), (2,))
        # the conditional table is keyed by literal subject values; unseen subjects miss
        self.assertEqual(b3["2"]["conditional_top1"], b3["2"]["unigram_top1"])
        self.assertLess(b3["2"]["conditional_top1"], 1.0)


class TestRecursion(unittest.TestCase):
    def test_catalan_counts(self):
        self.assertEqual([catalan(n) for n in range(1, 6)], [1, 2, 5, 14, 42])

    def test_grammar_is_read_off_an_induced_pattern(self):
        data = _load("alpha72_nested_right.json")
        grammar = induce_recursive_grammar(data)
        self.assertEqual(grammar["operator"], "pek")
        self.assertIn("R -> R", grammar["production"])

    def test_grammar_requires_a_binary_pattern(self):
        data = {"training": [{"id": "a", "tokens": ["x", "y"]},
                             {"id": "b", "tokens": ["x", "z"]}], "holdout": []}
        with self.assertRaises(RecursivePatternError):
            induce_recursive_grammar(data, min_support=2, max_window=3, min_fixed=1)

    def test_depth_limit_is_a_hard_ceiling(self):
        data = _load("alpha72_nested_right.json")
        grammar = induce_recursive_grammar(data)
        shallow = evaluate_recursive(data, grammar, max_depth=3, strategy="right")
        deep = evaluate_recursive(data, grammar, max_depth=4, strategy="right")
        self.assertLess(shallow["gold_in_parse_set"], 1.0)
        self.assertEqual(deep["gold_in_parse_set"], 1.0)
        self.assertLess(shallow["by_depth"]["4"]["gold_in_parse_set"], 1.0)

    def test_ambiguity_is_not_resolved_by_structure(self):
        data = _load("alpha72_nested_right.json")
        grammar = induce_recursive_grammar(data)
        parsed = parse_recursive(data["holdout"][0]["tokens"], grammar, max_depth=4)
        if parsed["leaf_count"] >= 3:
            self.assertGreater(parsed["parse_count"], 1)

    def test_tie_break_is_a_named_convention(self):
        data = _load("alpha72_nested_right.json")
        grammar = induce_recursive_grammar(data)
        right = evaluate_recursive(data, grammar, max_depth=4, strategy="right")
        left = evaluate_recursive(data, grammar, max_depth=4, strategy="left")
        self.assertEqual(right["gold_in_parse_set"], left["gold_in_parse_set"])
        self.assertGreater(right["canonical_match"], left["canonical_match"])

    def test_left_and_right_corpora_need_opposite_conventions(self):
        grammar_r = induce_recursive_grammar(_load("alpha72_nested_right.json"))
        grammar_l = induce_recursive_grammar(_load("alpha72_nested_left.json"))
        r = evaluate_recursive(_load("alpha72_nested_right.json"), grammar_r, max_depth=4, strategy="right")
        l = evaluate_recursive(_load("alpha72_nested_left.json"), grammar_l, max_depth=4, strategy="right")
        self.assertGreater(r["canonical_match"], l["canonical_match"])

    def test_canonical_bracketing_rejects_bad_strategy(self):
        grammar = induce_recursive_grammar(_load("alpha72_nested_right.json"))
        with self.assertRaises(RecursivePatternError):
            canonical_bracketing(["a", "pek", "b"], grammar, strategy="middle")


class TestSlotCeiling(unittest.TestCase):
    def test_five_variable_corpus_is_unrepresentable_below_five_slots(self):
        data = _load("alpha72_five_variable.json")
        capped = induce_abstract_patterns(data, min_support=3, max_slots=4, min_fixed=2,
                                         max_window=9)
        self.assertEqual(evaluate_abstract_patterns(data, capped)["exact_match"], 0.0)

    def test_unbounded_slots_reproduce_the_corpus(self):
        data = _load("alpha72_five_variable.json")
        model = induce_abstract_patterns(data, min_support=3, max_slots=None, min_fixed=2,
                                         max_window=9)
        self.assertEqual(len(model["patterns"]), 1)
        self.assertEqual(evaluate_abstract_patterns(data, model)["exact_match"], 1.0)

    def test_unbounded_slots_are_indistinguishable_when_three_are_enough(self):
        data = _load("alpha70_three_variable.json")
        capped = induce_abstract_patterns(data, min_support=2, max_slots=3, min_fixed=2,
                                         max_window=10)
        free = induce_abstract_patterns(data, min_support=2, max_slots=None, min_fixed=2,
                                        max_window=10)
        self.assertEqual(len(capped["patterns"]), len(free["patterns"]))
        self.assertEqual(evaluate_abstract_patterns(data, free)["exact_match"], 1.0)

    def test_invalid_ceiling_is_rejected(self):
        data = _load("alpha70_three_variable.json")
        with self.assertRaises(AbstractPatternError):
            induce_abstract_patterns(data, min_support=2, max_slots=0)


if __name__ == "__main__":
    unittest.main()