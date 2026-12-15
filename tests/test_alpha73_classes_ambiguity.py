"""alpha.73 tests: learned filler classes across a vocabulary change, and ambiguity.

Two claims are pinned here. First, a class key survives a vocabulary change that a
literal key cannot -- but only with evidence and only up to the class's own
consistency. Second, the ambiguity pair is genuinely ambiguous: both gold trees are
in the parse set, so no function of the tokens can pick one.
"""
import json
import unittest
from pathlib import Path

from adgi.abstract_patterns import AbstractPatternError, induce_abstract_patterns
from adgi.lexical_classes import (
    evaluate_novel_word_transfer,
    induce_fill_classes,
    transductive_membership,
)
from adgi.recursive_patterns import _normalise, induce_recursive_grammar, parse_recursive

ROOT = Path(__file__).resolve().parent.parent
EX = ROOT / "examples" / "structural_discovery"


def _load(name):
    return json.loads((EX / name).read_text())


def _model():
    data = _load("alpha73_novel_subjects.json")
    return data, induce_abstract_patterns(data, min_support=5, max_slots=4, min_fixed=2,
                                         max_window=9)


class TestFillerClasses(unittest.TestCase):
    def test_subject_slot_admits_two_classes(self):
        _, model = _model()
        report = induce_fill_classes(model)
        subject = report["slots"]["1"]
        self.assertTrue(subject["classifiable"])
        self.assertEqual(subject["class_sizes"] if False else
                         {k: len(v) for k, v in subject["classes"].items()},
                         {"mi": 10, "mu": 10})

    def test_object_slot_admits_no_class(self):
        """Nothing in the data makes objects group, so the module must not invent a split."""
        _, model = _model()
        report = induce_fill_classes(model)
        self.assertFalse(report["slots"]["5"]["classifiable"])

    def test_marker_slot_admits_no_class_either(self):
        _, model = _model()
        report = induce_fill_classes(model)
        self.assertFalse(report["slots"]["2"]["classifiable"])

    def test_purity_beyond_the_noise_floor_refuses_to_classify(self):
        _, model = _model()
        report = induce_fill_classes(model, purity=0.95)
        self.assertFalse(report["slots"].get("1", {"classifiable": False})["classifiable"])

    def test_purity_outside_range_is_rejected(self):
        _, model = _model()
        with self.assertRaises(AbstractPatternError):
            induce_fill_classes(model, purity=0.4)


class TestNovelWordTransfer(unittest.TestCase):
    def test_class_key_beats_literal_key_on_unseen_words(self):
        data, model = _model()
        result = evaluate_novel_word_transfer(data["holdout"], model, slot=1, anchor=2)
        self.assertGreater(result["budgets"]["3"]["accuracy"], 0.85)
        self.assertLess(result["unigram_accuracy"], 0.6)

    def test_one_occurrence_is_not_enough(self):
        data, model = _model()
        result = evaluate_novel_word_transfer(data["holdout"], model, slot=1, anchor=2)
        self.assertLess(result["budgets"]["1"]["accuracy"], 0.6)

    def test_accuracy_reaches_the_noise_ceiling_not_unity(self):
        data, model = _model()
        result = evaluate_novel_word_transfer(data["holdout"], model, slot=1, anchor=2)
        self.assertLessEqual(result["budgets"]["all"]["accuracy"], 0.95)
        self.assertGreater(result["budgets"]["all"]["accuracy"], 0.85)

    def test_evidence_budget_is_respected(self):
        data = _load("alpha73_novel_subjects.json")
        known = {}
        limited = transductive_membership(data["holdout"], slot=1, anchor=2, known=known,
                                          max_evidence=1)
        full = transductive_membership(data["holdout"], slot=1, anchor=2, known=known)
        self.assertTrue(all(info["evidence"] <= 2 for info in limited.values()))
        self.assertTrue(any(info["evidence"] > 2 for info in full.values()))


class TestAmbiguity(unittest.TestCase):
    def test_both_gold_trees_are_in_the_parse_set(self):
        data = _load("alpha73_ambiguous_pair.json")
        grammar = induce_recursive_grammar(data)
        for row in data["holdout"]:
            parsed = parse_recursive(row["tokens"], grammar, max_depth=4)
            candidates = {_normalise(p) for p in parsed["parses"]}
            self.assertIn(_normalise(row["gold_brackets"]), candidates)
            self.assertIn(_normalise(row["alt_brackets"]), candidates)

    def test_the_two_golds_share_the_surface_string(self):
        data = _load("alpha73_ambiguous_pair.json")
        grammar = induce_recursive_grammar(data)
        for row in data["holdout"]:
            self.assertEqual(len(row["tokens"]), 2 * row["gold_depth"] + 1)
            self.assertNotEqual(_normalise(row["gold_brackets"]),
                                _normalise(row["alt_brackets"]))
            self.assertIn(grammar["operator"], row["tokens"])

    def test_a_depth_cap_collapses_the_candidate_set(self):
        """A constraint can remove candidates; it cannot rank the survivors."""
        data = _load("alpha73_ambiguous_pair.json")
        grammar = induce_recursive_grammar(data)
        row = next(r for r in data["holdout"] if r["gold_depth"] == 3)
        shallow = parse_recursive(row["tokens"], grammar, max_depth=2)["parse_count"]
        deep = parse_recursive(row["tokens"], grammar, max_depth=4)["parse_count"]
        self.assertLess(shallow, deep)

    def test_parser_returns_no_duplicate_parses(self):
        data = _load("alpha73_ambiguous_pair.json")
        grammar = induce_recursive_grammar(data)
        for row in data["holdout"]:
            parsed = parse_recursive(row["tokens"], grammar, max_depth=4)
            normalised = [_normalise(p) for p in parsed["parses"]]
            self.assertEqual(len(normalised), len(set(normalised)))


if __name__ == "__main__":
    unittest.main()