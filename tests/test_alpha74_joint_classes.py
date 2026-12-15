"""alpha.74 tests: classes that exist only as an interaction between two anchors.

The corpus is built so that neither the frame nor the subject class separates the
object vocabulary, while the pair does. These tests pin that difference, and they pin
the two ways this can go wrong: merging everything into one class, or fragmenting when
a dimension is too fine.
"""
import json
import unittest
from pathlib import Path

from adgi.abstract_patterns import AbstractPatternError, induce_abstract_patterns
from adgi.lexical_classes import (
    evaluate_joint_transfer,
    induce_joint_fill_classes,
)

ROOT = Path(__file__).resolve().parent.parent
EX = ROOT / "examples" / "structural_discovery"
PARAMS = dict(min_support=5, max_slots=4, min_fixed=2, max_window=10)


def _load():
    return json.loads((EX / "alpha74_joint_anchors.json").read_text())


def _model(data):
    return induce_abstract_patterns(data, **PARAMS)


class TestInteractionIsRequired(unittest.TestCase):
    def test_frame_alone_finds_no_classes(self):
        data = _load()
        report = induce_joint_fill_classes(_model(data), word_ordinal=2, dims=("frame",))
        self.assertEqual(report["distinct_support_sets"], 1)
        self.assertFalse(report["classifiable"])

    def test_subject_class_alone_finds_no_classes(self):
        data = _load()
        report = induce_joint_fill_classes(_model(data), word_ordinal=2, dims=("anchor",))
        self.assertEqual(report["distinct_support_sets"], 1)
        self.assertFalse(report["classifiable"])

    def test_the_pair_separates_them_into_two_equal_classes(self):
        data = _load()
        report = induce_joint_fill_classes(_model(data), word_ordinal=2,
                                           dims=("frame", "anchor"))
        self.assertTrue(report["classifiable"])
        self.assertEqual(report["class_count"], 2)
        self.assertEqual(sorted(len(v) for v in report["classes"].values()), [10, 10])

    def test_the_recovered_classes_match_the_generator(self):
        data = _load()
        report = induce_joint_fill_classes(_model(data), word_ordinal=2,
                                           dims=("frame", "anchor"))
        recovered = {frozenset(v) for v in report["classes"].values()}
        expected = {frozenset(f"o{i:02d}" for i in range(0, 10)),
                    frozenset(f"o{i:02d}" for i in range(10, 20))}
        self.assertEqual(recovered, expected)

    def test_unknown_dimension_is_rejected(self):
        data = _load()
        with self.assertRaises(AbstractPatternError):
            induce_joint_fill_classes(_model(data), word_ordinal=2, dims=("lexeme",))


class TestJointTransfer(unittest.TestCase):
    def test_unseen_objects_are_predicted_above_chance(self):
        data = _load()
        result = evaluate_joint_transfer(data["holdout"], _model(data), word_ordinal=2,
                                         target_ordinal=3)
        self.assertGreater(result["budgets"]["all"]["accuracy"], 0.85)
        self.assertLess(result["unigram_accuracy"], 0.6)

    def test_accuracy_stops_at_the_noise_ceiling(self):
        data = _load()
        result = evaluate_joint_transfer(data["holdout"], _model(data), word_ordinal=2,
                                         target_ordinal=3)
        ceiling = 1.0 - data["design"]["marker_noise_percent"] / 100.0
        self.assertLessEqual(result["budgets"]["all"]["accuracy"], ceiling + 0.03)

    def test_one_observation_is_enough_when_the_cell_sets_are_disjoint(self):
        """Honest reading: this design is easy, and the report must say so."""
        data = _load()
        result = evaluate_joint_transfer(data["holdout"], _model(data), word_ordinal=2,
                                         target_ordinal=3, evidence_budgets=(1,))
        self.assertGreater(result["budgets"]["1"]["accuracy"], 0.85)

    def test_unclassifiable_design_returns_no_accuracy_claim(self):
        data = _load()
        result = evaluate_joint_transfer(data["holdout"], _model(data), word_ordinal=2,
                                         target_ordinal=3, dims=("frame",))
        self.assertFalse(result["classifiable"])
        self.assertNotIn("budgets", result)


if __name__ == "__main__":
    unittest.main()