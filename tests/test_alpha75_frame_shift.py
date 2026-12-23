"""alpha.75 tests: can a class survive a change of frame?

The corpus holds shape fixed and replaces the vocabulary, then holds vocabulary fixed and
changes the shape. The point of the tests is that these are different failures and only one
of them looks like a wrong answer -- the other produces no answer at all.
"""
import json
import unittest
from pathlib import Path

from adgi.abstract_patterns import induce_abstract_patterns
from adgi.lexical_classes import (
    evaluate_joint_transfer,
    induce_joint_fill_classes,
)

ROOT = Path(__file__).resolve().parent.parent
EX = ROOT / "examples" / "structural_discovery" / "alpha75_frame_shift.json"
PARAMS = dict(min_support=5, max_slots=4, min_fixed=2, max_window=10)


def _data():
    return json.loads(EX.read_text())


def _model(data):
    return induce_abstract_patterns(data, **PARAMS)


class TestCorpusIntegrity(unittest.TestCase):
    def test_the_new_frames_never_appear_in_training(self):
        data = _data()
        new_literals = set(data["design"]["frames"]["f3"]) | set(data["design"]["frames"]["f4"])
        new_literals -= {"S", "M", "O", "N"}
        seen = {t for row in data["training"] for t in row["tokens"]}
        self.assertFalse(new_literals & seen)

    def test_f3_has_the_same_layout_as_f1(self):
        data = _data()
        f1, f3 = data["design"]["frames"]["f1"], data["design"]["frames"]["f3"]
        self.assertEqual(len(f1), len(f3))
        self.assertEqual([i for i, t in enumerate(f1) if t in ("S", "M", "O", "N")],
                         [i for i, t in enumerate(f3) if t in ("S", "M", "O", "N")])

    def test_f4_has_a_different_skeleton(self):
        data = _data()
        self.assertNotEqual(len(data["design"]["frames"]["f4"]),
                            len(data["design"]["frames"]["f1"]))


class TestFrameKeys(unittest.TestCase):
    def test_literal_key_keeps_the_classes(self):
        data = _data()
        report = induce_joint_fill_classes(_model(data), word_ordinal=2,
                                           dims=("frame", "anchor"), frame_key="literal")
        self.assertTrue(report["classifiable"])
        self.assertEqual(sorted(len(v) for v in report["classes"].values()), [10, 10])

    def test_layout_key_keeps_the_classes_but_loses_them_as_literals(self):
        data = _data()
        model = _model(data)
        literal = induce_joint_fill_classes(model, word_ordinal=2, dims=("frame", "anchor"),
                                           frame_key="literal")
        layout = induce_joint_fill_classes(model, word_ordinal=2, dims=("frame", "anchor"),
                                          frame_key="layout")
        self.assertEqual(sorted(len(v) for v in layout["classes"].values()), [10, 10])
        self.assertIn("ka", repr(list(literal["classes"])))
        self.assertNotIn("ka", repr(list(layout["classes"])))

    def test_too_coarse_a_key_merges_the_classes(self):
        data = _data()
        report = induce_joint_fill_classes(_model(data), word_ordinal=2,
                                           dims=("frame", "anchor"), frame_key="shape")
        self.assertFalse(report["classifiable"])
        self.assertEqual(report["class_count"], 1)
        self.assertEqual(report["class_sizes"] if "class_sizes" in report else
                         sorted(len(v) for v in report["classes"].values()), [20])


class TestTransferUnderShift(unittest.TestCase):
    def test_literal_key_cannot_even_score_the_new_frame(self):
        data = _data()
        result = evaluate_joint_transfer(data["holdout_unseen_frame"], _model(data),
                                         word_ordinal=2, target_ordinal=3,
                                         frame_key="literal")
        self.assertTrue(result["classifiable"])
        self.assertEqual(result["examples"], 0)
        self.assertEqual(result["unscored_examples"], len(data["holdout_unseen_frame"]))

    def test_layout_key_scores_the_new_frame_at_the_noise_ceiling(self):
        data = _data()
        result = evaluate_joint_transfer(data["holdout_unseen_frame"], _model(data),
                                         word_ordinal=2, target_ordinal=3,
                                         frame_key="layout")
        best = result["budgets"]["all"]
        self.assertEqual(result["examples"], len(data["holdout_unseen_frame"]))
        self.assertEqual(result["unscored_examples"], 0)
        self.assertEqual(best["fallback"], 0)
        self.assertGreater(best["accuracy"], 0.85)

    def test_layout_key_does_not_regress_on_the_seen_frame(self):
        data = _data()
        model = _model(data)
        literal = evaluate_joint_transfer(data["holdout_seen_frame"], model, word_ordinal=2,
                                          target_ordinal=3, frame_key="literal")
        layout = evaluate_joint_transfer(data["holdout_seen_frame"], model, word_ordinal=2,
                                         target_ordinal=3, frame_key="layout")
        self.assertEqual(literal["budgets"]["all"]["accuracy"],
                         layout["budgets"]["all"]["accuracy"])

    def test_layout_key_still_dies_on_a_new_skeleton(self):
        """The honest limit: layout survives vocabulary, not shape."""
        data = _data()
        result = evaluate_joint_transfer(data["holdout_unseen_shape"], _model(data),
                                         word_ordinal=2, target_ordinal=3,
                                         frame_key="layout")
        self.assertEqual(result["examples"], 0)
        self.assertEqual(result["unscored_examples"], len(data["holdout_unseen_shape"]))

    def test_unclassifiable_key_returns_no_accuracy_claim(self):
        data = _data()
        result = evaluate_joint_transfer(data["holdout_seen_frame"], _model(data),
                                         word_ordinal=2, target_ordinal=3,
                                         frame_key="shape")
        self.assertFalse(result["classifiable"])
        self.assertNotIn("budgets", result)
        self.assertNotIn("unigram_accuracy", result)
        self.assertEqual(result["unscored_examples"], len(_data()["holdout_seen_frame"]))


if __name__ == "__main__":
    unittest.main()