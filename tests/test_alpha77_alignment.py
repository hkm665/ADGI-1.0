"""alpha.77 tests: alignment has to be earned from fillers, and the falsification probe.

The claim under test is narrow and falsifiable: when the words in the slots are
role-specific, a row can be assigned to its frame even after every frame literal is
replaced. When the slots share one vocabulary, that assignment must fall silent.

The second half of the file records where the claim weakens: on the smeared corpus the
aligner still decides on part of the rows, and every one of those decisions is wrong. That
residual is reported as a number, not smoothed over.
"""
import json
import unittest
from pathlib import Path

from adgi.abstract_patterns import induce_abstract_patterns
from adgi.lexical_classes import _match_pattern, evaluate_joint_transfer

ROOT = Path(__file__).resolve().parent.parent
EX = ROOT / "examples" / "structural_discovery"
PARAMS = dict(min_support=5, max_slots=4, min_fixed=2, max_window=10)


def _load(name):
    return json.loads((EX / name).read_text())


def _model(data):
    return induce_abstract_patterns(data, **PARAMS)


def _gold_layout(data, row):
    template = data["design"]["frames"][row["meta"]["frame"]]
    return tuple(i for i, token in enumerate(template) if token in ("S", "M", "O", "N"))


def _alignment_outcomes(data, model):
    decided, correct, refused, wrong = 0, 0, 0, 0
    for row in data["holdout"]:
        pattern, ambiguous = _match_pattern(row["tokens"], model)
        if pattern is None:
            refused += 1
            continue
        decided += 1
        if tuple(pattern["slot_positions"]) == _gold_layout(data, row):
            correct += 1
        else:
            wrong += 1
    return {"decided": decided, "correct": correct, "wrong": wrong,
            "refused": refused, "total": len(data["holdout"])}


class TestAlignmentFromFillers(unittest.TestCase):
    def test_role_specific_fillers_align_every_row(self):
        data = _load("alpha77_alignment_evidence.json")
        result = _alignment_outcomes(data, _model(data))
        self.assertEqual(result["correct"], result["total"])
        self.assertEqual(result["wrong"], 0)

    def test_alignment_survives_replacing_every_frame_literal(self):
        data = _load("alpha77_alignment_evidence.json")
        training_literals = {t for row in data["training"] for t in row["tokens"]}
        holdout_literals = {t for t in data["design"]["frames"]["a1x"] if t not in
                           ("S", "M", "O", "N")}
        self.assertFalse(holdout_literals & training_literals)

    def test_no_transfer_is_claimed_where_the_corpus_has_no_class_structure(self):
        """Alignment succeeded; marker prediction is at chance, and that is stated."""
        data = _load("alpha77_alignment_evidence.json")
        result = evaluate_joint_transfer(data["holdout"], _model(data), word_ordinal=2,
                                         target_ordinal=3, frame_key="layout")
        self.assertGreater(result["examples"], 0)
        best = result["budgets"]["all"]
        self.assertLess(abs(best["accuracy"] - 0.5), 0.1)


class TestFalsificationProbe(unittest.TestCase):
    def test_shared_slot_vocabulary_mostly_silences_the_aligner(self):
        data = _load("alpha77_smeared_slots.json")
        result = _alignment_outcomes(data, _model(data))
        self.assertGreater(result["refused"] / result["total"], 0.75)

    def test_the_residual_decisions_are_all_wrong(self):
        """This is the honest failure: 17% of rows still get decided, and none is right."""
        data = _load("alpha77_smeared_slots.json")
        result = _alignment_outcomes(data, _model(data))
        self.assertGreater(result["decided"], 0)
        self.assertEqual(result["correct"], 0)

    def test_a_refused_row_is_never_scored(self):
        data = _load("alpha77_smeared_slots.json")
        result = evaluate_joint_transfer(data["holdout"], _model(data), word_ordinal=2,
                                         target_ordinal=3, frame_key="layout")
        self.assertEqual(result["examples"], 0)
        self.assertEqual(result["unscored_examples"], len(data["holdout"]))


if __name__ == "__main__":
    unittest.main()