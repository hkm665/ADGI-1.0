"""alpha.76 tests: who picks the abstraction level, and what happens when nobody can.

Two claims are under test. First, that a renaming probe removes the literal key on evidence
rather than by preference. Second, that when a row carries no evidence about which frame it
belongs to, the system refuses instead of guessing -- because before the guard, the same
rows produced either a lucky 0.92 or a confident 0.00.
"""
import json
import unittest
from pathlib import Path

from adgi.abstract_patterns import induce_abstract_patterns
from adgi.frame_selection import (
    PARAMS,
    key_invariance,
    rename_tokens,
    select_frame_key,
    selection_table,
)
from adgi.lexical_classes import evaluate_joint_transfer

ROOT = Path(__file__).resolve().parent.parent
EX = ROOT / "examples" / "structural_discovery"


def _load(name):
    return json.loads((EX / name).read_text())


class TestRenamingProbe(unittest.TestCase):
    def test_renaming_is_a_bijection(self):
        data = _load("alpha75_frame_shift.json")
        rows = rename_tokens(data["training"][:5])
        for original, renamed in zip(data["training"][:5], rows):
            self.assertEqual(len(original["tokens"]), len(renamed["tokens"]))
            self.assertEqual(len(set(original["tokens"])), len(set(renamed["tokens"])))

    def test_renaming_preserves_which_tokens_were_equal(self):
        data = _load("alpha75_frame_shift.json")
        rows = rename_tokens(data["training"][:5])
        for original, renamed in zip(data["training"][:5], rows):
            for i in range(len(original["tokens"])):
                for j in range(len(original["tokens"])):
                    self.assertEqual(original["tokens"][i] == original["tokens"][j],
                                     renamed["tokens"][i] == renamed["tokens"][j])

    def test_literal_key_does_not_survive_renaming(self):
        data = _load("alpha75_frame_shift.json")
        report = key_invariance(data, data["holdout_seen_frame"], "literal")
        self.assertEqual(report["invariance"], 0.0)

    def test_shape_keys_survive_renaming(self):
        data = _load("alpha75_frame_shift.json")
        for frame_key in ("layout", "width", "gaps", "shape"):
            report = key_invariance(data, data["holdout_seen_frame"], frame_key)
            self.assertEqual(report["invariance"], 1.0, frame_key)


class TestSelection(unittest.TestCase):
    def test_literal_is_rejected_on_evidence(self):
        data = _load("alpha75_frame_shift.json")
        result = select_frame_key(data, data["holdout_seen_frame"])
        reasons = {r["frame_key"]: r["reason"] for r in result["rejected"]}
        self.assertIn("literal", reasons)
        self.assertEqual(reasons["literal"], "changes under renaming")

    def test_the_choice_is_never_the_literal_key(self):
        for name in ("alpha75_frame_shift.json", "alpha76_layout_vs_width.json"):
            data = _load(name)
            result = select_frame_key(data, data["holdout_seen_frame"])
            self.assertNotEqual(result["chosen"], "literal", name)

    def test_a_too_coarse_key_is_rejected_when_the_corpus_exposes_it(self):
        data = _load("alpha76_layout_vs_width.json")   # both frames eight tokens wide
        result = select_frame_key(data, data["holdout_seen_frame"])
        reasons = {r["frame_key"]: r["reason"] for r in result["rejected"]}
        self.assertEqual(reasons.get("width"), "not classifiable")
        self.assertNotEqual(result["chosen"], "width")

    def test_the_same_width_key_is_kept_when_nothing_contradicts_it(self):
        data = _load("alpha75_frame_shift.json")       # widths 8 and 7
        result = select_frame_key(data, data["holdout_seen_frame"])
        self.assertIn("width", result["survivors"])

    def test_ties_are_reported_rather_than_hidden(self):
        data = _load("alpha75_frame_shift.json")
        result = select_frame_key(data, data["holdout_seen_frame"])
        self.assertTrue(result["indistinguishable_on_dev"],
                        "three keys score identically here; the report must say so")

    def test_selection_table_is_auditable(self):
        data = _load("alpha75_frame_shift.json")
        table = selection_table(data, data["holdout_seen_frame"])
        self.assertEqual({row["frame_key"] for row in table},
                         {"literal", "layout", "width", "gaps", "shape"})
        for row in table:
            for column in ("C1_classifiable", "C2_invariance", "C3_dev_accuracy",
                           "C4_distinct_frame_keys", "C5_components"):
                self.assertIn(column, row)


class TestAlignmentAmbiguity(unittest.TestCase):
    def test_rows_without_alignment_evidence_are_refused(self):
        """alpha.77 added filler-based alignment, so this is now the half that stays silent.

        The half with unknown fillers *and* an unseen layout still has nothing to decide on;
        the other half is recovered in alpha.77 and is tested there.
        """
        data = _load("alpha76_layout_vs_width.json")
        model = induce_abstract_patterns(data, **PARAMS)
        result = evaluate_joint_transfer(data["holdout_new_vocabulary_other_layout"], model,
                                         word_ordinal=2, target_ordinal=3, frame_key="layout")
        self.assertEqual(result["examples"], 0)
        self.assertEqual(result["alignment_ambiguous_examples"],
                         len(data["holdout_new_vocabulary_other_layout"]))

    def test_unambiguous_rows_are_still_scored(self):
        data = _load("alpha75_frame_shift.json")        # widths 8 and 7: one pattern per width
        model = induce_abstract_patterns(data, **PARAMS)
        result = evaluate_joint_transfer(data["holdout_unseen_frame"], model,
                                         word_ordinal=2, target_ordinal=3, frame_key="layout")
        self.assertEqual(result["alignment_ambiguous_examples"], 0)
        self.assertEqual(result["examples"], len(data["holdout_unseen_frame"]))
        self.assertGreater(result["budgets"]["all"]["accuracy"], 0.85)

    def test_literal_key_never_claims_ambiguity(self):
        data = _load("alpha76_layout_vs_width.json")
        model = induce_abstract_patterns(data, **PARAMS)
        result = evaluate_joint_transfer(data["holdout_seen_frame"], model,
                                         word_ordinal=2, target_ordinal=3, frame_key="literal")
        self.assertEqual(result["alignment_ambiguous_examples"], 0)


if __name__ == "__main__":
    unittest.main()