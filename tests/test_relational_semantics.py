import json
import unittest
from pathlib import Path

from adgi.relational_semantics import (
    RelationalSemanticError, evaluate_relational_semantics,
    induce_relational_grammar, interpret_event,
)


class RelationalSemanticTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).resolve().parents[1] / "examples" / "relational_semantics_seed.json"
        cls.data = json.loads(path.read_text(encoding="utf-8"))

    def test_induces_role_order_and_opaque_lexicon(self):
        model = induce_relational_grammar(self.data)
        self.assertEqual(model["status"], "grammar_induced")
        self.assertEqual(model["grammar"], ["agent", "action", "patient"])
        self.assertEqual(model["lexicon"]["ka"], "cat")
        self.assertEqual(model["lexicon"]["dax"], "chase")

    def test_role_reversal_changes_meaning(self):
        model = induce_relational_grammar(self.data)
        forward = interpret_event("ka dax mi", model)
        reverse = interpret_event("mi dax ka", model)
        self.assertEqual(forward["event"], {"agent": "cat", "action": "chase", "patient": "dog"})
        self.assertEqual(reverse["event"], {"agent": "dog", "action": "chase", "patient": "cat"})
        self.assertNotEqual(forward["event"], reverse["event"])

    def test_unseen_combinations_generalize(self):
        result = evaluate_relational_semantics(self.data)
        self.assertEqual(result["status"], "passed")
        self.assertEqual(result["holdout"]["accuracy"], 1.0)

    def test_unknown_word_is_not_guessed(self):
        model = induce_relational_grammar(self.data)
        result = interpret_event("ka dax blorp", model)
        self.assertEqual(result["status"], "unknown")
        self.assertEqual(result["unknown_tokens"], ["blorp"])

    def test_ambiguous_role_order_is_preserved(self):
        data = {"training": [
            {"utterance": "a b c", "event": {"agent": "x", "action": "r", "patient": "y"}},
            {"utterance": "a b c", "event": {"agent": "x", "action": "r", "patient": "y"}},
            {"utterance": "a b c", "event": {"agent": "x", "action": "r", "patient": "y"}},
        ]}
        model = induce_relational_grammar(data)
        self.assertNotEqual(model["status"], "grammar_induced")
        self.assertIsNone(model["grammar"])

    def test_rejects_wrong_arity(self):
        with self.assertRaises(RelationalSemanticError):
            interpret_event("ka dax", induce_relational_grammar(self.data))

    def test_rejects_missing_event_role(self):
        bad = {"training": [{"utterance": "a b c", "event": {"agent": "x", "action": "r"}}] * 3}
        with self.assertRaises(RelationalSemanticError):
            induce_relational_grammar(bad)

    def test_requires_minimum_training_examples(self):
        with self.assertRaises(RelationalSemanticError):
            induce_relational_grammar({"training": []})


if __name__ == "__main__":
    unittest.main()
