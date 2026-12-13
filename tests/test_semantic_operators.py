import json
import unittest
from pathlib import Path

from adgi.semantic_operators import (
    SemanticOperatorError, evaluate_semantic_operators,
    induce_negation_operator, interpret_with_operator,
)


class SemanticOperatorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).resolve().parents[1] / "examples" / "semantic_operator_seed.json"
        cls.data = json.loads(path.read_text(encoding="utf-8"))

    def test_induces_opaque_prefix_operator(self):
        model = induce_negation_operator(self.data)
        self.assertEqual(model["status"], "operator_induced")
        self.assertEqual(model["operator"], {
            "marker": "nu", "position": "prefix", "polarity": False, "contrast_count": 3
        })

    def test_negation_changes_proposition_polarity_not_event_roles(self):
        model = induce_negation_operator(self.data)
        positive = interpret_with_operator("ka dax mi", model)
        negative = interpret_with_operator("nu ka dax mi", model)
        self.assertEqual(positive["proposition"]["event"], negative["proposition"]["event"])
        self.assertTrue(positive["proposition"]["polarity"])
        self.assertFalse(negative["proposition"]["polarity"])

    def test_unseen_clause_combinations_compose_with_negation(self):
        report = evaluate_semantic_operators(self.data)
        self.assertEqual(report["status"], "passed")
        self.assertEqual(report["holdout"]["accuracy"], 1.0)

    def test_unknown_lexical_item_is_not_guessed(self):
        model = induce_negation_operator(self.data)
        result = interpret_with_operator("nu ka dax blorp", model)
        self.assertEqual(result["status"], "unknown")

    def test_unknown_operator_form_is_not_guessed(self):
        model = induce_negation_operator(self.data)
        result = interpret_with_operator("ka nu dax mi", model)
        self.assertEqual(result["status"], "unknown")

    def test_conflicting_marker_polarity_does_not_induce_operator(self):
        data = json.loads(json.dumps(self.data))
        data["training"].append({
            "utterance": "nu ka dax mi",
            "event": {"agent": "cat", "action": "chase", "patient": "dog"},
            "polarity": True,
        })
        model = induce_negation_operator(data)
        self.assertNotEqual(model["status"], "operator_induced")

    def test_requires_boolean_polarity(self):
        data = json.loads(json.dumps(self.data))
        data["training"][0]["polarity"] = "true"
        with self.assertRaises(SemanticOperatorError):
            induce_negation_operator(data)

    def test_requires_holdout(self):
        data = json.loads(json.dumps(self.data))
        data["holdout"] = []
        with self.assertRaises(SemanticOperatorError):
            evaluate_semantic_operators(data)


if __name__ == "__main__":
    unittest.main()
