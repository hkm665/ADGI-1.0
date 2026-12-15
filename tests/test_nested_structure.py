import json
import tempfile
import unittest
from pathlib import Path

from adgi.nested_structure import (NestedStructureError, parse_nested_structure,
                                   train_nested_structure_model, validate_tree_example)
from adgi.runtime import _HANDLERS, run_workflow

ROOT = Path(__file__).resolve().parents[1]


class NestedStructureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dataset = json.loads((ROOT / "examples/language_grounding_zh/nested_structure_toy.json").read_text(encoding="utf-8"))

    def test_relative_parent_position_features_are_available(self):
        from adgi.nested_structure import _node_features
        features = _node_features("abcdef", 3, 5, "ADJUNCT", "EVENT", (0, 6))
        self.assertIn("rel_start|middle|ADJUNCT", features)
        self.assertIn("rel_end|late|ADJUNCT", features)

    def test_tree_validator_accepts_nested_parent_child_spans(self):
        row = validate_tree_example(self.dataset["training"][0])
        self.assertEqual(len(row["nodes"]), 6)

    def test_tree_validator_rejects_crossing_siblings(self):
        bad = {"id":"bad","text":"abcdef","nodes":[
            {"id":"p","parent_id":None,"start":0,"end":6,"label":"ROOT"},
            {"id":"a","parent_id":"p","start":0,"end":4,"label":"A"},
            {"id":"b","parent_id":"p","start":3,"end":6,"label":"B"}]}
        with self.assertRaisesRegex(NestedStructureError, "siblings may not overlap"):
            validate_tree_example(bad)

    def test_tree_validator_rejects_child_equal_to_parent(self):
        bad = {"id":"bad","text":"abc","nodes":[
            {"id":"p","parent_id":None,"start":0,"end":3,"label":"ROOT"},
            {"id":"c","parent_id":"p","start":0,"end":3,"label":"CHILD"}]}
        with self.assertRaisesRegex(NestedStructureError, "strictly contained"):
            validate_tree_example(bad)

    def test_flat_only_data_is_not_misrepresented_as_nested_supervision(self):
        flat = {"training":[{"id":"a","text":"ab","nodes":[
            {"id":"x","parent_id":None,"start":0,"end":1,"label":"A"}]}], "holdout":[]}
        with self.assertRaisesRegex(NestedStructureError, "flat spans are not nested"):
            train_nested_structure_model(flat, epochs=1)

    def test_training_and_prediction_produce_well_formed_nested_structure(self):
        model = train_nested_structure_model(self.dataset, epochs=5, max_span_length=6)
        self.assertEqual(model["training_examples"], 4)
        self.assertEqual(model["evaluation"]["holdout_examples"], 2)
        self.assertEqual(model["evaluation"]["tree_exact_match"], 1.0)
        self.assertEqual(model["evaluation"]["node_f1"], 1.0)
        result = parse_nested_structure("小赵早晨吃饭", model)
        self.assertEqual(result["structure"], "nested_span_tree")
        ids = {n["id"] for n in result["nodes"]}
        for node in result["nodes"]:
            if node["parent_id"] is not None:
                self.assertIn(node["parent_id"], ids)
                parent = next(x for x in result["nodes"] if x["id"] == node["parent_id"])
                self.assertLessEqual(parent["start"], node["start"])
                self.assertGreaterEqual(parent["end"], node["end"])
                self.assertNotEqual((parent["start"], parent["end"]), (node["start"], node["end"]))

    def test_nested_training_is_runtime_registered(self):
        self.assertIn("nested_language_structure_training", _HANDLERS)
        self.assertIn("nested_language_structure_parsing", _HANDLERS)
        workflow = {"schema_version":1,"name":"nested-structure-smoke","tasks":[
            {"id":"train","type":"nested_language_structure_training","input":{"dataset":self.dataset,"epochs":2}}]}
        with tempfile.TemporaryDirectory() as tmp:
            report = run_workflow(workflow, state_path=Path(tmp) / "state.json", run_id="nested-smoke")
        self.assertEqual(report["summary"]["failed"], 0)
        self.assertEqual(report["summary"]["succeeded"], 1)


if __name__ == "__main__":
    unittest.main()
