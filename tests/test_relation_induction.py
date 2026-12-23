import json
import unittest
from pathlib import Path
from adgi.relation_induction import RelationInductionError, induce_pairwise_relations

ROOT = Path(__file__).resolve().parents[1]

class PairwiseRelationInductionTests(unittest.TestCase):
    def setUp(self):
        self.data = json.loads((ROOT / "examples/relationship_observations.json").read_text(encoding="utf-8"))

    def test_discovers_sum_invariant_from_training_and_holdout(self):
        result = induce_pairwise_relations(self.data)
        matches = [c for c in result["candidates"] if c["relation"] == "x+y=10"]
        self.assertEqual(len(matches), 1)
        self.assertTrue(matches[0]["validation"]["passed"])

    def test_holdout_counterexample_rejects_training_candidate(self):
        bad = json.loads(json.dumps(self.data))
        bad["validation"].append({"before": {"x": 1, "y": 1}, "after": {"x": 2, "y": 2}})
        result = induce_pairwise_relations(bad)
        self.assertFalse(any(c["relation"] == "x+y=10" for c in result["candidates"]))
        self.assertTrue(any(c["relation"] == "x+y=10" and c["rejection_reason"] == "held_out_counterexample"
                            for c in result["rejected_candidates"]))

    def test_rejects_non_integer_schema(self):
        bad = json.loads(json.dumps(self.data))
        bad["state_schema"]["y"]["type"] = "bool"
        with self.assertRaises(RelationInductionError):
            induce_pairwise_relations(bad)

    def test_rejects_malformed_observation(self):
        bad = json.loads(json.dumps(self.data))
        bad["training"][0]["before"] = {"x": 1}
        with self.assertRaises(RelationInductionError):
            induce_pairwise_relations(bad)

if __name__ == "__main__":
    unittest.main()

class AffineRelationInductionTests(unittest.TestCase):
    def setUp(self):
        self.data = json.loads((ROOT / "examples/three_variable_relation_observations.json").read_text(encoding="utf-8"))

    def test_discovers_three_variable_affine_invariant(self):
        result = induce_pairwise_relations(self.data)
        matches = [c for c in result["composite_candidates"]
                   if c["coefficients"] == {"x": 1, "y": 1, "z": -1} and c["constant"] == 0]
        self.assertEqual(len(matches), 1)
        self.assertTrue(matches[0]["validation"]["passed"])

    def test_held_out_counterexample_rejects_affine_candidate(self):
        bad = json.loads(json.dumps(self.data))
        bad["validation"].append({"before": {"x": 0, "y": 0, "z": 1},
                                  "after": {"x": 0, "y": 0, "z": 1}})
        result = induce_pairwise_relations(bad)
        self.assertTrue(any(c["coefficients"] == {"x": 1, "y": 1, "z": -1}
                            and c["rejection_reason"] == "held_out_counterexample"
                            for c in result["rejected_composite_candidates"]))

    def test_coefficient_bound_is_limited(self):
        with self.assertRaises(RelationInductionError):
            induce_pairwise_relations(self.data, 4)

    def test_affine_candidates_are_separate_from_pairwise_candidates(self):
        result = induce_pairwise_relations(self.data)
        self.assertIn("composite_candidates", result)
        self.assertIn("rejected_composite_candidates", result)

