import json
import tempfile
import unittest
from pathlib import Path
from adgi.exploration_loop import design_experiment, submit_observation
from adgi.relation_reasoning import RelationReasoningError
from adgi.cognition import CognitiveStateStore


class ExplorationLoopTests(unittest.TestCase):
    def setUp(self):
        self.data = {"variables": ["x", "y"],
                     "models": [{"id": "x_model", "coefficients": {"x": 1}},
                                {"id": "y_model", "coefficients": {"y": 1}}],
                     "domains": {"x": {"min": 0, "max": 2}, "y": {"min": 0, "max": 2}}}
        self.tmp = tempfile.TemporaryDirectory()
        self.ledger = Path(self.tmp.name) / "ledger.json"
    def tearDown(self): self.tmp.cleanup()
    def test_design_proposes_not_observation(self):
        p = design_experiment(self.data, "exp1")
        self.assertEqual(p["status"], "proposed")
        self.assertEqual(p["evidence_status"], "proposal_only_no_observation_yet")
        self.assertNotIn("observed_value", p)
    def test_observation_reassesses_competing_models(self):
        p = design_experiment(self.data, "exp2")
        expected = p["predictions"]["x_model"]
        r = submit_observation(p, expected, "instrument log #17", self.ledger)
        self.assertIn("x_model", r["matched_models"])
        self.assertIn("y_model", r["refuted_models_at_observed_point"])
        state = CognitiveStateStore(self.ledger).snapshot()
        self.assertEqual(state["claims"][r["claim_ids"]["x_model"]]["status"], "conditional")
        self.assertEqual(state["claims"][r["claim_ids"]["y_model"]]["status"], "rejected")
    def test_bad_source_rejected(self):
        p = design_experiment(self.data, "exp3")
        with self.assertRaises(RelationReasoningError): submit_observation(p, 1, "", self.ledger)
    def test_cannot_observe_non_plan(self):
        with self.assertRaises(RelationReasoningError): submit_observation({"status":"no_bounded_experiment"}, 1, "source", self.ledger)
    def test_no_bounded_experiment_is_explicit(self):
        d = {"variables":["x"], "models":[{"id":"a","coefficients":{"x":1}}, {"id":"b","coefficients":{"x":2}}], "domains":{"x":{"min":0,"max":0}}}
        self.assertEqual(design_experiment(d,"exp4")["status"], "no_bounded_experiment")
    def test_invalid_observation_value_rejected(self):
        p = design_experiment(self.data, "exp5")
        with self.assertRaises(RelationReasoningError): submit_observation(p, 1.25, "sensor", self.ledger)

if __name__ == "__main__": unittest.main()
