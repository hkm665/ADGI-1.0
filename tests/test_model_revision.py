import unittest
from adgi.model_revision import revise_model_set, record_revision_in_ledger
from adgi.cognition import CognitiveStateStore
from adgi.relation_reasoning import RelationReasoningError

class ModelRevisionTests(unittest.TestCase):
    def setUp(self):
        self.dataset = {"variables":["x","y"], "models":[
            {"id":"wrong_x", "coefficients":{"x":1}},
            {"id":"wrong_y", "coefficients":{"y":1}}]}
        self.obs = [{"id":"o1", "state":{"x":2,"y":0}, "value":4, "source":"external measurement A"},
                    {"id":"o2", "state":{"x":1,"y":1}, "value":2, "source":"external measurement B"}]
    def test_revision_finds_bounded_corrected_candidate(self):
        r = revise_model_set(self.dataset, self.obs)
        self.assertIn(r["status"], {"single_equivalence_class", "multiple_competing_classes"})
        models = [g["canonical_model"] for g in r["consistent_equivalence_classes"]]
        self.assertTrue(any(m["coefficients"]["x"] == "2" and m["coefficients"]["y"] == "0" for m in models))
    def test_rejects_candidates_against_all_observations(self):
        r = revise_model_set(self.dataset, self.obs)
        self.assertGreater(r["rejected_candidate_count"], 0)
        for candidate in r["rejected_candidates"]:
            self.assertTrue(candidate["mismatches"])
    def test_identical_models_merge_only_exactly(self):
        d = {"variables":["x"], "models":[{"id":"a","coefficients":{"x":1}}, {"id":"b","coefficients":{"x":1}}]}
        o = [{"id":"o","state":{"x":3},"value":3,"source":"meter"}]
        r = revise_model_set(d,o,edit_steps=[] if False else [1],max_candidates=5)
        group = next(g for g in r["consistent_equivalence_classes"] if g["canonical_model"]["coefficients"]["x"] == "1")
        self.assertEqual(set(group["equivalent_model_ids"]), {"a","b"})
    def test_missing_source_rejected(self):
        with self.assertRaises(RelationReasoningError): revise_model_set(self.dataset,[{"state":{"x":1,"y":1},"value":2}])
    def test_unknown_variable_rejected(self):
        with self.assertRaises(RelationReasoningError): revise_model_set(self.dataset,[{"id":"o","state":{"x":1,"z":1},"value":2,"source":"s"}])
    def test_revision_can_be_recorded_as_candidate_claims(self):
        result = revise_model_set(self.dataset, self.obs)
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as tmp:
            ledger = Path(tmp) / "ledger.json"
            recorded = record_revision_in_ledger(result, ledger)
            self.assertEqual(recorded["status"], "candidate_claims_recorded_not_validated")
            state = CognitiveStateStore(ledger).snapshot()
            self.assertEqual(len(state["evidence"]), 2)
            self.assertTrue(all(c["status"] == "candidate" for c in state["claims"].values()))

    def test_invalid_candidate_limit_rejected(self):
        with self.assertRaises(RelationReasoningError): revise_model_set(self.dataset,self.obs,max_candidates=1)

if __name__ == "__main__": unittest.main()
