import unittest
from adgi.representation_validation import evaluate_representations
from adgi.relation_reasoning import RelationReasoningError

class RepresentationValidationTests(unittest.TestCase):
    def setUp(self):
        self.data = {"variables":["x","y"], "holdout_ids":["h1","h2"], "observations":[
            {"id":"t1","state":{"x":0,"y":0},"value":0,"source":"train"},
            {"id":"t2","state":{"x":1,"y":0},"value":1,"source":"train"},
            {"id":"t3","state":{"x":0,"y":1},"value":1,"source":"train"},
            {"id":"t4","state":{"x":2,"y":1},"value":5,"source":"train"},
            {"id":"h1","state":{"x":3,"y":2},"value":11,"source":"holdout"},
            {"id":"h2","state":{"x":4,"y":1},"value":17,"source":"holdout"}]}
    def test_expanded_model_generalizes_to_holdout(self):
        r = evaluate_representations(self.data, 1)
        self.assertEqual(r["status"], "expanded_representation_generalizes")
        model = next(x for x in r["ranked_candidates"] if "x^2" in x["features"] and x["generalization_status"] == "passed_holdout")
        self.assertEqual(model["holdout_match_count"], 2)
    def test_holdout_counterexample_rejects_candidate(self):
        self.data["observations"][-1]["value"] = 999
        r = evaluate_representations(self.data, 1)
        self.assertEqual(r["status"], "no_candidate_generalizes")
    def test_train_and_holdout_are_separated(self):
        r = evaluate_representations(self.data, 1)
        self.assertNotIn("h1", r["training_observation_ids"])
        self.assertIn("h1", r["holdout_observation_ids"])
    def test_unknown_holdout_id_rejected(self):
        self.data["holdout_ids"] = ["missing"]
        with self.assertRaises(RelationReasoningError): evaluate_representations(self.data)
    def test_too_few_training_rows_rejected(self):
        self.data["holdout_ids"] = ["t1","t2","t3","t4","h1"]
        with self.assertRaises(RelationReasoningError): evaluate_representations(self.data)
    def test_underdetermined_training_candidates_skipped(self):
        r = evaluate_representations(self.data, 2)
        self.assertTrue(any(x["reason"] == "training_fit_underdetermined" for x in r["skipped_candidates"]))
    def test_invalid_holdout_type_rejected(self):
        self.data["holdout_ids"] = "h1"
        with self.assertRaises(RelationReasoningError): evaluate_representations(self.data)
    def test_complexity_tiebreak_is_deterministic(self):
        r1 = evaluate_representations(self.data, 1)
        r2 = evaluate_representations(self.data, 1)
        self.assertEqual(r1["ranked_candidates"], r2["ranked_candidates"])

if __name__ == "__main__": unittest.main()
