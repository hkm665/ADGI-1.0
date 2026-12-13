import unittest
from adgi.model_misspecification import diagnose_and_expand
from adgi.relation_reasoning import RelationReasoningError


class ModelMisspecificationTests(unittest.TestCase):
    def setUp(self):
        self.dataset = {"variables": ["x"], "models": [
            {"id": "base", "coefficients": {"x": "2"}, "constant": "0"}]}
        self.train = [
            {"id": f"t{i}", "state": {"x": str(i), "z": str(i % 3)},
             "value": str(2*i + 3*(i % 3)), "source": "synthetic_train"}
            for i in range(6)]
        self.holdout = [
            {"id": f"h{i}", "state": {"x": str(i), "z": str(i % 3)},
             "value": str(2*i + 3*(i % 3)), "source": "synthetic_holdout"}
            for i in range(6, 9)]

    def test_detects_residual_association_and_expands_feature(self):
        r = diagnose_and_expand(self.dataset, self.train, self.holdout, ["3", "-3"], 20)
        self.assertEqual(r["feature_expansion"]["added_candidate_variables"], ["z"])
        self.assertEqual(r["feature_expansion"]["expanded_survivor_count"], 1)
        m = r["feature_expansion"]["expanded_survivors"][0]
        self.assertEqual(m["coefficients"]["z"], "3")

    def test_keeps_unknown_when_delta_grid_misses_true_value(self):
        r = diagnose_and_expand(self.dataset, self.train, self.holdout, ["1", "-1"], 20)
        self.assertEqual(r["feature_expansion"]["expanded_survivor_count"], 0)

    def test_requires_extra_observed_feature(self):
        clean = [{"id": "a", "state": {"x": "1"}, "value": "2", "source": "s"}]
        with self.assertRaises(RelationReasoningError):
            diagnose_and_expand(self.dataset, clean, clean)

    def test_requires_complete_feature_states(self):
        bad = [dict(self.train[0], state={"x": "0"})]
        with self.assertRaises(RelationReasoningError):
            diagnose_and_expand(self.dataset, bad, self.holdout)

    def test_validation_only_feature_cannot_enter_candidate_generation(self):
        validation_only = [
            dict(self.holdout[0], state={"x": "6", "z": "0", "w": "99"}),
        ]
        with self.assertRaisesRegex(RelationReasoningError, "validation-only features"):
            diagnose_and_expand(self.dataset, self.train, validation_only, ["3"], 20)

    def test_feature_search_is_explicitly_training_only(self):
        r = diagnose_and_expand(self.dataset, self.train, self.holdout, ["3"], 20)
        self.assertEqual(r["feature_expansion"]["candidate_feature_source"], "TRAIN_ONLY")
        self.assertEqual(r["feature_expansion"]["validation_used_for"], "candidate_evaluation_only")

    def test_requires_seed_model_instead_of_raising_index_error(self):
        empty = {"variables": ["x"], "models": []}
        with self.assertRaisesRegex(RelationReasoningError, "at least one seed model"):
            diagnose_and_expand(empty, self.train, self.holdout)

    def test_empty_delta_grid_is_not_silently_replaced(self):
        with self.assertRaises(RelationReasoningError):
            diagnose_and_expand(self.dataset, self.train, self.holdout, [], 20)

    def test_does_not_claim_causality(self):
        r = diagnose_and_expand(self.dataset, self.train, self.holdout, ["3"], 20)
        self.assertIn("does not establish causality", r["diagnostics"]["interpretation"])


if __name__ == "__main__":
    unittest.main()
