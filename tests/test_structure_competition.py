import unittest
from adgi.structure_competition import compete_model_structures
from adgi.relation_reasoning import RelationReasoningError


class StructureCompetitionTests(unittest.TestCase):
    def setUp(self):
        self.dataset = {"variables": ["x"], "models": [
            {"id": "m1", "coefficients": {"x": "1"}, "constant": "0"},
            {"id": "m2", "coefficients": {"x": "2"}, "constant": "0"},
        ]}
        self.train = [
            {"id": "t1", "state": {"x": "0"}, "value": "0", "source": "synthetic_train"},
            {"id": "t2", "state": {"x": "1"}, "value": "1", "source": "synthetic_train"},
            {"id": "t3", "state": {"x": "2"}, "value": "4", "source": "synthetic_train"},
            {"id": "t4", "state": {"x": "3"}, "value": "6", "source": "synthetic_train"},
        ]
        self.holdout = [
            {"id": "h1", "state": {"x": "4"}, "value": "8", "source": "synthetic_holdout"},
            {"id": "h2", "state": {"x": "5"}, "value": "10", "source": "synthetic_holdout"},
        ]

    def run_competition(self, holdout=None, **kwargs):
        return compete_model_structures(self.dataset, self.train, holdout or self.holdout,
                                        edit_deltas=["-1", "1"], max_joint_edits=1,
                                        max_candidates=30, max_piecewise_candidates=1000, **kwargs)

    def test_no_prior_mode_generates_candidates_from_training_data(self):
        no_prior = {"variables": ["x"], "models": []}
        train = [
            {"id": "n1", "state": {"x": "0"}, "value": "1", "source": "synthetic_train"},
            {"id": "n2", "state": {"x": "1"}, "value": "3", "source": "synthetic_train"},
            {"id": "n3", "state": {"x": "2"}, "value": "5", "source": "synthetic_train"},
        ]
        validation = [{"id": "v1", "state": {"x": "3"}, "value": "7", "source": "synthetic_validation"}]
        result = compete_model_structures(no_prior, train, validation, include_piecewise=False, max_candidates=20)
        self.assertFalse(result["candidate_generation"]["prior_used"])
        self.assertEqual(result["candidate_generation"]["generation_mode"], "PRIOR_FREE_TRAINING_ENUMERATION")
        self.assertGreater(result["candidate_generation"]["generated_candidate_count"], 0)
        self.assertTrue(any(m["coefficients"]["x"] == "2" and m["constant"] == "1"
                            for m in result["surviving_candidates"]))

    def test_single_survivor_does_not_claim_uniqueness_when_candidate_search_truncated(self):
        no_prior = {"variables": ["x"], "models": []}
        train = [
            {"id": "n1", "state": {"x": "0"}, "value": "2", "source": "train"},
            {"id": "n2", "state": {"x": "1"}, "value": "2", "source": "train"},
            {"id": "n3", "state": {"x": "2"}, "value": "2", "source": "train"},
        ]
        validation = [{"id": "v1", "state": {"x": "3"}, "value": "2", "source": "validation"}]
        result = compete_model_structures(no_prior, train, validation,
                                          include_piecewise=False, max_candidates=1)
        self.assertEqual(result["status"], "one_holdout_survivor_in_incomplete_candidate_set")
        self.assertFalse(result["candidate_generation"]["search_complete"])
        self.assertFalse(result["interpretation"]["unique_structure"])
        self.assertFalse(result["interpretation"]["uniqueness_established"])
        self.assertFalse(result["interpretation"]["candidate_set_complete"])
    def test_no_prior_rejects_zero_candidate_budget(self):
        from adgi.structure_revision import revise_model_structure
        with self.assertRaises(RelationReasoningError):
            revise_model_structure({"variables": ["x"], "models": []},
                                   [{"id": "a", "state": {"x": "0"}, "value": "1", "source": "train"}],
                                   max_candidates=0)

    def test_no_prior_candidates_do_not_depend_on_validation_values(self):
        no_prior = {"variables": ["x"], "models": []}
        train = [
            {"id": "n1", "state": {"x": "0"}, "value": "1", "source": "synthetic_train"},
            {"id": "n2", "state": {"x": "1"}, "value": "3", "source": "synthetic_train"},
            {"id": "n3", "state": {"x": "2"}, "value": "5", "source": "synthetic_train"},
        ]
        valid_a = [{"id": "v1", "state": {"x": "3"}, "value": "7", "source": "synthetic_validation"}]
        valid_b = [{"id": "v1", "state": {"x": "3"}, "value": "999", "source": "synthetic_validation"}]
        a = compete_model_structures(no_prior, train, valid_a, include_piecewise=False, max_candidates=20)
        b = compete_model_structures(no_prior, train, valid_b, include_piecewise=False, max_candidates=20)
        self.assertEqual([x["model"]["id"] for x in a["ranked_competitors"]],
                         [x["model"]["id"] for x in b["ranked_competitors"]])

    def test_piecewise_structure_survives_holdout(self):
        result = self.run_competition()
        self.assertIn(result["status"], {"one_holdout_survivor", "multiple_holdout_survivors"})
        self.assertTrue(any(x["kind"] == "piecewise_affine" for x in result["surviving_candidates"]))

    def test_holdout_is_not_used_for_candidate_generation(self):
        result = self.run_competition()
        self.assertEqual(result["candidate_generation"]["training_observation_ids"], ["t1", "t2", "t3", "t4"])
        self.assertEqual(result["holdout_evaluation"]["holdout_observation_ids"], ["h1", "h2"])

    def test_validation_changes_do_not_reorder_training_candidates(self):
        baseline = self.run_competition()
        perturbed = [
            dict(self.holdout[0], value="999"),
            dict(self.holdout[1], value="-999"),
        ]
        changed = self.run_competition(perturbed)
        baseline_ids = [x["model"]["id"] for x in baseline["ranked_competitors"]]
        changed_ids = [x["model"]["id"] for x in changed["ranked_competitors"]]
        self.assertEqual(baseline_ids, changed_ids)
        self.assertFalse(changed["holdout_evaluation"]["used_to_reorder_candidates"])
        self.assertEqual(changed["holdout_evaluation"]["role"], "VALIDATION_ONLY_NOT_SEALED_TEST")

    def test_holdout_counterexample_rejects_all_if_incompatible(self):
        bad = [{"id": "h1", "state": {"x": "4"}, "value": "999", "source": "synthetic_holdout"}]
        result = self.run_competition(bad)
        self.assertEqual(result["status"], "no_candidate_survives_holdout")

    def test_duplicate_ids_across_splits_rejected(self):
        bad = [dict(self.holdout[0], id="t1")]
        with self.assertRaises(RelationReasoningError):
            self.run_competition(bad)

    def test_empty_holdout_rejected(self):
        with self.assertRaises(RelationReasoningError):
            compete_model_structures(self.dataset, self.train, [], max_joint_edits=1)

    def test_global_truth_never_claimed(self):
        result = self.run_competition()
        self.assertFalse(result["interpretation"]["global_truth_established"])
        self.assertFalse(result["interpretation"]["causality_established"])

    def test_revisions_are_classified(self):
        result = self.run_competition()
        kinds = {x["revision_type"] for x in result["ranked_competitors"]}
        self.assertIn("structure_change", kinds)

    def test_holdout_failure_retained_in_report(self):
        bad = [{"id": "h1", "state": {"x": "4"}, "value": "999", "source": "synthetic_holdout"}]
        result = self.run_competition(bad)
        self.assertTrue(any(x["holdout_mismatch_count"] for x in result["ranked_competitors"]))

    def test_multiple_candidates_are_not_called_unique_truth(self):
        result = self.run_competition()
        self.assertFalse(result["interpretation"]["global_truth_established"])

    def test_source_required(self):
        bad = [dict(self.holdout[0], source="")]
        with self.assertRaises(RelationReasoningError):
            self.run_competition(bad)


if __name__ == "__main__":
    unittest.main()
