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
                                        max_candidates=30, max_piecewise_candidates=100, **kwargs)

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
