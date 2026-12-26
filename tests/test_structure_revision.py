import unittest
from adgi.structure_revision import revise_model_structure
from adgi.relation_reasoning import RelationReasoningError


class StructureRevisionTests(unittest.TestCase):
    def test_joint_parameter_edit_finds_candidate(self):
        dataset = {"variables": ["x"], "models": [
            {"id": "seed", "coefficients": {"x": 1}, "constant": 1}]}
        observations = [
            {"id": "a", "state": {"x": 0}, "value": 3, "source": "measurement-a"},
            {"id": "b", "state": {"x": 2}, "value": 7, "source": "measurement-b"}]
        result = revise_model_structure(dataset, observations, edit_deltas=[1, 2],
                                        max_joint_edits=2, include_piecewise=False)
        matches = [x["model"] for x in result["consistent_candidates_ranked"]]
        self.assertTrue(any(m["kind"] == "affine" and m["coefficients"]["x"] == "2"
                            and m["constant"] == "3" for m in matches))

    def test_piecewise_candidate_finds_threshold_structure(self):
        dataset = {"variables": ["x"], "models": [
            {"id": "base", "coefficients": {"x": 1}, "constant": 0}]}
        observations = [
            {"id": "a", "state": {"x": 0}, "value": 0, "source": "meter-a"},
            {"id": "b", "state": {"x": 1}, "value": 1, "source": "meter-b"},
            {"id": "c", "state": {"x": 2}, "value": 4, "source": "meter-c"},
            {"id": "d", "state": {"x": 3}, "value": 6, "source": "meter-d"}]
        result = revise_model_structure(dataset, observations, edit_deltas=[1],
                                        max_joint_edits=1, max_candidates=30,
                                        max_piecewise_candidates=100)
        candidates = [x["model"] for x in result["consistent_candidates_ranked"]]
        self.assertTrue(any(m["kind"] == "piecewise_affine" and m["threshold"] == "3/2"
                            and m["lower"]["coefficients"]["x"] == "1"
                            and m["upper"]["coefficients"]["x"] == "2" for m in candidates))

    def test_exact_fraction_predictions(self):
        dataset = {"variables": ["x"], "models": [
            {"id": "seed", "coefficients": {"x": "1/2"}, "constant": "1/3"}]}
        observations = [{"id": "a", "state": {"x": "2/3"},
                         "value": "2/3", "source": "exact-source"}]
        result = revise_model_structure(dataset, observations, include_piecewise=False)
        self.assertEqual(result["consistent_candidate_count"], 1)

    def test_unknown_variable_rejected(self):
        dataset = {"variables": ["x"], "models": [
            {"id": "seed", "coefficients": {"x": 1}}]}
        observations = [{"id": "a", "state": {"z": 1}, "value": 1, "source": "s"}]
        with self.assertRaises(RelationReasoningError):
            revise_model_structure(dataset, observations)

    def test_prior_free_affine_candidate_cap_is_reported(self):
        dataset = {"variables": ["x"], "models": []}
        observations = [
            {"id": "a", "state": {"x": 0}, "value": 2, "source": "train"},
            {"id": "b", "state": {"x": 1}, "value": 2, "source": "train"},
            {"id": "c", "state": {"x": 2}, "value": 2, "source": "train"},
        ]
        result = revise_model_structure(dataset, observations, max_candidates=1,
                                        prior_free_max_features=1, include_piecewise=False)
        self.assertFalse(result["search_complete"])
        self.assertIn("PRIOR_FREE_AFFINE_CANDIDATE_CAP", result["search_truncation_reasons"])
        self.assertEqual(result["search_space"]["prior_free_search"]["subsets_tested"], 1)

    def test_piecewise_candidate_cap_is_reported(self):
        dataset = {"variables": ["x"], "models": [
            {"id": "seed", "coefficients": {"x": 1}, "constant": 0}]}
        observations = [
            {"id": "a", "state": {"x": 0}, "value": 0, "source": "train"},
            {"id": "b", "state": {"x": 1}, "value": 1, "source": "train"},
            {"id": "c", "state": {"x": 2}, "value": 4, "source": "train"},
            {"id": "d", "state": {"x": 3}, "value": 6, "source": "train"},
        ]
        result = revise_model_structure(dataset, observations, edit_deltas=[1, 2],
                                        max_joint_edits=1, max_candidates=20,
                                        max_piecewise_candidates=1)
        self.assertEqual(result["search_space"]["piecewise_search_status"], "TRUNCATED")
        self.assertFalse(result["search_complete"])
        self.assertIn("PIECEWISE_CANDIDATE_CAP", result["search_truncation_reasons"])
    def test_candidate_caps_and_edit_bounds_rejected(self):
        dataset = {"variables": ["x"], "models": [
            {"id": "seed", "coefficients": {"x": 1}}]}
        observations = [{"id": "a", "state": {"x": 1}, "value": 1, "source": "s"}]
        with self.assertRaises(RelationReasoningError):
            revise_model_structure(dataset, observations, max_joint_edits=5)
        with self.assertRaises(RelationReasoningError):
            revise_model_structure(dataset, observations, max_candidates=0)


if __name__ == "__main__":
    unittest.main()
