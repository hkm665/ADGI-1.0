import unittest
from adgi.representation_reconstruction import reconstruct_representation
from adgi.relation_reasoning import RelationReasoningError


class RepresentationReconstructionTests(unittest.TestCase):
    def setUp(self):
        self.data = {
            "variables": ["x", "y"],
            "observations": [
                {"id": "a", "state": {"x": 0, "y": 1}, "value": 1, "source": "s1"},
                {"id": "b", "state": {"x": 1, "y": 1}, "value": 2, "source": "s1"},
                {"id": "c", "state": {"x": 2, "y": 1}, "value": 5, "source": "s2"},
                {"id": "d", "state": {"x": 3, "y": 1}, "value": 10, "source": "s2"},
            ]}

    def test_detects_baseline_representation_failure(self):
        result = reconstruct_representation(self.data, max_added_features=0)
        self.assertFalse(result["baseline_consistent"])
        self.assertEqual(result["status"], "no_candidate_representation")

    def test_square_expansion_finds_consistent_representation(self):
        result = reconstruct_representation(self.data, max_added_features=1)
        self.assertTrue(result["baseline_consistent"] is False)
        models = result["ranked_representations"]
        square = [m for m in models if "x^2" in m["feature_coefficients"]]
        self.assertTrue(square)
        self.assertEqual(square[0]["feature_coefficients"]["x^2"], "1")
        self.assertEqual(square[0]["feature_coefficients"]["x"], "0")

    def test_baseline_sufficient_when_linear(self):
        data = {"variables": ["x"], "observations": [
            {"id": "a", "state": {"x": 0}, "value": 2, "source": "s"},
            {"id": "b", "state": {"x": 1}, "value": 5, "source": "s"},
            {"id": "c", "state": {"x": 2}, "value": 8, "source": "s"}]}
        result = reconstruct_representation(data, max_added_features=1)
        self.assertTrue(result["baseline_consistent"])
        self.assertEqual(result["status"], "representation_expansion_found")

    def test_interaction_feature_can_be_generated(self):
        data = {"variables": ["x", "y"], "observations": [
            {"id": "a", "state": {"x": 0, "y": 0}, "value": 0, "source": "s"},
            {"id": "b", "state": {"x": 1, "y": 1}, "value": 1, "source": "s"},
            {"id": "c", "state": {"x": 2, "y": 2}, "value": 4, "source": "s"},
            {"id": "d", "state": {"x": 3, "y": 3}, "value": 9, "source": "s"}]}
        result = reconstruct_representation(data, max_added_features=1)
        self.assertTrue(any("x*y" in x["feature_coefficients"] for x in result["ranked_representations"]))

    def test_underdetermined_fit_is_flagged(self):
        data = {"variables": ["x", "y"], "observations": [
            {"id": "a", "state": {"x": 1, "y": 1}, "value": 2, "source": "s"},
            {"id": "b", "state": {"x": 2, "y": 2}, "value": 4, "source": "s"}]}
        result = reconstruct_representation(data, max_added_features=0)
        self.assertTrue(any(x["identifiability"] == "underdetermined" for x in result["ranked_representations"]))

    def test_invalid_variables_rejected(self):
        data = dict(self.data)
        data["variables"] = ["x", "x"]
        with self.assertRaises(RelationReasoningError):
            reconstruct_representation(data)

    def test_unknown_state_key_rejected(self):
        data = dict(self.data)
        data["observations"] = [dict(self.data["observations"][0], state={"x": 1, "z": 2})] + self.data["observations"][1:]
        with self.assertRaises(RelationReasoningError):
            reconstruct_representation(data)

    def test_search_bounds_rejected(self):
        with self.assertRaises(RelationReasoningError):
            reconstruct_representation(self.data, max_added_features=4)
        with self.assertRaises(RelationReasoningError):
            reconstruct_representation(self.data, max_candidates=0)


if __name__ == "__main__":
    unittest.main()
