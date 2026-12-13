import unittest
from adgi.model_diagnostics import analyze_competitors
from adgi.relation_reasoning import RelationReasoningError

class ModelDiagnosticsTests(unittest.TestCase):
    def setUp(self):
        self.models = [
            {"id":"m_simple", "kind":"affine", "coefficients":{"x":"1","z":"0"}, "constant":"0"},
            {"id":"m_complex", "kind":"affine", "coefficients":{"x":"1","z":"1"}, "constant":"0"},
            {"id":"m_offset", "kind":"affine", "coefficients":{"x":"1","z":"0"}, "constant":"2"},
        ]

    def test_complexity_is_transparent_and_does_not_select_truth(self):
        result = analyze_competitors(self.models)
        self.assertEqual(result["complexity_ranking"][0]["model_id"], "m_simple")
        self.assertEqual(result["truth_selection"], "not_performed")
        self.assertIn("not a universal measure", result["limitations"][0])

    def test_selects_largest_prediction_spread_probe(self):
        result = analyze_competitors(self.models, [{"x":"0","z":"0"},{"x":"1","z":"5"}])
        self.assertEqual(result["most_distinguishing_probe"]["probe_index"], 1)
        self.assertEqual(result["most_distinguishing_probe"]["prediction_spread"], "5")

    def test_equivalence_is_limited_to_supplied_probes(self):
        models = [self.models[0], {"id":"same_here", "kind":"affine", "coefficients":{"x":"1","z":"9"}, "constant":"0"}]
        result = analyze_competitors(models, [{"x":"2","z":"0"}])
        self.assertEqual(result["equivalence_groups"][0]["model_ids"], ["m_simple", "same_here"])
        self.assertEqual(result["equivalence_scope"], "finite supplied probe states; absence of a group does not prove global non-equivalence")

    def test_rejects_duplicate_ids(self):
        with self.assertRaises(RelationReasoningError):
            analyze_competitors([self.models[0], self.models[0]])

    def test_rejects_missing_probe_variable(self):
        with self.assertRaises(RelationReasoningError):
            analyze_competitors(self.models, [{"x":"1"}])

if __name__ == '__main__': unittest.main()
