import unittest
from pcse_action_identifiability import compare_action_conditioned_hypotheses


class ActionIdentifiabilityTests(unittest.TestCase):
    def test_passive_actions_preserve_observation_only_equivalence(self):
        observations = ((0, 0), (1, 1), (1, 0), (0, 0))
        result = compare_action_conditioned_hypotheses(
            observations, ("passive",) * 4, sensor_count=2,
            hazard=.2, noise=.05)
        self.assertTrue(result["observationally_equivalent"])
        self.assertAlmostEqual(result["absolute_likelihood_gap"], 0.0, places=15)

    def test_confirmed_reset_breaks_symmetry_for_reset_inconsistent_trace(self):
        observations = ((0, 0), (1, 1), (0, 0), (0, 0))
        actions = ("passive", "passive", "confirmed_reset_zero", "passive")
        result = compare_action_conditioned_hypotheses(
            observations, actions, sensor_count=2, hazard=.2, noise=.05)
        self.assertTrue(result["independent_action_constraint_present"])
        self.assertFalse(result["observationally_equivalent"])
        self.assertEqual(result["decision"], "action_constraint_breaks_symmetry")

    def test_unconfirmed_reset_does_not_count_as_intervention(self):
        observations = ((0, 0), (1, 1), (1, 0), (0, 0))
        actions = ("passive", "passive", "confirmed_reset_zero", "passive")
        result = compare_action_conditioned_hypotheses(
            observations, actions, sensor_count=2, hazard=.2, noise=.05,
            execution_confirmed=False)
        self.assertTrue(result["observationally_equivalent"])
        self.assertFalse(result["independent_action_constraint_present"])

    def test_reset_aligned_trace_can_remain_ambiguous(self):
        # This concrete finite trace has exactly equal likelihood under both
        # hypotheses despite a confirmed reset; action evidence is not a
        # guarantee that every individual trajectory becomes identifiable.
        observations = ((0, 0), (0, 1), (0, 1))
        actions = ("passive", "confirmed_reset_zero", "passive")
        result = compare_action_conditioned_hypotheses(
            observations, actions, sensor_count=2, hazard=.2, noise=.05)
        self.assertTrue(result["observationally_equivalent"])
        self.assertAlmostEqual(result["absolute_likelihood_gap"], 0.0, places=15)
        self.assertEqual(result["decision"], "retain_ambiguous_hypotheses")

    def test_invalid_inputs_rejected(self):
        with self.assertRaises(ValueError):
            compare_action_conditioned_hypotheses(
                ((0, 1),), ("passive", "passive"), sensor_count=2,
                hazard=.2, noise=.05)


if __name__ == "__main__":
    unittest.main()
