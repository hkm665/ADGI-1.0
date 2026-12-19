import unittest
from pcse_action_model_uncertainty import compare_uncertain_action_constraints


class UncertainActionConstraintTests(unittest.TestCase):
    def _run(self, **kwargs):
        defaults = dict(
            observations=((0, 0), (1, 1), (0, 0), (0, 0)),
            actions=("passive", "passive", "reset_zero", "passive"),
            sensor_count=2, hazard=.2, noise=.05,
            p_execution_success=1.0, p_dynamics_validity=1.0,
            p_common_mode_fault_reset=0.0,
        )
        defaults.update(kwargs)
        return compare_uncertain_action_constraints(**defaults)

    def test_certain_execution_and_valid_dynamics_can_separate(self):
        result = self._run()
        self.assertEqual(result["effective_environment_reset_probability"], 1.0)
        self.assertFalse(result["observationally_equivalent"])

    def test_zero_execution_or_invalid_dynamics_removes_constraint(self):
        for kwargs in (
            {"p_execution_success": 0.0},
            {"p_dynamics_validity": 0.0},
        ):
            result = self._run(**kwargs)
            self.assertTrue(result["observationally_equivalent"])

    def test_untrusted_execution_or_dynamics_evidence_is_quarantined(self):
        self.assertTrue(self._run(execution_evidence_trusted=False)["observationally_equivalent"])
        self.assertTrue(self._run(dynamics_evidence_trusted=False)["observationally_equivalent"])

    def test_uncertain_probabilities_soften_the_constraint(self):
        certain = self._run()
        uncertain = self._run(p_execution_success=.6, p_dynamics_validity=.7)
        self.assertAlmostEqual(uncertain["effective_environment_reset_probability"], .42)
        self.assertGreater(uncertain["absolute_likelihood_gap"], 0.0)
        self.assertLess(
            uncertain["absolute_likelihood_gap"], certain["absolute_likelihood_gap"])

    def test_action_coupled_sensor_fault_restores_symmetry_when_matched(self):
        result = self._run(p_common_mode_fault_reset=1.0)
        self.assertTrue(result["observationally_equivalent"])
        self.assertEqual(result["absolute_likelihood_gap"], 0.0)

    def test_partial_fault_action_coupling_reduces_separation(self):
        independent = self._run(p_common_mode_fault_reset=0.0)
        coupled = self._run(p_common_mode_fault_reset=.5)
        self.assertGreater(independent["absolute_likelihood_gap"],
                           coupled["absolute_likelihood_gap"])

    def test_invalid_probabilities_rejected(self):
        with self.assertRaises(ValueError):
            self._run(p_execution_success=1.1)


if __name__ == "__main__":
    unittest.main()
