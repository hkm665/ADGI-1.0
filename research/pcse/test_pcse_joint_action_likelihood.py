import unittest
from pcse_action_model_uncertainty import _likelihood
from pcse_joint_action_likelihood import compare_with_joint_action_posterior


class JointActionLikelihoodTests(unittest.TestCase):
    def posterior(self, alpha=9.0, beta=1.0, eligible=True):
        return {
            "decision_eligible": eligible,
            "joint_beta_alpha": alpha,
            "joint_beta_beta": beta,
        }

    def test_one_reset_matches_posterior_predictive_mean(self):
        observations = ((0,), (0,))
        actions = ("passive", "reset_zero")
        p = self.posterior(9, 1)
        result = compare_with_joint_action_posterior(
            observations, actions, sensor_count=1, hazard=.1, noise=.1,
            joint_reliability_posterior=p, p_common_mode_fault_reset=0)
        plug_in = _likelihood(
            observations, actions, sensor_count=1, hazard=.1, noise=.1,
            reset_probability=.9, hypothesis="environment")
        self.assertAlmostEqual(
            result["environment_posterior_predictive_likelihood"], plug_in)
        self.assertAlmostEqual(result["posterior_predictive_weight_sum"], 1.0)
        self.assertTrue(result["action_constraint_used"])

    def test_multiple_resets_integrate_shared_parameter_uncertainty(self):
        observations = ((0,), (0,), (1,))
        actions = ("reset_zero", "passive", "reset_zero")
        p = self.posterior(2, 2)
        result = compare_with_joint_action_posterior(
            observations, actions, sensor_count=1, hazard=.2, noise=.1,
            joint_reliability_posterior=p, p_common_mode_fault_reset=.2)
        plug_in = _likelihood(
            observations, actions, sensor_count=1, hazard=.2, noise=.1,
            reset_probability=.5, hypothesis="environment")
        self.assertEqual(result["posterior_predictive_action_patterns"], 4)
        self.assertAlmostEqual(result["posterior_predictive_weight_sum"], 1.0)
        self.assertGreater(result["environment_likelihood_parameter_variance"], 0)
        self.assertNotAlmostEqual(
            result["environment_posterior_predictive_likelihood"], plug_in,
            places=8)

    def test_insufficient_paired_evidence_disables_action_constraint(self):
        observations = ((0,), (1,))
        actions = ("passive", "reset_zero")
        result = compare_with_joint_action_posterior(
            observations, actions, sensor_count=1, hazard=.2, noise=.1,
            joint_reliability_posterior=self.posterior(1, 1, eligible=False),
            p_common_mode_fault_reset=1.0)
        self.assertFalse(result["action_constraint_used"])
        self.assertTrue(result["observationally_equivalent"])
        self.assertEqual(result["absolute_likelihood_gap"], 0)

    def test_too_many_reset_actions_rejected(self):
        observations = tuple((0,) for _ in range(17))
        actions = tuple("reset_zero" for _ in range(17))
        with self.assertRaises(ValueError):
            compare_with_joint_action_posterior(
                observations, actions, sensor_count=1, hazard=.1, noise=.1,
                joint_reliability_posterior=self.posterior(),
                p_common_mode_fault_reset=0)


if __name__ == "__main__":
    unittest.main()
