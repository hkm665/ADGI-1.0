import unittest
from pcse_sensor_identifiability import (
    compare_unanchored_hypotheses, enumerate_trajectories,
    trajectory_probability,
)


class UnanchoredIdentifiabilityTests(unittest.TestCase):
    def test_exact_equivalence_for_all_two_sensor_three_step_trajectories(self):
        for trajectory in enumerate_trajectories(2, 3):
            a = trajectory_probability(
                trajectory, sensor_count=2, hazard=.17, noise=.08,
                hypothesis="environment_switch")
            b = trajectory_probability(
                trajectory, sensor_count=2, hazard=.17, noise=.08,
                hypothesis="common_mode_fault")
            self.assertAlmostEqual(a, b, places=15)

    def test_redundant_sensors_do_not_break_common_mode_equivalence(self):
        for count in (1, 2, 3, 5, 8):
            trajectory = tuple(tuple((t + i) % 2 for i in range(count))
                               for t in range(4))
            result = compare_unanchored_hypotheses(
                trajectory, sensor_count=count, hazard=.23, noise=.04)
            self.assertTrue(result["observationally_equivalent"])
            self.assertEqual(result["likelihood_ratio"], 1.0)
            self.assertEqual(result["decision"], "retain_ambiguous_hypotheses")

    def test_zero_noise_still_does_not_identify_shared_fault_vs_environment(self):
        trajectory = ((0, 0, 0), (1, 1, 1), (1, 1, 1), (0, 0, 0))
        result = compare_unanchored_hypotheses(
            trajectory, sensor_count=3, hazard=.2, noise=0.0)
        self.assertTrue(result["observationally_equivalent"])

    def test_invalid_inputs_rejected(self):
        with self.assertRaises(ValueError):
            trajectory_probability(((0, 1),), sensor_count=3, hazard=.1,
                                    noise=.05, hypothesis="environment_switch")
        with self.assertRaises(ValueError):
            trajectory_probability(((0,),), sensor_count=1, hazard=.1,
                                    noise=.8, hypothesis="environment_switch")


if __name__ == "__main__":
    unittest.main()
