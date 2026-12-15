import unittest
from pathlib import Path
from adgi.system_validation import run_validation_suite


class IntegratedSystemValidationTests(unittest.TestCase):
    def test_release_matrix_covers_distinct_problem_families(self):
        root = Path(__file__).resolve().parents[1]
        result = run_validation_suite(root)
        self.assertEqual(result["status"], "passed", result["cases"])
        self.assertEqual(result["failed_count"], 0)
        self.assertGreaterEqual(result["case_count"], 9)
        names = {case["case"] for case in result["cases"]}
        self.assertIn("finite_state_planning_numeric", names)
        self.assertIn("finite_state_planning_boolean", names)
        self.assertIn("composite_representation_discovery", names)
        self.assertIn("cognitive_state_dependency_invalidation", names)
        self.assertIn("closed_loop_autonomous_discovery_mission", names)


if __name__ == "__main__":
    unittest.main()
