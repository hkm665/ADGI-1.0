import unittest
from adgi.demo import build_jug_problem
from adgi.executor import execute_plan
from adgi.models import Plan, State
from adgi.planner import NoPlanError, generate_plan
from adgi.verifier import verify_plan


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.problem = build_jug_problem()

    def test_end_to_end_plan_is_found_and_verified(self):
        plan = generate_plan(self.problem)
        final_state = execute_plan(self.problem, plan)
        result = verify_plan(self.problem, plan)
        self.assertEqual(final_state.values[1], 4)
        self.assertTrue(result.valid)
        self.assertEqual(result.status, "validated")

    def test_verifier_rejects_unknown_operator(self):
        plan = Plan(self.problem.problem_id, ("not_a_real_operator",),
                    (self.problem.initial,), 0)
        result = verify_plan(self.problem, plan)
        self.assertFalse(result.valid)
        self.assertEqual(result.status, "rejected")

    def test_verifier_rejects_plan_that_does_not_reach_goal(self):
        plan = Plan(self.problem.problem_id, ("fill_a",),
                    (self.problem.initial, State((3, 0))), 0)
        result = verify_plan(self.problem, plan)
        self.assertFalse(result.valid)

    def test_depth_limit_does_not_claim_impossibility(self):
        from dataclasses import replace
        shallow = replace(self.problem, max_depth=1)
        with self.assertRaises(NoPlanError):
            generate_plan(shallow)


if __name__ == "__main__":
    unittest.main()
