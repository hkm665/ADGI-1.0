import json
import unittest
from pathlib import Path
from dataclasses import replace
from adgi.dsl import compile_spec, DSLValidationError, load_problem
from adgi.planner import generate_plan
from adgi.synthesis import generate_candidates_report
from adgi.verifier import verify_plan


class CostOptimizationTests(unittest.TestCase):
    def setUp(self):
        self.spec = json.loads(Path('examples/cost_optimization.json').read_text(encoding='utf-8'))

    def test_uniform_cost_prefers_lower_total_cost_over_fewer_steps(self):
        problem = compile_spec(self.spec)
        plan = generate_plan(problem)
        self.assertEqual(plan.operator_names, ('cheap_step_1', 'cheap_step_2'))
        self.assertEqual(plan.steps, 2)
        self.assertEqual(plan.total_cost, 2.0)
        self.assertTrue(verify_plan(problem, plan).valid)

    def test_breadth_first_prefers_fewer_steps(self):
        spec = json.loads(json.dumps(self.spec))
        spec['search']['strategy'] = 'breadth_first'
        problem = compile_spec(spec)
        plan = generate_plan(problem)
        self.assertEqual(plan.operator_names, ('expensive_jump',))
        self.assertEqual(plan.total_cost, 10.0)
        self.assertTrue(verify_plan(problem, plan).valid)

    def test_candidate_synthesis_returns_cost_ordered_solution(self):
        problem = compile_spec(self.spec)
        report = generate_candidates_report(problem, limit=2)
        candidates = list(report.candidates)
        self.assertEqual(candidates[0].total_cost, 2.0)
        self.assertEqual(report.objective, "total_cost")
        self.assertEqual(report.optimality_status, "PROVEN_OPTIMAL_FOR_OBJECTIVE")
        self.assertEqual(report.optimality_scope, "FIRST_CANDIDATE_ONLY_WITHIN_DECLARED_DEPTH_BOUND")
        self.assertTrue(report.to_dict()["optimality_proven_for_objective"])
        self.assertEqual(report.to_dict()["optimality_basis"], "UCS_FIRST_GOAL_MINIMUM_POSITIVE_TOTAL_COST")
        self.assertTrue(all(verify_plan(problem, item).valid for item in candidates))

    def test_verifier_rejects_forged_total_cost(self):
        problem = compile_spec(self.spec)
        plan = generate_plan(problem)
        forged = replace(plan, total_cost=0.01)
        result = verify_plan(problem, forged)
        self.assertFalse(result.valid)
        self.assertIn('cost', result.reason)

    def test_invalid_cost_rejected(self):
        for bad in (0, -1, float('inf'), 'cheap'):
            spec = json.loads(json.dumps(self.spec))
            spec['operators'][0]['cost'] = bad
            with self.assertRaises(DSLValidationError):
                compile_spec(spec)

    def test_default_cost_is_one(self):
        spec = json.loads(json.dumps(self.spec))
        for op in spec['operators']:
            op.pop('cost', None)
        problem = compile_spec(spec)
        self.assertTrue(all(op.cost == 1.0 for op in problem.operators))


if __name__ == '__main__':
    unittest.main()
