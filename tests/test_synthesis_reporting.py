import unittest

from adgi.dsl import compile_spec
from adgi.synthesis import generate_candidates, generate_candidates_report


def diamond_spec():
    return {
        "problem_id": "diamond-merge",
        "title": "Diamond merge with two valid plans",
        "state_schema": {
            "mode": {"type": "int"},
            "ready": {"type": "bool"},
            "goal": {"type": "bool"},
        },
        "initial_state": {"mode": 0, "ready": False, "goal": False},
        "goal": {"eq": [{"var": "goal"}, True]},
        "search": {"max_depth": 5, "max_nodes": 100, "strategy": "breadth_first"},
        "operators": [
            {"name": "branch_a", "precondition": {"and": [{"eq": [{"var": "mode"}, 0]}, {"eq": [{"var": "ready"}, False]}]},
             "effects": [{"var": "mode", "value": 1}]},
            {"name": "branch_b", "precondition": {"and": [{"eq": [{"var": "mode"}, 0]}, {"eq": [{"var": "ready"}, False]}]},
             "effects": [{"var": "mode", "value": 2}]},
            {"name": "merge_a", "precondition": {"eq": [{"var": "mode"}, 1]},
             "effects": [{"var": "mode", "value": 0}, {"var": "ready", "value": True}]},
            {"name": "merge_b", "precondition": {"eq": [{"var": "mode"}, 2]},
             "effects": [{"var": "mode", "value": 0}, {"var": "ready", "value": True}]},
            {"name": "finish", "precondition": {"eq": [{"var": "ready"}, True]},
             "effects": [{"var": "goal", "value": True}]},
        ],
    }


class SearchReportTests(unittest.TestCase):
    def test_diamond_reports_repeated_state_without_losing_distinct_plans(self):
        problem = compile_spec(diamond_spec())
        report = generate_candidates_report(problem, limit=5)
        self.assertEqual(len(report.candidates), 2)
        self.assertGreaterEqual(report.duplicate_states, 1)
        self.assertEqual(report.status, "FOUND")
        self.assertTrue(report.search_complete)
        self.assertEqual(report.candidate_validity, "PENDING_INDEPENDENT_VERIFICATION")
        self.assertEqual(report.optimality_status, "PROVEN_OPTIMAL_FOR_OBJECTIVE")
        self.assertEqual(report.objective, "steps")
        self.assertEqual(report.optimality_scope, "FIRST_CANDIDATE_ONLY_WITHIN_DECLARED_DEPTH_BOUND")
        self.assertEqual(report.to_dict()["optimality_basis"], "BFS_FIRST_GOAL_MINIMUM_STEPS")

    def test_uniform_cost_has_explicit_cost_optimality_basis(self):
        spec = diamond_spec()
        spec["search"]["strategy"] = "uniform_cost"
        spec["operators"][0]["cost"] = 5
        spec["operators"][1]["cost"] = 1
        problem = compile_spec(spec)
        report = generate_candidates_report(problem, limit=5)
        self.assertEqual(report.objective, "total_cost")
        self.assertEqual(report.optimality_status, "PROVEN_OPTIMAL_FOR_OBJECTIVE")
        self.assertEqual(
            report.to_dict()["optimality_basis"],
            "UCS_FIRST_GOAL_MINIMUM_POSITIVE_TOTAL_COST",
        )

    def test_unproven_or_non_applicable_search_has_no_optimality_basis(self):
        spec = diamond_spec()
        spec["goal"] = {"eq": [{"var": "mode"}, 99]}
        spec["search"]["max_depth"] = 1
        report = generate_candidates_report(compile_spec(spec), limit=5)
        self.assertEqual(report.optimality_status, "NOT_APPLICABLE")
        self.assertIsNone(report.to_dict()["optimality_basis"])

    def test_search_report_rejects_unregistered_or_mismatched_proof_basis(self):
        from dataclasses import replace
        report = generate_candidates_report(compile_spec(diamond_spec()), limit=5)
        with self.assertRaises(ValueError):
            replace(report, optimality_basis=None)
        with self.assertRaises(ValueError):
            replace(report, optimality_basis="UCS_FIRST_GOAL_MINIMUM_POSITIVE_TOTAL_COST")

    def test_candidate_limit_is_explicitly_incomplete(self):
        problem = compile_spec(diamond_spec())
        report = generate_candidates_report(problem, limit=1)
        self.assertEqual(len(report.candidates), 1)
        self.assertEqual(report.status, "CANDIDATE_LIMIT_REACHED")
        self.assertFalse(report.search_complete)
        self.assertEqual(report.termination_reason, "CANDIDATE_LIMIT_REACHED")

    def test_node_budget_after_expansion_is_resource_limit(self):
        spec = diamond_spec()
        spec["search"]["max_nodes"] = 1
        problem = compile_spec(spec)
        report = generate_candidates_report(problem, limit=5)
        self.assertEqual(report.status, "RESOURCE_LIMIT")
        self.assertFalse(report.search_complete)
        self.assertEqual(report.termination_reason, "NODE_BUDGET_EXHAUSTED")
        self.assertGreater(report.frontier_remaining, 0)

    def test_no_solution_within_depth_is_not_global_impossibility(self):
        spec = diamond_spec()
        spec["goal"] = {"eq": [{"var": "goal"}, False]}
        # Initial goal is true for this replacement, so use an unreachable value.
        spec["goal"] = {"eq": [{"var": "mode"}, 99]}
        spec["search"]["max_depth"] = 1
        problem = compile_spec(spec)
        report = generate_candidates_report(problem, limit=5)
        self.assertEqual(report.status, "NO_SOLUTION_WITHIN_BOUNDS")
        self.assertTrue(report.search_complete)
        self.assertEqual(report.termination_reason, "DEPTH_LIMIT_REACHED")
        self.assertEqual(report.optimality_status, "NOT_APPLICABLE")

    def test_legacy_api_remains_list_compatible(self):
        problem = compile_spec(diamond_spec())
        candidates = generate_candidates(problem, limit=2)
        self.assertIsInstance(candidates, list)
        self.assertEqual(len(candidates), 2)

    def test_legacy_api_refuses_to_hide_candidate_truncation(self):
        from adgi.synthesis import IncompleteSearchError
        problem = compile_spec(diamond_spec())
        with self.assertRaises(IncompleteSearchError) as caught:
            generate_candidates(problem, limit=1)
        self.assertEqual(caught.exception.report.status, "CANDIDATE_LIMIT_REACHED")
        self.assertEqual(len(caught.exception.candidates), 1)

    def test_legacy_api_refuses_to_hide_node_budget_exhaustion(self):
        from adgi.synthesis import IncompleteSearchError
        spec = diamond_spec()
        spec["search"]["max_nodes"] = 1
        problem = compile_spec(spec)
        with self.assertRaises(IncompleteSearchError) as caught:
            generate_candidates(problem, limit=5)
        self.assertEqual(caught.exception.report.status, "RESOURCE_LIMIT")
        self.assertFalse(caught.exception.report.search_complete)

    def test_candidate_limit_validation(self):
        problem = compile_spec(diamond_spec())
        for invalid in (0, -1, True, 1.5):
            with self.assertRaises(ValueError):
                generate_candidates_report(problem, limit=invalid)


if __name__ == "__main__":
    unittest.main()
