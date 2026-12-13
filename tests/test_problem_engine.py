import unittest
from adgi.problem_engine import formulate_problem, solve_problem, ProblemFormulationError

class ProblemEngineTests(unittest.TestCase):
    def test_unique_solution_and_replay(self):
        r = solve_problem({"problem_id":"sum","variables":{"x":[1,2,3],"y":[1,2,3]},
                           "constraints":[{"eq":[{"add":[{"var":"x"},{"var":"y"}]},4]},
                                          {"gt":[{"var":"x"},{"var":"y"}]}]})
        self.assertEqual(r["status"], "unique_solution")
        self.assertEqual(r["solutions"], [{"x":3,"y":1}])
        self.assertTrue(r["verified"])
        self.assertTrue(r["proof_trace"]["search_space_exhausted"])

    def test_ambiguity_is_preserved(self):
        r = solve_problem({"problem_id":"amb","variables":{"x":[1,2,3]},
                           "constraints":[{"gt":[{"var":"x"},1]}]})
        self.assertEqual(r["status"], "ambiguous_multiple_solutions")
        self.assertEqual(r["solution_count"], 2)

    def test_unsatisfiable(self):
        r = solve_problem({"problem_id":"none","variables":{"x":[1,2]},
                           "constraints":[{"gt":[{"var":"x"},9]}]})
        self.assertEqual(r["status"], "unsatisfiable")

    def test_resource_limit_is_unknown_not_unsat(self):
        r = solve_problem({"problem_id":"large","variables":{"x":list(range(20)),"y":list(range(20))},
                           "constraints":[{"eq":[{"var":"x"},{"var":"y"}]}], "max_assignments":100})
        self.assertEqual(r["status"], "unknown_resource_limit")

    def test_rejects_unknown_variable(self):
        with self.assertRaises(ProblemFormulationError):
            formulate_problem({"problem_id":"bad","variables":{"x":[1]},"constraints":[{"eq":[{"var":"z"},1]}]})

    def test_rejects_executable_or_unknown_operator(self):
        with self.assertRaises(ProblemFormulationError):
            formulate_problem({"problem_id":"bad","variables":{"x":[1]},"constraints":[{"eval":"__import__('os')"}]})

    def test_all_different(self):
        r = solve_problem({"problem_id":"permutation","variables":{"a":[1,2],"b":[1,2]},
                           "constraints":[{"all_different":[{"var":"a"},{"var":"b"}]}]})
        self.assertEqual(r["solution_count"], 2)

if __name__ == '__main__': unittest.main()
