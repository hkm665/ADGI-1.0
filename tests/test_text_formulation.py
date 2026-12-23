import unittest
from adgi.text_formulation import formulate_from_text, TextFormulationError
from adgi.problem_engine import solve_problem

class TextFormulationTests(unittest.TestCase):
    def test_equations_compile_and_solve(self):
        p = formulate_from_text({"problem_id":"two-equations", "domains":{"x":[0,1,2,3,4,5],"y":[0,1,2,3,4,5]}, "text":"x+y=5；x-y=1"})
        r = solve_problem(p)
        self.assertEqual(r["status"], "unique_solution")
        self.assertEqual(r["solutions"], [{"x":3,"y":2}])

    def test_inequality_and_negative_number(self):
        p = formulate_from_text({"domains":{"x":[-2,-1,0,1,2]}, "text":"x >= -1; x < 2"})
        r = solve_problem(p)
        self.assertEqual(r["solutions"], [{"x":-1},{"x":0},{"x":1}])

    def test_unknown_variable_rejected(self):
        with self.assertRaises(TextFormulationError):
            formulate_from_text({"domains":{"x":[1,2]}, "text":"x+y=3"})

    def test_calls_and_attribute_access_rejected(self):
        with self.assertRaises(TextFormulationError):
            formulate_from_text({"domains":{"x":[1,2]}, "text":"__import__('os')==1"})

    def test_missing_domain_not_guessed(self):
        with self.assertRaises(TextFormulationError):
            formulate_from_text({"text":"x=1"})

    def test_chained_comparison_rejected(self):
        with self.assertRaises(TextFormulationError):
            formulate_from_text({"domains":{"x":[1,2,3]}, "text":"1<x<3"})

if __name__ == '__main__': unittest.main()
