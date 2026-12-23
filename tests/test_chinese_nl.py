import unittest
from adgi.chinese_nl import formulate_chinese_problem, ChineseUnderstandingError
from adgi.problem_engine import solve_problem

class ChineseNaturalLanguageTests(unittest.TestCase):
    def test_chinese_equations_solve(self):
        spec=formulate_chinese_problem({"domains":{"x":list(range(7)),"y":list(range(7))},"text":"求两个整数x和y，使得x加y等于5，并且x减y等于1"})
        result=solve_problem(spec)
        self.assertEqual(result["status"],"unique_solution")
        self.assertEqual(result["solutions"],[{"x":3,"y":2}])
        self.assertEqual(spec["understanding"]["status"],"parsed_within_bounded_grammar")

    def test_chinese_variable_names_and_range(self):
        spec=formulate_chinese_problem({"domains":{"甲":list(range(6)),"乙":list(range(6))},"text":"甲的取值范围是零到五；甲加乙等于五；甲大于乙"})
        result=solve_problem(spec)
        self.assertEqual(result["solutions"],[{"甲":3,"乙":2},{"甲":4,"乙":1},{"甲":5,"乙":0}])

    def test_chinese_comparison_variants(self):
        spec=formulate_chinese_problem({"domains":{"x":[0,1,2,3]},"text":"x不小于一；x小于三"})
        self.assertEqual(solve_problem(spec)["solutions"],[{"x":1},{"x":2}])

    def test_chinese_named_sum_and_square(self):
        spec=formulate_chinese_problem({"domains":{"x":[0,1,2,3],"y":[0,1,2,3]},"text":"x和y的和等于五；x的平方等于四"})
        result=solve_problem(spec)
        self.assertEqual(result["solutions"],[{"x":2,"y":3}])

    def test_chinese_numeral_inside_arithmetic_expression(self):
        spec=formulate_chinese_problem({"domains":{"x":[0,1,2,3,4]},"text":"x加二等于五"})
        self.assertEqual(solve_problem(spec)["solutions"],[{"x":3}])

    def test_missing_domain_not_guessed(self):
        with self.assertRaises(ChineseUnderstandingError):
            formulate_chinese_problem({"text":"x加y等于十"})

    def test_unknown_variable_rejected(self):
        with self.assertRaises(ChineseUnderstandingError):
            formulate_chinese_problem({"domains":{"x":[1,2]},"text":"x加y等于三"})

    def test_unsupported_free_text_rejected_not_guessed(self):
        with self.assertRaises(ChineseUnderstandingError):
            formulate_chinese_problem({"domains":{"x":[1,2]},"text":"我希望结果尽可能合理"})

if __name__ == '__main__': unittest.main()
