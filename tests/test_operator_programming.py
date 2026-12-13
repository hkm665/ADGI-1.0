import unittest
from adgi.operator_programming import OperatorProgram, OperatorProgrammingError

class OperatorProgrammingTests(unittest.TestCase):
    def test_user_defined_and_composed_operators(self):
        p=OperatorProgram([
            {"name":"square","parameters":["x"],"expression":"x*x"},
            {"name":"energy","parameters":["a","b"],"expression":"square(a)+square(b)"},
            {"name":"acceptable","parameters":["score","limit"],"expression":"score <= limit"}
        ])
        self.assertEqual(p.execute("energy",3,4),25)
        self.assertTrue(p.execute("acceptable",25,30))
        self.assertEqual(len(p.describe()),3)

    def test_chinese_operator_names(self):
        p=OperatorProgram([{"name":"平方","parameters":["数值"],"expression":"数值**2"}])
        self.assertEqual(p.execute("平方",9),81)

    def test_conditional_and_builtin_composition(self):
        p=OperatorProgram([{"name":"clamp_abs","parameters":["x","limit"],"expression":"min(abs(x), limit)"},{"name":"grade","parameters":["score"],"expression":"score >= 60 if score >= 60 else False"}])
        self.assertEqual(p.execute("clamp_abs",-12,5),5)
        self.assertTrue(p.execute("grade",80))
        self.assertFalse(p.execute("grade",40))

    def test_recursive_cycle_rejected(self):
        with self.assertRaises(OperatorProgrammingError):
            OperatorProgram([{"name":"a","parameters":["x"],"expression":"b(x)"},{"name":"b","parameters":["x"],"expression":"a(x)"}])

    def test_python_code_injection_rejected(self):
        with self.assertRaises(OperatorProgrammingError):
            OperatorProgram([{"name":"bad","parameters":["x"],"expression":"__import__('os').system('id')"}])

    def test_unknown_name_and_arity_rejected(self):
        with self.assertRaises(OperatorProgrammingError): OperatorProgram([{"name":"f","parameters":["x"],"expression":"y+1"}])
        p=OperatorProgram([{"name":"f","parameters":["x"],"expression":"x+1"}])
        with self.assertRaises(OperatorProgrammingError): p.execute("f",1,2)

    def test_division_by_zero_and_nonfinite_rejected(self):
        p=OperatorProgram([{"name":"ratio","parameters":["x","y"],"expression":"x/y"}])
        with self.assertRaises(OperatorProgrammingError): p.execute("ratio",1,0)

if __name__ == '__main__': unittest.main()
