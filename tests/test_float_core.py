import unittest
from adgi.dsl import compile_spec, DSLValidationError
from adgi.planner import generate_plan, NoPlanError
from adgi.executor import execute_plan
from adgi.verifier import verify_plan

class FloatCoreTests(unittest.TestCase):
    def spec(self):
        return {
            "problem_id":"float_increment", "title":"Bounded float increment",
            "state_schema":{"level":{"type":"float","min":0.0,"max":1.0}},
            "initial_state":{"level":0.0},
            "goal":{"ge":[{"var":"level"},0.5]},
            "operators":[{
                "name":"increase_quarter", "precondition":{"lt":[{"var":"level"},1.0]},
                "effects":[{"var":"level","value":{"add":[{"var":"level"},0.25]}}]
            }],
            "search":{"max_depth":5,"max_nodes":100}
        }

    def test_float_state_executes_and_independently_verifies(self):
        problem=compile_spec(self.spec())
        plan=generate_plan(problem)
        final=execute_plan(problem,plan)
        result=verify_plan(problem,plan)
        self.assertEqual(final.values,(0.5,))
        self.assertTrue(result.valid, result.reason)

    def test_float_division_and_multiplication(self):
        spec=self.spec()
        spec["initial_state"]["level"]=0.25
        spec["operators"][0]["effects"][0]["value"]={"mul":[{"div":[{"var":"level"},2]},4]}
        spec["goal"]={"ge":[{"var":"level"},0.5]}
        problem=compile_spec(spec)
        plan=generate_plan(problem)
        self.assertEqual(execute_plan(problem,plan).values,(0.5,))
        self.assertTrue(verify_plan(problem,plan).valid)

    def test_float_requires_finite_bounds(self):
        spec=self.spec(); del spec["state_schema"]["level"]["max"]
        with self.assertRaisesRegex(DSLValidationError,"finite min and max"):
            compile_spec(spec)

    def test_nan_initial_value_rejected(self):
        spec=self.spec(); spec["initial_state"]["level"]=float("nan")
        with self.assertRaisesRegex(DSLValidationError,"finite number"):
            compile_spec(spec)

    def test_float_effect_out_of_bounds_is_not_executable(self):
        spec=self.spec()
        spec["operators"][0]["effects"][0]["value"]={"add":[{"var":"level"},2.0]}
        problem=compile_spec(spec)
        # The transition is not admitted because it exceeds the declared bound.
        with self.assertRaises(NoPlanError):
            generate_plan(problem)

if __name__ == '__main__': unittest.main()
