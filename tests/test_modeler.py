import unittest
from adgi.modeler import model_text, ModelingError
from adgi.dsl import compile_spec
from adgi.planner import generate_plan
from adgi.executor import execute_plan
from adgi.verifier import verify_plan

class MultiVariableModelerTests(unittest.TestCase):
    def test_synchronous_two_variable_model(self):
        spec = model_text("初始 x=0，y=0；每步 x 增加 1，y 增加 2；目标 x=3，y=6")
        problem = compile_spec(spec)
        plan = generate_plan(problem)
        self.assertEqual(plan.steps, 3)
        self.assertTrue(verify_plan(problem, plan).valid)
        self.assertEqual(execute_plan(problem, plan).values, (3, 6))
    def test_reject_different_arrival_steps(self):
        with self.assertRaises(ModelingError): model_text("初始 x=0，y=0；每步 x 增加 1，y 增加 2；目标 x=3，y=4")
    def test_reject_direction_conflict(self):
        with self.assertRaises(ModelingError): model_text("初始 x=0，y=0；每步 x 增加 1，y 增加 2；目标 x=3，y=-4")
    def test_reject_unknown_text(self):
        with self.assertRaises(ModelingError): model_text("把库存和销售额综合优化到最好")

class SelectableActionAndInvariantTests(unittest.TestCase):
    def test_selectable_actions_with_invariant_end_to_end(self):
        text = "初始 x=0，y=0；每步可选择 x 增加 1 或 y 增加 1；目标 x=2，y=1；约束 x+y<=3"
        spec = model_text(text)
        self.assertEqual(len(spec["operators"]), 2)
        self.assertEqual(len(spec["invariants"]), 1)
        problem = compile_spec(spec)
        plan = generate_plan(problem)
        self.assertEqual(plan.steps, 3)
        self.assertTrue(verify_plan(problem, plan).valid)
        self.assertEqual(execute_plan(problem, plan).values, (2, 1))

    def test_invariant_blocks_illegal_transition(self):
        spec = model_text("初始 x=0，y=0；每步可选择 x 增加 1 或 y 增加 1；目标 x=2，y=1；约束 x+y<=2")
        problem = compile_spec(spec)
        with self.assertRaises(Exception):
            generate_plan(problem)

    def test_ambiguous_two_variable_change_is_rejected(self):
        with self.assertRaisesRegex(ModelingError, "动作语义有歧义"):
            model_text("初始 x=0，y=0；每步 x 增加 1 和 y 增加 1；目标 x=2，y=2")

    def test_initial_state_invariant_violation_rejected(self):
        with self.assertRaisesRegex(ModelingError, "初始状态已违反"):
            model_text("初始 x=1，y=1；每步可选择 x 增加 1 或 y 增加 1；目标 x=2，y=2；约束 x+y<=1")

class CompetingModelCandidateTests(unittest.TestCase):
    def test_ambiguous_text_produces_two_validated_competing_models(self):
        from adgi.modeler import model_candidates
        text = "初始 x=0，y=0；每步 x 增加 1 和 y 增加 1；目标 x=2，y=2"
        result = model_candidates(text)
        self.assertEqual(result["status"], "ambiguous_multiple_candidates")
        self.assertEqual(len(result["candidates"]), 2)
        self.assertEqual({c["interpretation"] for c in result["candidates"]}, {"synchronous", "selectable"})
        for candidate in result["candidates"]:
            self.assertTrue(candidate["requires_user_confirmation"])
            self.assertEqual(candidate["spec"]["model_provenance"]["source_text"], text)
            problem = compile_spec(candidate["spec"])
            plan = generate_plan(problem)
            self.assertTrue(verify_plan(problem, plan).valid)

    def test_ambiguous_text_does_not_silently_choose_one_model(self):
        from adgi.modeler import model_candidates
        result = model_candidates("初始 x=0，y=0；每步 x 增加 1 和 y 增加 1；目标 x=2，y=2")
        self.assertIn("不得自动选择", result["selection_policy"])

    def test_explicit_text_returns_single_candidate(self):
        from adgi.modeler import model_candidates
        result = model_candidates("初始 x=0，y=0；每步可选择 x 增加 1 或 y 增加 1；目标 x=2，y=1")
        self.assertEqual(result["status"], "single_interpretation")
        self.assertEqual(len(result["candidates"]), 1)
