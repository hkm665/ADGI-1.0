import json
import unittest
from pathlib import Path

from adgi.dsl import compile_spec
from adgi.induction import InductionError, induce_constant_delta_operator
from adgi.models import Plan
from adgi.planner import generate_plan
from adgi.registry import OperatorRegistry
from adgi.verifier import verify_plan

ROOT = Path(__file__).resolve().parents[1]


class OperatorInductionTests(unittest.TestCase):
    def setUp(self):
        self.dataset = json.loads((ROOT / "examples/increment_observations.json").read_text(encoding="utf-8"))

    def test_constant_delta_is_induced_and_held_out_validated(self):
        result = induce_constant_delta_operator(self.dataset)
        self.assertEqual(result["hypothesis"]["deltas"], {"x": 1})
        self.assertTrue(result["validation"]["passed"])
        self.assertEqual(result["validation"]["status"], "validated_on_held_out_examples")

    def test_inconsistent_training_examples_are_rejected(self):
        bad = dict(self.dataset)
        bad["training"] = self.dataset["training"] + [{"before": {"x": 10}, "after": {"x": 12}}]
        with self.assertRaises(InductionError):
            induce_constant_delta_operator(bad)

    def test_held_out_counterexample_rejects_candidate(self):
        bad = dict(self.dataset)
        bad["validation"] = [{"before": {"x": 10}, "after": {"x": 12}}]
        result = induce_constant_delta_operator(bad)
        self.assertFalse(result["validation"]["passed"])
        self.assertEqual(result["validation"]["status"], "rejected")

    def test_induced_operator_is_registered_then_solved_and_verified(self):
        result = induce_constant_delta_operator(self.dataset)
        self.assertTrue(result["validation"]["passed"])
        spec = json.loads((ROOT / "examples/counter_problem.json").read_text(encoding="utf-8"))
        registry = OperatorRegistry(spec)
        registry.register(result["candidate"])
        problem = registry.compile_problem()
        plan = generate_plan(problem)
        self.assertEqual(plan.operator_names, ("induced_increment_x_by_one",))
        self.assertTrue(verify_plan(problem, plan).valid)


if __name__ == "__main__":
    unittest.main()
