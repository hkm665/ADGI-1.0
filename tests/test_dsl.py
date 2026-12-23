import json
import tempfile
import unittest
from pathlib import Path
from adgi.dsl import DSLValidationError, compile_spec, load_problem
from adgi.planner import generate_plan, NoPlanError
from adgi.executor import execute_plan
from adgi.verifier import verify_plan

ROOT = Path(__file__).resolve().parents[1]

class DSLTests(unittest.TestCase):
    def setUp(self):
        self.spec_path = ROOT / "examples" / "jug_3l5l.json"
        self.problem = load_problem(self.spec_path)

    def test_json_problem_runs_end_to_end(self):
        plan = generate_plan(self.problem)
        state = execute_plan(self.problem, plan)
        result = verify_plan(self.problem, plan)
        self.assertEqual(plan.steps, 6)
        self.assertEqual(state.values, (3, 4))
        self.assertTrue(result.valid)

    def test_unknown_expression_is_rejected_with_path(self):
        spec = json.loads(self.spec_path.read_text(encoding="utf-8"))
        spec["goal"] = {"magic": [1, 2]}
        with self.assertRaisesRegex(DSLValidationError, r"\$\.goal.*unsupported"):
            compile_spec(spec)

    def test_unknown_variable_is_rejected(self):
        spec = json.loads(self.spec_path.read_text(encoding="utf-8"))
        spec["goal"] = {"eq": [{"var": "ghost"}, 4]}
        with self.assertRaisesRegex(DSLValidationError, "unknown variable"):
            compile_spec(spec)

    def test_type_mismatch_is_rejected(self):
        spec = json.loads(self.spec_path.read_text(encoding="utf-8"))
        spec["initial_state"]["a"] = True
        with self.assertRaises(DSLValidationError):
            compile_spec(spec)

    def test_search_limit_is_not_proof_of_unsat(self):
        spec = json.loads(self.spec_path.read_text(encoding="utf-8"))
        spec["search"]["max_nodes"] = 1
        problem = compile_spec(spec)
        with self.assertRaisesRegex(NoPlanError, "unknown, not a proof"):
            generate_plan(problem)

    def test_malformed_json_reports_location(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "bad.json"
            p.write_text('{bad', encoding="utf-8")
            with self.assertRaisesRegex(DSLValidationError, "invalid JSON"):
                load_problem(p)

if __name__ == "__main__": unittest.main()

class IndependentVerificationAndRegistryTests(unittest.TestCase):
    def setUp(self):
        self.spec_path = ROOT / "examples" / "jug_3l5l.json"
        self.spec = json.loads(self.spec_path.read_text(encoding="utf-8"))
        self.problem = compile_spec(self.spec)

    def test_reference_verifier_does_not_trust_compiled_transition(self):
        from dataclasses import replace
        from adgi.models import Plan, State
        from adgi.verifier import verify_plan
        plan = generate_plan(self.problem)
        # Forge a trace inconsistent with the independently replayed result.
        forged = replace(plan, states=plan.states[:-1] + (State((0, 0)),))
        result = verify_plan(self.problem, forged)
        self.assertFalse(result.valid)
        self.assertIn("trace differs", result.reason)

    def test_registry_adds_valid_operator_transactionally(self):
        from adgi.registry import OperatorRegistry
        registry = OperatorRegistry(self.spec)
        registry.register({"name": "reset_b", "precondition": {"gt": [{"var": "b"}, 0]},
                           "effects": [{"var": "b", "value": 0}]})
        self.assertIn("reset_b", registry.names())
        self.assertEqual(len(registry.compile_problem().operators), len(self.spec["operators"]) + 1)

    def test_registry_rejects_bad_operator_without_partial_commit(self):
        from adgi.registry import OperatorRegistry
        registry = OperatorRegistry(self.spec)
        before = registry.names()
        with self.assertRaises(DSLValidationError):
            registry.register({"name": "bad", "precondition": {"unknown": []},
                               "effects": [{"var": "b", "value": 0}]})
        self.assertEqual(registry.names(), before)

    def test_registry_unregister(self):
        from adgi.registry import OperatorRegistry
        registry = OperatorRegistry(self.spec)
        registry.unregister("empty_b")
        self.assertNotIn("empty_b", registry.names())

class CrossDomainSmokeTests(unittest.TestCase):
    def test_boolean_switch_problem(self):
        problem = load_problem(ROOT / "examples" / "two_switches.json")
        plan = generate_plan(problem)
        state = execute_plan(problem, plan)
        result = verify_plan(problem, plan)
        self.assertEqual(plan.steps, 2)
        self.assertEqual(state.values, (True, True))
        self.assertTrue(result.valid)

class CandidateSynthesisTests(unittest.TestCase):
    def test_generates_and_verifies_multiple_distinct_candidates(self):
        problem = load_problem(ROOT / "examples" / "two_switches.json")
        from adgi.synthesis import generate_candidates
        candidates = generate_candidates(problem, limit=5)
        self.assertEqual(len(candidates), 2)
        self.assertNotEqual(candidates[0].operator_names, candidates[1].operator_names)
        self.assertTrue(all(verify_plan(problem, item).valid for item in candidates))

    def test_candidate_limit_must_be_positive(self):
        problem = load_problem(ROOT / "examples" / "two_switches.json")
        from adgi.synthesis import generate_candidates
        with self.assertRaises(ValueError):
            generate_candidates(problem, limit=0)
