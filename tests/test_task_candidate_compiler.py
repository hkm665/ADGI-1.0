import hashlib
import json
import unittest

from adgi.problem_engine import solve_problem
from adgi.task_candidate_compiler import (
    TaskCandidateCompileError,
    compile_task_candidate_to_csp,
)


def make_candidate(constraints=None, **overrides):
    candidate = {
        "schema": "adgi-task-model-candidate-v1",
        "provenance": {
            "conversation_id": "conv-1",
            "conversation_version": 2,
            "turn_id": "turn-2",
            "interpretation_id": "interp-2",
            "source": "persisted_user_input",
            "source_text_digest": hashlib.sha256("用户要求安排营业时长".encode("utf-8")).hexdigest(),
            "context_truncated": False,
        },
        "source_text": "用户要求安排营业时长",
        "constraints": constraints if constraints is not None else [
            {"kind": "comparison", "variable": "hours", "operator": "ge", "value": 8},
            {"kind": "comparison", "variable": "hours", "operator": "le", "value": 8},
        ],
        "unresolved_slots": [],
        "review_status": "awaiting_user_confirmation",
        "executable": False,
        "capability_id": None,
        "dispatch_authority": "none",
        "user_confirmed": False,
        "world_state_mutated": False,
    }
    candidate.update(overrides)
    canonical = json.dumps(candidate, ensure_ascii=False, sort_keys=True,
                           separators=(",", ":"), allow_nan=False)
    candidate["candidate_digest"] = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return candidate


class TaskCandidateCompilerTests(unittest.TestCase):
    def setUp(self):
        self.domains = {"hours": [6, 8, 10, 12]}

    def compile_candidate(self, candidate=None, **kwargs):
        return compile_task_candidate_to_csp(
            candidate or make_candidate(), problem_id="hours-policy-review.v1",
            trusted_domains=self.domains, **kwargs)

    def test_supported_comparisons_compile_with_provenance_and_no_authority(self):
        proposal = self.compile_candidate()
        self.assertEqual(proposal["schema"], "adgi-task-candidate-csp-proposal-v1")
        self.assertEqual(proposal["status"], "ready_for_review")
        self.assertEqual(proposal["problem_spec"]["constraints"], [
            {"ge": [{"var": "hours"}, 8]},
            {"le": [{"var": "hours"}, 8]},
        ])
        self.assertEqual(len(proposal["field_map"]), 2)
        self.assertEqual(proposal["field_map"][0]["source_turn_id"], "turn-2")
        self.assertTrue(proposal["requires_human_review"])
        self.assertTrue(proposal["requires_explicit_confirmation_before_any_action"])
        self.assertFalse(proposal["executable"])
        self.assertEqual(proposal["dispatch_authority"], "none")
        self.assertFalse(proposal["world_state_mutated"])

    def test_compiled_proposal_is_consumable_by_independent_finite_domain_solver(self):
        proposal = self.compile_candidate()
        result = solve_problem(proposal["problem_spec"])
        self.assertEqual(result["status"], "unique_solution")
        self.assertEqual(result["solutions"], [{"hours": 8}])
        self.assertTrue(result["verified"])

    def test_negated_or_removed_constraint_changes_solution_set(self):
        narrow = self.compile_candidate()
        broad_candidate = make_candidate([
            {"kind": "comparison", "variable": "hours", "operator": "ge", "value": 8},
        ])
        broad = self.compile_candidate(broad_candidate)
        narrow_result = solve_problem(narrow["problem_spec"])
        broad_result = solve_problem(broad["problem_spec"])
        self.assertEqual(narrow_result["solutions"], [{"hours": 8}])
        self.assertEqual(broad_result["solutions"], [{"hours": 8}, {"hours": 10}, {"hours": 12}])

    def test_unresolved_ambiguity_is_not_compiled(self):
        candidate = make_candidate(unresolved_slots=[{"kind": "ambiguity"}],
                                   review_status="needs_clarification")
        with self.assertRaisesRegex(TaskCandidateCompileError, "clarification-free"):
            self.compile_candidate(candidate)

    def test_context_truncation_is_not_compiled(self):
        candidate = make_candidate()
        candidate["provenance"]["context_truncated"] = True
        canonical = json.dumps({k:v for k,v in candidate.items() if k != "candidate_digest"},
                               ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        candidate["candidate_digest"] = hashlib.sha256(canonical.encode()).hexdigest()
        with self.assertRaisesRegex(TaskCandidateCompileError, "truncated"):
            self.compile_candidate(candidate)

    def test_tampered_candidate_digest_is_rejected(self):
        candidate = make_candidate()
        candidate["constraints"][0]["value"] = 12
        with self.assertRaisesRegex(TaskCandidateCompileError, "digest mismatch"):
            self.compile_candidate(candidate)

    def test_source_text_provenance_mismatch_is_rejected_even_with_recomputed_envelope_digest(self):
        candidate = make_candidate()
        candidate["source_text"] = "伪造的用户输入"
        unsigned = {key: value for key, value in candidate.items() if key != "candidate_digest"}
        canonical = json.dumps(unsigned, ensure_ascii=False, sort_keys=True,
                               separators=(",", ":"), allow_nan=False)
        candidate["candidate_digest"] = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        with self.assertRaisesRegex(TaskCandidateCompileError, "source_text does not match"):
            self.compile_candidate(candidate)

    def test_unknown_variable_is_not_inferred_or_created(self):
        candidate = make_candidate([
            {"kind": "comparison", "variable": "salary", "operator": "ge", "value": 8},
        ])
        with self.assertRaisesRegex(TaskCandidateCompileError, "trusted_domains"):
            self.compile_candidate(candidate)

    def test_unsupported_constraint_shape_is_rejected_instead_of_dropped(self):
        candidate = make_candidate([
            {"kind": "free_text", "text": "at least eight hours"},
        ])
        with self.assertRaisesRegex(TaskCandidateCompileError, "exactly"):
            self.compile_candidate(candidate)

    def test_unsupported_operator_and_type_mismatch_are_rejected(self):
        bad_operator = make_candidate([
            {"kind": "comparison", "variable": "hours", "operator": "contains", "value": 8},
        ])
        with self.assertRaisesRegex(TaskCandidateCompileError, "operator is unsupported"):
            self.compile_candidate(bad_operator)
        bad_type = make_candidate([
            {"kind": "comparison", "variable": "hours", "operator": "eq", "value": "8"},
        ])
        with self.assertRaisesRegex(TaskCandidateCompileError, "type does not match"):
            self.compile_candidate(bad_type)

    def test_unhashable_operator_is_rejected_as_contract_error(self):
        candidate = make_candidate([
            {"kind": "comparison", "variable": "hours", "operator": ["ge"], "value": 8},
        ])
        with self.assertRaisesRegex(TaskCandidateCompileError, "operator is unsupported"):
            self.compile_candidate(candidate)

    def test_no_constraint_and_mixed_trusted_domain_types_are_rejected(self):
        with self.assertRaisesRegex(TaskCandidateCompileError, "at least one"):
            self.compile_candidate(make_candidate([]))
        with self.assertRaisesRegex(TaskCandidateCompileError, "consistent primitive type"):
            compile_task_candidate_to_csp(
                make_candidate(), problem_id="bad.v1",
                trusted_domains={"hours": [8, 8.5]})

    def test_untrusted_or_inconsistent_candidate_authority_is_rejected(self):
        candidate = make_candidate(dispatch_authority="capability.execute")
        with self.assertRaisesRegex(TaskCandidateCompileError, "authority"):
            self.compile_candidate(candidate)


    def test_search_space_over_assignment_budget_is_rejected_before_solver(self):
        with self.assertRaisesRegex(TaskCandidateCompileError, "search space .* exceeds max_assignments"):
            self.compile_candidate(max_assignments=3)

if __name__ == "__main__":
    unittest.main()
