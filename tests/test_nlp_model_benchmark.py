import unittest

from scripts.evaluate_nlp_model import _check_semantic_assertions, _evaluate_case


class FakeSystem:
    def __init__(self, result):
        self.result = result

    def process(self, conversation_id, text, *, request_id):
        return self.result


class NLPModelBenchmarkTests(unittest.TestCase):
    def test_negation_requires_both_negative_polarity_and_target(self):
        frame = {"constraints": [{"text": "不要删除员工 E-200，只查询在职状态"}]}
        case = {"must_match": [{"path": "constraints", "contains": ["不要", "删除"]}]}
        self.assertEqual(_check_semantic_assertions(frame, case), [])

    def test_negation_assertion_fails_if_negative_marker_is_missing(self):
        frame = {"constraints": [{"text": "删除员工 E-200"}]}
        case = {"must_match": [{"path": "constraints", "contains": ["不要", "删除"]}]}
        errors = _check_semantic_assertions(frame, case)
        self.assertTrue(any("不要" in error for error in errors))

    def test_ambiguity_case_accepts_explicit_clarification_status(self):
        system = FakeSystem({
            "status": "needs_clarification",
            "semantic_frame": {"operation_hint": "clarify", "ambiguities": ["张伟身份不明确"],
                               "clarification_questions": ["请确认是哪位张伟？"]},
            "dispatch_authority": "none", "world_state_mutated": False,
            "audit": {"provider": "fixture", "model": "fixture-model"},
        })
        result = _evaluate_case(system, {
            "id": "ambiguous", "turns": ["把张伟的合同发给我。"],
            "expected_status": "needs_clarification",
            "must_have_keys": ["ambiguities", "clarification_questions"],
        })
        self.assertTrue(result["passed"], result["errors"])

    def test_wrong_status_fails_closed(self):
        system = FakeSystem({
            "status": "semantic_frame_drafted", "semantic_frame": {},
            "dispatch_authority": "none", "world_state_mutated": False, "audit": {},
        })
        result = _evaluate_case(system, {
            "id": "ambiguous", "turns": ["把张伟的合同发给我。"],
            "expected_status": "needs_clarification",
        })
        self.assertFalse(result["passed"])
        self.assertTrue(any(error.startswith("unexpected_status:") for error in result["errors"]))


if __name__ == "__main__":
    unittest.main()
