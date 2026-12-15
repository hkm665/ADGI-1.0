import hashlib
import json
import unittest
from unittest.mock import patch

from adgi.capability_registry import describe_capabilities, handlers
from adgi.expert_routing import (
    ExpertRoutingError,
    propose_expert_routes,
)


def _candidate(source_text, *, operation_hint="untrusted-model-hint"):
    value = {
        "schema": "adgi-task-model-candidate-v1",
        "candidate_id": "candidate-test",
        "provenance": {
            "conversation_id": "conversation-test",
            "turn_id": "turn-test",
            "interpretation_id": "interpretation-test",
            "source_text_digest": hashlib.sha256(source_text.encode("utf-8")).hexdigest(),
        },
        "source_text": source_text,
        "intent": {
            "operation_hint": operation_hint,
            "user_goal": "model-generated goal is not a routing authority",
        },
        "entities": [],
        "candidate_arguments": {},
        "constraints": [],
        "temporal_context": [],
        "coreferences": [],
        "unresolved_slots": [],
        "review_status": "awaiting_user_confirmation",
        "executable": False,
        "capability_id": None,
        "dispatch_authority": "none",
        "user_confirmed": False,
        "world_state_mutated": False,
    }
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True,
                         separators=(",", ":"), allow_nan=False)
    value["candidate_digest"] = hashlib.sha256(encoded.encode("utf-8")).hexdigest()
    return value


class ExpertRoutingTests(unittest.TestCase):
    def test_unique_domain_match_returns_reviewable_proposal(self):
        candidate = _candidate("请帮我检查 Python 仓库里的 bug 和测试")
        result = propose_expert_routes(candidate)
        self.assertEqual(result["routing_status"], "proposal_ready")
        self.assertEqual(result["selected_expert_id"], "software_engineering_expert")
        self.assertEqual(result["task_candidate_digest"], candidate["candidate_digest"])
        self.assertTrue(result["human_review_required"])
        self.assertFalse(result["executable"])
        self.assertFalse(result["user_confirmed"])
        self.assertIsNone(result["capability_id"])
        self.assertEqual(result["dispatch_authority"], "none")
        self.assertFalse(result["world_state_mutated"])

    def test_equal_domain_scores_require_clarification(self):
        candidate = _candidate("请研究并比较员工薪酬与数据分析报表")
        result = propose_expert_routes(candidate)
        self.assertEqual(result["routing_status"], "needs_clarification")
        self.assertIsNone(result["selected_expert_id"])
        self.assertGreaterEqual(len(result["proposals"]), 2)

    def test_unknown_domain_abstains(self):
        result = propose_expert_routes(_candidate("你好，今天天气不错"))
        self.assertEqual(result["routing_status"], "no_supported_expert")
        self.assertIsNone(result["selected_expert_id"])
        self.assertEqual(result["proposals"], [])

    def test_model_operation_hint_does_not_override_source_text(self):
        candidate = _candidate("请分析 SQL 数据报表", operation_hint="hr_policy_expert")
        result = propose_expert_routes(candidate)
        self.assertEqual(result["selected_expert_id"], "data_analysis_expert")

    def test_candidate_digest_tampering_is_rejected(self):
        candidate = _candidate("请检查 Python 代码")
        candidate["source_text"] = "请处理薪酬政策"
        with self.assertRaisesRegex(ExpertRoutingError, "digest mismatch"):
            propose_expert_routes(candidate)

    def test_source_provenance_tampering_is_rejected(self):
        candidate = _candidate("请检查 Python 代码")
        candidate["provenance"]["source_text_digest"] = "0" * 64
        unsigned = {key: value for key, value in candidate.items()
                    if key != "candidate_digest"}
        encoded = json.dumps(unsigned, ensure_ascii=False, sort_keys=True,
                             separators=(",", ":"), allow_nan=False)
        candidate["candidate_digest"] = hashlib.sha256(encoded.encode("utf-8")).hexdigest()
        with self.assertRaisesRegex(ExpertRoutingError, "does not match"):
            propose_expert_routes(candidate)

    def test_runtime_registry_exposes_router_as_a_capability(self):
        names = {item["task_type"] for item in describe_capabilities()}
        self.assertIn("nlp_expert_route_proposal", names)
        result = handlers()["nlp_expert_route_proposal"]({
            "task_candidate": _candidate("请优化门店排班计划")
        })
        self.assertEqual(result["selected_expert_id"], "planning_optimization_expert")
        self.assertFalse(result["executable"])

    def test_integrated_runtime_builds_candidate_then_routes(self):
        candidate = _candidate("请优化门店排班计划")
        with patch("adgi.capability_registry._prepare_task_candidate_from_payload",
                   return_value=(candidate, "process_lifetime_in_memory")) as prepare, \
             patch("adgi.capability_registry.propose_expert_routes",
                   wraps=propose_expert_routes) as route:
            result = handlers()["nlp_task_expert_route_proposal"]({
                "conversation_id": "c1", "turn_id": "t1",
                "interpretation_id": "i1",
            })
        prepare.assert_called_once()
        route.assert_called_once_with(candidate)
        self.assertEqual(result["routing_status"], "proposal_ready")
        self.assertEqual(result["selected_expert_id"], "planning_optimization_expert")
        self.assertEqual(result["conversation_store_scope"], "process_lifetime_in_memory")
        self.assertFalse(result["executable"])
        self.assertEqual(result["dispatch_authority"], "none")
        names = {item["task_type"] for item in describe_capabilities()}
        self.assertIn("nlp_task_expert_route_proposal", names)

    def test_integrated_runtime_blocks_unresolved_task_before_routing(self):
        candidate = _candidate("请优化门店排班计划")
        candidate["review_status"] = "needs_clarification"
        with patch("adgi.capability_registry._prepare_task_candidate_from_payload",
                   return_value=(candidate, "process_lifetime_in_memory")), \
             patch("adgi.capability_registry.propose_expert_routes") as route:
            result = handlers()["nlp_task_expert_route_proposal"]({
                "conversation_id": "c1", "turn_id": "t1",
                "interpretation_id": "i1",
            })
        route.assert_not_called()
        self.assertEqual(result["routing_status"], "task_clarification_required")
        self.assertEqual(result["proposals"], [])
        self.assertFalse(result["executable"])
        self.assertEqual(result["dispatch_authority"], "none")


if __name__ == "__main__":
    unittest.main()
