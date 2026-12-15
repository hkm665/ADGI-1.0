import unittest

from adgi.language_provider import LanguageRequest, ProviderResponse
from adgi.language_understanding import build_semantic_graph, understand_text


class SemanticFrameProvider:
    def generate_intent_draft(self, request):
        return ProviderResponse(
            provider="mock", model="semantic-test", model_version="1",
            intent_draft={
                "operation_hint": "find_employee",
                "user_goal": "查询员工当前所属部门",
                "speech_act": "question",
                "arguments": {"employee_id": "E-100"},
                "entities": [
                    {"entity_type": "employee", "value": "E-100"},
                    {"entity_type": "department", "value": "current_department"},
                ],
                "relations": [{"subject": "E-100", "predicate": "belongs_to",
                               "object": "current_department", "temporal": "current"}],
                "constraints": [{"field": "time", "value": "current"}],
                "temporal_context": {"reference": "now", "resolved": False},
                "coreferences": [], "ambiguities": [], "clarification_questions": [],
                "response_draft": "我来确认该员工当前所属部门。", "confidence": 0.91,
            })


class AmbiguousProvider:
    def generate_intent_draft(self, request):
        return ProviderResponse(
            provider="mock", model="semantic-test", model_version="1",
            intent_draft={
                "operation_hint": "clarify", "arguments": {}, "speech_act": "request",
                "ambiguities": [{"kind": "referent", "text": "他"}],
                "clarification_questions": ["你说的“他”指哪位员工？"],
            })


class LanguageUnderstandingTests(unittest.TestCase):
    def setUp(self):
        self.request = LanguageRequest(
            request_id="semantic-1", text="他现在属于哪个部门？",
            context={"previous_turn": "讨论员工 E-100"})

    def test_builds_semantic_graph_without_asserting_world_truth(self):
        result = understand_text(SemanticFrameProvider(), self.request)
        self.assertEqual(result["status"], "semantic_frame_drafted")
        graph = result["semantic_graph"]
        self.assertEqual(graph["epistemic_status"], "candidate_interpretation_not_world_fact")
        self.assertTrue(any(n["type"] == "entity" for n in graph["nodes"]))
        self.assertTrue(any(n["type"] == "relation" for n in graph["nodes"]))
        self.assertFalse(result["world_state_mutated"])
        self.assertEqual(result["dispatch_authority"], "none")

    def test_ambiguity_becomes_clarification_not_guess(self):
        result = understand_text(AmbiguousProvider(), self.request)
        self.assertEqual(result["status"], "needs_clarification")
        self.assertTrue(result["requires_clarification"])
        self.assertTrue(any(n["type"] == "ambiguity" for n in result["semantic_graph"]["nodes"]))

    def test_missing_provider_is_explicit_unavailable(self):
        result = understand_text(None, self.request)
        self.assertEqual(result["status"], "unavailable")
        self.assertIsNone(result["semantic_graph"])
        self.assertTrue(result["requires_clarification"])
        self.assertFalse(result["world_state_mutated"])

    def test_runtime_capability_uses_provider_and_returns_graph_not_action(self):
        from adgi.language_provider import configure_language_provider
        from adgi.capability_registry import CAPABILITIES
        configure_language_provider(SemanticFrameProvider())
        try:
            handler = CAPABILITIES["language_understand"][0]
            result = handler({"request_id": "runtime-semantic-1",
                              "text": "他现在属于哪个部门？",
                              "context": {"previous_turn": "讨论员工 E-100"}})
            self.assertEqual(result["status"], "semantic_frame_drafted")
            self.assertIn("semantic_graph", result)
            self.assertEqual(result["dispatch_authority"], "none")
            self.assertFalse(result["world_state_mutated"])
        finally:
            configure_language_provider(None)

    def test_discourse_updates_are_preserved_as_typed_graph_nodes(self):
        result = build_semantic_graph("不是财务部，是销售部", {
            "operation_hint": "update_employee", "arguments": {},
            "speech_act": "correction",
            "discourse_updates": [{
                "update_type": "correct", "status": "resolved",
                "target_turn_id": "turn-1", "target_field": "department",
                "new_value": "sales",
            }],
        })
        nodes = [node for node in result["semantic_graph"]["nodes"]
                 if node["type"] == "discourse_update"]
        self.assertEqual(len(nodes), 1)
        self.assertEqual(nodes[0]["value"]["update_type"], "correct")
        self.assertEqual(nodes[0]["epistemic_status"], "model_extracted_candidate")

    def test_malformed_relation_fails_closed(self):
        with self.assertRaises(ValueError):
            build_semantic_graph("text", {
                "operation_hint": "x", "arguments": {}, "relations": ["not-an-object"]})


if __name__ == "__main__":
    unittest.main()
