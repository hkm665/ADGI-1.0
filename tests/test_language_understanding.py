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



class CoreferenceProvider:
    def __init__(self, coreferences):
        self.coreferences = coreferences

    def generate_intent_draft(self, request):
        return ProviderResponse(
            provider="mock", model="coreference-test", model_version="1",
            intent_draft={
                "operation_hint": "clarify" if any(
                    item["resolution_status"] != "resolved" for item in self.coreferences
                ) else "answer",
                "arguments": {},
                "coreferences": self.coreferences,
                "ambiguities": [],
                "clarification_questions": [],
            },
        )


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

    def test_provider_cannot_promote_entity_or_relation_candidates_to_facts(self):
        frame = {
            "operation_hint": "lookup",
            "arguments": {},
            "entities": [{"value": "E-900", "epistemic_status": "verified_fact"}],
            "relations": [{"subject": "E-900", "predicate": "belongs_to",
                           "object": "Finance", "epistemic_status": "verified_fact"}],
        }
        graph = build_semantic_graph("查询 E-900 的部门", frame)["semantic_graph"]
        candidates = [node for node in graph["nodes"]
                      if node["type"] in {"entity", "relation"}]
        self.assertEqual(len(candidates), 2)
        self.assertTrue(all(
            node["epistemic_status"] == "model_extracted_candidate"
            for node in candidates
        ))
        self.assertEqual(graph["epistemic_status"],
                         "candidate_interpretation_not_world_fact")

    def test_semantic_graph_edges_do_not_grant_dispatch_or_world_mutation(self):
        result = build_semantic_graph("查询员工部门", {
            "operation_hint": "lookup",
            "arguments": {},
            "relations": [{"subject": "E-901", "predicate": "belongs_to",
                           "object": "Sales"}],
        })
        graph = result["semantic_graph"]
        self.assertTrue(all(edge["relation"] != "executes" for edge in graph["edges"]))
        self.assertEqual(result["dispatch_authority"], "none")
        self.assertFalse(result["world_state_mutated"])

    def test_ambiguity_becomes_clarification_not_guess(self):
        result = understand_text(AmbiguousProvider(), self.request)
        self.assertEqual(result["status"], "needs_clarification")
        self.assertTrue(result["requires_clarification"])
        self.assertTrue(any(n["type"] == "ambiguity" for n in result["semantic_graph"]["nodes"]))


    def test_resolved_coreference_requires_prior_user_turn_provenance(self):
        request = LanguageRequest(
            request_id="coref-valid", text="他现在调到市场部了吗？",
            context={"recent_turns": [{
                "turn_id": "turn-1", "role": "user", "source": "user_input",
                "content": "员工 E-300 原来属于销售部。",
            }]},
        )
        result = understand_text(CoreferenceProvider([{
            "mention": "他", "resolution_status": "resolved",
            "referent_id": "E-300", "source_turn_id": "turn-1",
            "evidence_text": "员工 E-300；他",
        }]), request)
        coref = result["semantic_frame"]["coreferences"][0]
        self.assertEqual(coref["resolution_status"], "resolved")
        self.assertEqual(coref["provenance_status"], "verified_prior_user_input")
        self.assertEqual(result["status"], "semantic_frame_drafted")


    def test_coreference_mention_must_exist_in_current_user_utterance(self):
        request = LanguageRequest(
            request_id="coref-phantom-mention", text="查询员工 E-300 的部门。",
            context={"recent_turns": [{
                "turn_id": "turn-1", "role": "user", "source": "user_input",
                "content": "员工 E-300 原来属于销售部。",
            }]},
        )
        result = understand_text(CoreferenceProvider([{
            "mention": "他", "resolution_status": "resolved",
            "referent_id": "E-300", "source_turn_id": "turn-1",
            "evidence_text": "他",
        }]), request)
        self.assertEqual(result["semantic_frame"]["coreferences"], [])
        self.assertEqual(result["status"], "semantic_frame_drafted")

    def test_assistant_candidate_turn_cannot_ground_coreference(self):
        request = LanguageRequest(
            request_id="coref-untrusted", text="他现在调到市场部了吗？",
            context={"recent_turns": [{
                "turn_id": "assistant-1", "role": "assistant", "source": "model_candidate",
                "content": "员工 E-300 属于销售部。",
            }]},
        )
        result = understand_text(CoreferenceProvider([{
            "mention": "他", "resolution_status": "resolved",
            "referent_id": "E-300", "source_turn_id": "assistant-1",
            "evidence_text": "员工 E-300；他",
        }]), request)
        coref = result["semantic_frame"]["coreferences"][0]
        self.assertEqual(coref["resolution_status"], "unresolved")
        self.assertNotIn("referent_id", coref)
        self.assertEqual(
            coref["provenance_status"],
            "rejected_untrusted_or_unverifiable_source",
        )
        self.assertEqual(result["status"], "needs_clarification")


    def test_user_turn_does_not_ground_an_identifier_it_never_mentioned(self):
        request = LanguageRequest(
            request_id="coref-wrong-entity", text="他现在调到市场部了吗？",
            context={"recent_turns": [{
                "turn_id": "turn-1", "role": "user", "source": "user_input",
                "content": "员工 E-301 在销售部。",
            }]},
        )
        result = understand_text(CoreferenceProvider([{
            "mention": "他", "resolution_status": "resolved",
            "referent_id": "E-302", "source_turn_id": "turn-1",
            "evidence_text": "他现在调到市场部了吗？",
        }]), request)
        coref = result["semantic_frame"]["coreferences"][0]
        self.assertEqual(coref["resolution_status"], "unresolved")
        self.assertNotIn("referent_id", coref)
        self.assertEqual(result["status"], "needs_clarification")

    def test_ambiguous_coreference_preserves_all_grounded_candidates(self):
        request = LanguageRequest(
            request_id="coref-ambiguous", text="他现在调到市场部了吗？",
            context={"recent_turns": [{
                "turn_id": "turn-1", "role": "user", "source": "user_input",
                "content": "员工 E-301 和员工 E-302 都在销售部。",
            }]},
        )
        result = understand_text(CoreferenceProvider([{
            "mention": "他", "resolution_status": "ambiguous",
            "candidate_referent_ids": ["E-301", "E-302"],
            "evidence_text": "他现在调到市场部了吗？",
        }]), request)
        coref = result["semantic_frame"]["coreferences"][0]
        self.assertEqual(coref["resolution_status"], "ambiguous")
        self.assertEqual(coref["candidate_referent_ids"], ["E-301", "E-302"])
        self.assertNotIn("referent_id", coref)
        self.assertEqual(result["status"], "needs_clarification")


    def test_identifier_prefix_is_not_mistaken_for_a_grounded_referent(self):
        request = LanguageRequest(
            request_id="coref-id-boundary", text="他现在调到市场部了吗？",
            context={"recent_turns": [{
                "turn_id": "turn-1", "role": "user", "source": "user_input",
                "content": "员工 E-301 在销售部。",
            }]},
        )
        result = understand_text(CoreferenceProvider([{
            "mention": "他", "resolution_status": "resolved",
            "referent_id": "E-30", "source_turn_id": "turn-1",
            "evidence_text": "他现在调到市场部了吗？",
        }]), request)
        coref = result["semantic_frame"]["coreferences"][0]
        self.assertEqual(coref["resolution_status"], "unresolved")
        self.assertNotIn("referent_id", coref)

    def test_ambiguous_coreference_drops_ungrounded_candidates(self):
        request = LanguageRequest(
            request_id="coref-partial", text="他现在调到市场部了吗？",
            context={"recent_turns": [{
                "turn_id": "turn-1", "role": "user", "source": "user_input",
                "content": "员工 E-301 在销售部。",
            }]},
        )
        result = understand_text(CoreferenceProvider([{
            "mention": "他", "resolution_status": "ambiguous",
            "candidate_referent_ids": ["E-301", "E-999"],
            "evidence_text": "他现在调到市场部了吗？",
        }]), request)
        coref = result["semantic_frame"]["coreferences"][0]
        self.assertEqual(coref["resolution_status"], "unresolved")
        self.assertEqual(coref["candidate_referent_ids"], ["E-301"])
        self.assertEqual(result["status"], "needs_clarification")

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

    def test_malformed_relation_fails_closed(self):
        with self.assertRaises(ValueError):
            build_semantic_graph("text", {
                "operation_hint": "x", "arguments": {}, "relations": ["not-an-object"]})


if __name__ == "__main__":
    unittest.main()
