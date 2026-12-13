import unittest

from adgi.language_provider import ProviderResponse
from adgi.nlp_system import (
    ConversationConflict, InMemoryConversationStore, NLPConfig, NLPSystem,
)


class ContextAwareMock:
    def __init__(self):
        self.requests = []

    def generate_intent_draft(self, request):
        self.requests.append(request)
        return ProviderResponse(
            provider="mock", model="nlp-test", model_version="1",
            intent_draft={
                "operation_hint": "clarify",
                "arguments": {},
                "speech_act": "correction" if "不是" in request.text else "request",
                "user_goal": "测试多轮上下文",
                "entities": [],
                "relations": [],
                "constraints": [{"kind": "negation_or_correction", "text": request.text}],
                "temporal_context": [],
                "coreferences": [],
                "ambiguities": [],
                "clarification_questions": [],
                "confidence": 0.7,
            })


class NLPSystemTests(unittest.TestCase):
    def setUp(self):
        self.provider = ContextAwareMock()
        self.store = InMemoryConversationStore()
        self.nlp = NLPSystem(
            provider=self.provider, store=self.store,
            config=NLPConfig(context_turn_limit=8, context_char_limit=12000))

    def test_multi_turn_context_is_carried_with_provenance(self):
        first = self.nlp.process("c-1", "员工 E-100 属于销售部")
        second = self.nlp.process("c-1", "不对，他现在属于市场部")
        self.assertEqual(first["conversation_version"], 1)
        self.assertEqual(second["conversation_version"], 2)
        request = self.provider.requests[1]
        context = request.context
        # The current utterance is the request text; context contains only prior turns.
        self.assertEqual(request.text, "不对，他现在属于市场部")
        self.assertEqual(len(context["recent_turns"]), 1)
        self.assertEqual(context["recent_turns"][0]["source"], "user_input")
        self.assertEqual(context["recent_turns"][0]["content"], "员工 E-100 属于销售部")
        self.assertEqual(second["epistemic_status"], "candidate_not_verified_fact")
        self.assertFalse(second["world_state_mutated"])

    def test_prior_model_interpretations_are_labelled_candidates(self):
        self.nlp.process("c-2", "查询员工 E-100")
        self.nlp.process("c-2", "他在哪个部门？")
        context = self.provider.requests[1].context
        self.assertEqual(
            context["prior_interpretation_candidates"][0]["epistemic_status"],
            "candidate_not_verified_fact")

    def test_optimistic_version_prevents_lost_update(self):
        self.nlp.process("c-3", "第一轮")
        with self.assertRaises(ConversationConflict):
            self.nlp.process("c-3", "过期客户端的第二轮", expected_version=0)

    def test_missing_provider_is_explicit_and_does_not_invent(self):
        result = NLPSystem(provider=None, store=InMemoryConversationStore()).process(
            "c-4", "帮我处理一下")
        self.assertEqual(result["status"], "unavailable")
        self.assertIsNone(result["semantic_frame"])
        self.assertTrue(result["requires_clarification"])
        self.assertEqual(result["dispatch_authority"], "none")

    def test_context_limit_is_reported(self):
        nlp = NLPSystem(
            provider=self.provider, store=self.store,
            config=NLPConfig(context_turn_limit=20, context_char_limit=300))
        nlp.process("c-5", "第一轮" * 100)
        result = nlp.process("c-5", "第二轮")
        self.assertTrue(result["context_truncated"])

    def test_runtime_registry_exposes_integrated_nlp_entry(self):
        from adgi.capability_registry import CAPABILITIES
        from adgi.language_provider import configure_language_provider
        configure_language_provider(self.provider)
        try:
            handler = CAPABILITIES["nlp_system_process"][0]
            first = handler({"conversation_id": "runtime-c1", "text": "员工 E-100 在销售部"})
            second = handler({"conversation_id": "runtime-c1", "text": "他现在在哪个部门？"})
            self.assertEqual(first["conversation_version"], 1)
            self.assertEqual(second["conversation_version"], 2)
            self.assertEqual(second["runtime_store_scope"], "process_lifetime_in_memory")
            self.assertEqual(self.provider.requests[-1].context["recent_turns"][0]["content"],
                             "员工 E-100 在销售部")
        finally:
            configure_language_provider(None)

    def test_conversation_state_keeps_user_and_model_claims_separate(self):
        result = self.nlp.process("c-6", "用户明确陈述")
        state = self.nlp.get_conversation("c-6")
        self.assertEqual(state.turns[0].source, "user_input")
        self.assertEqual(state.interpretations[0].epistemic_status, "candidate_not_verified_fact")
        self.assertFalse(result["memory_promoted"])


if __name__ == "__main__":
    unittest.main()
