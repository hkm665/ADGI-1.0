import unittest

from adgi.nlp_system import InMemoryConversationStore, NLPSystem, CandidateInterpretation
from adgi.task_model import TaskModelCandidateError, prepare_task_model_candidate


class _Provider:
    def __init__(self, frame):
        self.frame = frame

    def generate_intent_draft(self, request):
        from adgi.language_provider import ProviderResponse
        return ProviderResponse(provider="test", model="task-model-test", model_version="1",
                                intent_draft=self.frame)


class TaskModelCandidateTests(unittest.TestCase):
    def _make(self, frame=None, text="请查询员工 E-100 的部门"):
        frame = frame or {
            "operation_hint": "query", "user_goal": "查询员工部门",
            "speech_act": "request", "arguments": {"employee_id": "E-100"},
            "entities": [{"type": "employee", "value": "E-100"}],
            "relations": [{"subject": "E-100", "predicate": "belongs_to",
                           "object": "sales", "epistemic_status": "candidate"}],
            "constraints": [], "temporal_context": [],
            "coreferences": [], "ambiguities": [], "clarification_questions": [],
            "confidence": 0.9,
        }
        store = InMemoryConversationStore()
        result = NLPSystem(provider=_Provider(frame), store=store).process("conv-1", text)
        return store, result

    def test_cross_turn_correction_is_preserved_with_exact_scope(self):
        class CorrectionProvider:
            def generate_intent_draft(self, request):
                from adgi.language_provider import ProviderResponse
                if request.text == "员工 E-100 属于财务部":
                    frame = {
                        "operation_hint": "record_claim",
                        "user_goal": "记录员工部门",
                        "arguments": {},
                        "speech_act": "assertion",
                        "entities": [{"type": "employee", "value": "E-100"}],
                        "relations": [],
                        "constraints": [],
                        "temporal_context": [],
                        "coreferences": [],
                        "ambiguities": [],
                        "clarification_questions": [],
                        "discourse_updates": [],
                    }
                else:
                    prior = next(
                        item for item in request.context["recent_turns"]
                        if item["role"] == "user"
                    )
                    frame = {
                        "operation_hint": "correct_claim",
                        "user_goal": "仅更正员工部门",
                        "arguments": {},
                        "speech_act": "correction",
                        "entities": [{"type": "employee", "value": "E-100"}],
                        "relations": [],
                        "constraints": [],
                        "temporal_context": [],
                        "coreferences": [],
                        "ambiguities": [],
                        "clarification_questions": [],
                        "discourse_updates": [{
                            "update_type": "correct",
                            "status": "resolved",
                            "target_turn_id": prior["turn_id"],
                            "target_field": "department",
                            "previous_value": "财务部",
                            "new_value": "销售部",
                            "scope": "department only",
                            "rationale": "user explicitly corrected only the department",
                        }],
                    }
                return ProviderResponse(
                    provider="test", model="correction-test", model_version="1",
                    intent_draft=frame,
                )

        store = InMemoryConversationStore()
        nlp = NLPSystem(provider=CorrectionProvider(), store=store)
        nlp.process("correction-conv", "员工 E-100 属于财务部")
        corrected = nlp.process("correction-conv", "不对，只改部门，是销售部")
        candidate = prepare_task_model_candidate(
            store, conversation_id="correction-conv",
            turn_id=corrected["turn_id"],
            interpretation_id=corrected["interpretation_id"],
        )
        update = candidate["discourse_updates"][0]
        self.assertEqual(update["target_turn_id"], store.load("correction-conv").turns[0].turn_id)
        self.assertEqual(update["target_field"], "department")
        self.assertEqual(update["new_value"], "销售部")
        self.assertEqual(update["scope"], "department only")
        self.assertEqual(candidate["review_status"], "awaiting_user_confirmation")

    def test_discourse_update_cannot_target_model_generated_assistant_turn(self):
        class AssistantTargetProvider:
            def generate_intent_draft(self, request):
                from adgi.language_provider import ProviderResponse
                if request.text == "员工 E-100 属于销售部":
                    frame = {
                        "operation_hint": "record_claim",
                        "arguments": {},
                        "user_goal": "记录员工部门",
                        "response_draft": "我记录到员工属于销售部。",
                        "speech_act": "assertion",
                        "entities": [], "relations": [], "constraints": [],
                        "temporal_context": [], "coreferences": [],
                        "ambiguities": [], "clarification_questions": [],
                        "discourse_updates": [],
                    }
                else:
                    assistant_turn = next(
                        turn for turn in request.context["recent_turns"]
                        if turn.get("role") == "assistant"
                    )
                    frame = {
                        "operation_hint": "correct_claim",
                        "arguments": {},
                        "user_goal": "更正员工部门",
                        "speech_act": "correction",
                        "entities": [], "relations": [], "constraints": [],
                        "temporal_context": [], "coreferences": [],
                        "ambiguities": [], "clarification_questions": [],
                        "discourse_updates": [{
                            "update_type": "correct",
                            "status": "resolved",
                            "target_turn_id": assistant_turn["turn_id"],
                            "target_field": "department",
                            "previous_value": "销售部",
                            "new_value": "市场部",
                            "scope": "department only",
                        }],
                    }
                return ProviderResponse(
                    provider="test", model="assistant-target-test", model_version="1",
                    intent_draft=frame,
                )

        store = InMemoryConversationStore()
        nlp = NLPSystem(provider=AssistantTargetProvider(), store=store)
        nlp.process("assistant-target", "员工 E-100 属于销售部")
        corrected = nlp.process("assistant-target", "不对，只改部门，是市场部")
        candidate = prepare_task_model_candidate(
            store, conversation_id="assistant-target",
            turn_id=corrected["turn_id"],
            interpretation_id=corrected["interpretation_id"],
        )
        self.assertEqual(candidate["review_status"], "needs_clarification")
        self.assertEqual(candidate["unresolved_slots"][0]["kind"],
                         "unresolved_discourse_update")
        self.assertEqual(candidate["unresolved_slots"][0]["reason"],
                         "target_turn_is_not_user_input")

    def test_exact_persisted_turn_becomes_non_executable_candidate(self):
        store, result = self._make()
        candidate = prepare_task_model_candidate(
            store, conversation_id="conv-1", turn_id=result["turn_id"],
            interpretation_id=result["interpretation_id"])
        self.assertEqual(candidate["source_text"], "请查询员工 E-100 的部门")
        self.assertEqual(candidate["entities"][0]["entity_type"], "employee")
        self.assertEqual(candidate["relations"][0]["predicate"], "belongs_to")
        self.assertEqual(candidate["review_status"], "awaiting_user_confirmation")
        self.assertFalse(candidate["executable"])
        self.assertIsNone(candidate["capability_id"])
        self.assertFalse(candidate["user_confirmed"])
        self.assertEqual(candidate["dispatch_authority"], "none")

    def test_ambiguity_and_questions_block_confirmation(self):
        frame = {
            "operation_hint": "update", "user_goal": "调整员工部门",
            "arguments": {}, "entities": [], "constraints": [],
            "temporal_context": [], "coreferences": [],
            "ambiguities": ["员工指代不明确"],
            "clarification_questions": ["要调整哪位员工？"],
        }
        store, result = self._make(frame)
        candidate = prepare_task_model_candidate(
            store, conversation_id="conv-1", turn_id=result["turn_id"],
            interpretation_id=result["interpretation_id"])
        self.assertEqual(candidate["review_status"], "needs_clarification")
        self.assertEqual(len(candidate["unresolved_slots"]), 2)

    def test_missing_goal_and_unknown_operation_are_unresolved(self):
        store, result = self._make({"operation_hint": "unknown", "arguments": {}})
        candidate = prepare_task_model_candidate(
            store, conversation_id="conv-1", turn_id=result["turn_id"],
            interpretation_id=result["interpretation_id"])
        self.assertEqual(candidate["review_status"], "needs_clarification")
        self.assertEqual({x["kind"] for x in candidate["unresolved_slots"]},
                         {"missing_user_goal", "unknown_operation_hint"})

    def test_context_truncation_blocks_confirmation_and_preserves_loss_manifest(self):
        from adgi.nlp_system import NLPConfig

        provider = _Provider({
            "operation_hint": "query", "user_goal": "查询员工部门",
            "arguments": {}, "entities": [], "relations": [],
            "constraints": [], "temporal_context": [], "coreferences": [],
            "ambiguities": [], "clarification_questions": [],
        })
        store = InMemoryConversationStore()
        nlp = NLPSystem(
            provider=provider, store=store,
            config=NLPConfig(context_turn_limit=20, context_char_limit=2600),
        )
        # Each individual turn fits the minimum safe envelope, but the
        # accumulated dialogue exceeds it. The runtime must evict old context,
        # preserve the current turn, and mark the resulting candidate incomplete.
        for index in range(8):
            nlp.process(
                "conv-truncated",
                f"历史约束{index}：" + "不要删除" * 50,
            )
        result = nlp.process("conv-truncated", "处理刚才的员工")
        candidate = prepare_task_model_candidate(
            store, conversation_id="conv-truncated", turn_id=result["turn_id"],
            interpretation_id=result["interpretation_id"])
        self.assertTrue(result["context_truncated"])
        self.assertTrue(result["requires_clarification"])
        self.assertEqual(candidate["review_status"], "needs_clarification")
        self.assertIn("context_incomplete", {x["kind"] for x in candidate["unresolved_slots"]})
        self.assertGreater(
            candidate["provenance"]["context_loss_manifest"]["character_budget"]["dropped_turn_count"],
            0,
        )

    def test_unknown_conversation_turn_is_rejected(self):
        store, result = self._make()
        with self.assertRaises(TaskModelCandidateError):
            prepare_task_model_candidate(
                store, conversation_id="other", turn_id=result["turn_id"],
                interpretation_id=result["interpretation_id"])

    def test_interpretation_from_another_turn_is_rejected(self):
        store, first = self._make()
        second = NLPSystem(provider=_Provider({
            "operation_hint": "query", "user_goal": "查询", "arguments": {}
        }), store=store).process("conv-1", "再查一次")
        with self.assertRaises(TaskModelCandidateError):
            prepare_task_model_candidate(
                store, conversation_id="conv-1", turn_id=first["turn_id"],
                interpretation_id=second["interpretation_id"])

    def test_old_user_turn_is_rejected_after_newer_user_input(self):
        store, first = self._make()
        second = NLPSystem(provider=_Provider({
            "operation_hint": "query", "user_goal": "查询", "arguments": {}
        }), store=store).process("conv-1", "补充：只查在职员工")
        with self.assertRaisesRegex(TaskModelCandidateError, "stale"):
            prepare_task_model_candidate(
                store, conversation_id="conv-1", turn_id=first["turn_id"],
                interpretation_id=first["interpretation_id"])
        current = prepare_task_model_candidate(
            store, conversation_id="conv-1", turn_id=second["turn_id"],
            interpretation_id=second["interpretation_id"])
        self.assertEqual(current["source_text"], "补充：只查在职员工")

    def test_model_generated_assistant_turn_cannot_be_used_as_source(self):
        store, result = self._make({
            "operation_hint": "query", "user_goal": "查询员工部门",
            "arguments": {}, "response_draft": "我理解为查询员工部门，请确认。",
            "entities": [], "constraints": [], "temporal_context": [],
            "coreferences": [], "ambiguities": [], "clarification_questions": [],
        })
        state = store.load("conv-1")
        assistant = next(t for t in state.turns if t.role == "assistant")
        with self.assertRaises(TaskModelCandidateError):
            prepare_task_model_candidate(
                store, conversation_id="conv-1", turn_id=assistant.turn_id,
                interpretation_id=result["interpretation_id"])

    def test_needs_clarification_interpretation_is_retained_as_blocked_candidate(self):
        frame = {"operation_hint": "unknown", "arguments": {},
                 "ambiguities": ["不确定"], "clarification_questions": ["请说明"]}
        store, result = self._make(frame)
        candidate = prepare_task_model_candidate(
            store, conversation_id="conv-1", turn_id=result["turn_id"],
            interpretation_id=result["interpretation_id"])
        self.assertEqual(candidate["review_status"], "needs_clarification")
        self.assertFalse(candidate["executable"])

    def test_malformed_model_arguments_fail_closed(self):
        store, result = self._make({"operation_hint": "query",
                                    "user_goal": "查询", "arguments": []})
        with self.assertRaises(TaskModelCandidateError):
            prepare_task_model_candidate(
                store, conversation_id="conv-1", turn_id=result["turn_id"],
                interpretation_id=result["interpretation_id"])

    def test_runtime_capabilities_share_the_same_durable_conversation_store(self):
        import tempfile
        from pathlib import Path
        from adgi.capability_registry import CAPABILITIES
        from adgi.language_provider import configure_language_provider

        provider = _Provider({
            "operation_hint": "query", "user_goal": "查询员工部门",
            "arguments": {"employee_id": "E-100"},
            "entities": [], "constraints": [], "temporal_context": [],
            "coreferences": [], "ambiguities": [], "clarification_questions": [],
        })
        configure_language_provider(provider)
        try:
            with tempfile.TemporaryDirectory() as temp:
                db_path = str(Path(temp) / "conversation.sqlite3")
                process = CAPABILITIES["nlp_system_process"][0]
                prepare = CAPABILITIES["nlp_task_model_candidate"][0]
                interpreted = process({
                    "conversation_id": "runtime-durable-task",
                    "text": "查询员工 E-100 的部门",
                    "request_id": "runtime-request-1",
                    "conversation_db_path": db_path,
                })
                candidate = prepare({
                    "conversation_id": "runtime-durable-task",
                    "turn_id": interpreted["turn_id"],
                    "interpretation_id": interpreted["interpretation_id"],
                    "conversation_db_path": db_path,
                })
                self.assertEqual(candidate["conversation_store_scope"], "durable_sqlite")
                self.assertEqual(candidate["review_status"], "awaiting_user_confirmation")
                self.assertFalse(candidate["executable"])
        finally:
            configure_language_provider(None)


    def test_task_candidate_consumes_semantic_graph_projection(self):
        frame = {
            "operation_hint": "query", "user_goal": "查询员工当前部门",
            "speech_act": "question", "arguments": {},
            "entities": [{"entity_type": "employee", "value": "E-100"}],
            "relations": [{"subject": "E-100", "predicate": "belongs_to",
                           "object": "sales", "temporal": "current"}],
            "constraints": [{"field": "status", "value": "active"}],
            "temporal_context": {"reference": "now", "resolved": False},
            "coreferences": [{"mention": "他", "referent": "E-100"}],
            "discourse_updates": [{
                "update_type": "correct", "status": "resolved",
                "target_turn_id": "prior-turn-1", "target_field": "department",
                "previous_value": "finance", "new_value": "sales",
                "scope": "current_department",
            }],
            "ambiguities": [], "clarification_questions": [],
        }
        store, prior = self._make(
            {"operation_hint": "query", "user_goal": "查询员工部门", "arguments": {}},
            text="员工 E-100 属于财务部")
        frame["discourse_updates"][0]["target_turn_id"] = prior["turn_id"]
        result = NLPSystem(provider=_Provider(frame), store=store).process(
            "conv-1", "不是财务部，是销售部")
        candidate = prepare_task_model_candidate(
            store, conversation_id="conv-1", turn_id=result["turn_id"],
            interpretation_id=result["interpretation_id"])
        self.assertEqual(candidate["entities"][0]["entity_type"], "employee")
        self.assertEqual(candidate["relations"][0]["predicate"], "belongs_to")
        self.assertEqual(candidate["constraints"][0]["field"], "status")
        self.assertEqual(candidate["temporal_context"][0]["reference"], "now")
        self.assertEqual(candidate["coreferences"][0]["referent"], "E-100")
        self.assertEqual(candidate["discourse_updates"][0]["update_type"], "correct")
        self.assertEqual(candidate["dialogue_update_policy"], "append_only_proposal_not_applied")
        self.assertEqual(candidate["semantic_graph"]["schema_version"], "adgi-semantic-graph-v1")
        self.assertEqual(len(candidate["provenance"]["semantic_graph_digest"]), 64)

    def test_ambiguous_discourse_correction_blocks_candidate_confirmation(self):
        frame = {
            "operation_hint": "update", "user_goal": "更新员工部门",
            "arguments": {}, "entities": [], "relations": [],
            "constraints": [], "temporal_context": [], "coreferences": [],
            "ambiguities": [], "clarification_questions": [],
            "discourse_updates": [{
                "update_type": "correct", "status": "ambiguous",
                "target_field": "department", "new_value": "sales",
                "scope": "current_department",
            }],
        }
        store, result = self._make(frame, text="不是财务部，是销售部")
        candidate = prepare_task_model_candidate(
            store, conversation_id="conv-1", turn_id=result["turn_id"],
            interpretation_id=result["interpretation_id"])
        self.assertEqual(candidate["review_status"], "needs_clarification")
        self.assertIn("unresolved_discourse_update",
                      {item["kind"] for item in candidate["unresolved_slots"]})
        self.assertFalse(candidate["executable"])

    def test_resolved_correction_with_missing_target_turn_is_blocked(self):
        frame = {
            "operation_hint": "update", "user_goal": "更新员工部门",
            "arguments": {}, "entities": [], "relations": [],
            "constraints": [], "temporal_context": [], "coreferences": [],
            "ambiguities": [], "clarification_questions": [],
            "discourse_updates": [{
                "update_type": "correct", "status": "resolved",
                "target_turn_id": "not-in-this-conversation",
                "target_field": "department", "new_value": "sales",
                "scope": "current_department",
            }],
        }
        store, result = self._make(frame, text="不是财务部，是销售部")
        candidate = prepare_task_model_candidate(
            store, conversation_id="conv-1", turn_id=result["turn_id"],
            interpretation_id=result["interpretation_id"])
        self.assertEqual(candidate["review_status"], "needs_clarification")
        unresolved = next(item for item in candidate["unresolved_slots"]
                          if item["kind"] == "unresolved_discourse_update")
        self.assertEqual(unresolved["reason"], "target_turn_not_found")

    def test_malformed_semantic_graph_edges_fail_closed(self):
        from dataclasses import replace
        store, result = self._make()
        state = store.load("conv-1")
        interpretation = state.interpretations[0]
        graph = dict(interpretation.semantic_graph)
        graph["edges"] = [{"source": "intent:1", "relation": "mentions",
                           "target": "missing-node"}]
        corrupted = replace(interpretation, semantic_graph=graph)
        updated = replace(state, interpretations=(corrupted,))
        store.save(updated, expected_version=state.version)
        with self.assertRaisesRegex(TaskModelCandidateError, "unknown node"):
            prepare_task_model_candidate(
                store, conversation_id="conv-1", turn_id=result["turn_id"],
                interpretation_id=result["interpretation_id"])



if __name__ == "__main__":
    unittest.main()
