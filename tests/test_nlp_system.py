import json
import tempfile
import unittest
from pathlib import Path

from adgi.language_provider import ProviderResponse
from adgi.causal_memory import CausalMemoryRuntime, MemoryRecord
from adgi.nlp_system import (
    ConversationConflict, InMemoryConversationStore, SQLiteConversationStore,
    ConversationTurn, CandidateInterpretation, ConversationState,
    NLPConfig, NLPSystem, NLPSystemError,
)


class ContextAwareMock:
    def __init__(self):
        self.requests = []

    def generate_intent_draft(self, request):
        self.requests.append(request)
        correction = "不是" in request.text or "不对" in request.text
        recent_turns = request.context.get("recent_turns", [])
        prior_turns = [
            turn for turn in recent_turns
            if not turn.get("is_current", False)
        ]
        updates = []
        if correction and prior_turns:
            updates = [{
                "update_type": "correct", "status": "resolved",
                "target_turn_id": prior_turns[-1]["turn_id"],
                "target_field": "department",
                "previous_value": "销售部", "new_value": "市场部",
                "scope": "current_department",
            }]
        return ProviderResponse(
            provider="mock", model="nlp-test", model_version="1",
            intent_draft={
                "operation_hint": "clarify",
                "arguments": {},
                "speech_act": "correction" if correction else "request",
                "user_goal": "测试多轮上下文",
                "entities": [],
                "relations": [],
                "constraints": [{"kind": "negation_or_correction", "text": request.text}],
                "temporal_context": [],
                "coreferences": [],
                "ambiguities": [],
                "clarification_questions": [],
                "discourse_updates": updates,
                "confidence": 0.7,
            })


class NLPSystemTests(unittest.TestCase):
    def setUp(self):
        self.provider = ContextAwareMock()
        self.store = InMemoryConversationStore()
        self.nlp = NLPSystem(
            provider=self.provider, store=self.store,
            config=NLPConfig(context_turn_limit=8, context_char_limit=12000))

    def test_authorized_causal_memory_is_retrieved_into_live_provider_context(self):
        memory = CausalMemoryRuntime()
        try:
            memory.write(MemoryRecord(
                tenant_id="tenant-1", domain_id="project-1", idempotency_key="architecture",
                entity_type="DECISION", content="ADGI causal memory retrieval design",
                source_refs=("decision:42",), decay_class="STABLE", importance=0.95,
                reliability=0.95, confidence=0.25, status="VERIFYING",
                allowed_subjects=("alice",), allowed_purposes=("conversation",),
            ))
            nlp = NLPSystem(
                provider=self.provider, store=self.store,
                config=NLPConfig(context_turn_limit=8, context_char_limit=12000,
                                 memory_token_budget=512),
                memory_runtime=memory,
                memory_scope_resolver=lambda conversation_id: {
                    "subject": "alice", "purpose": "conversation",
                    "tenant_id": "tenant-1", "domain_id": "project-1",
                },
            )
            nlp.process("c-memory", "ADGI causal memory")
            loaded = self.provider.requests[-1].context["retrieved_memory"]
            self.assertEqual(loaded["status"], "loaded")
            self.assertEqual(loaded["items"][0]["content"], "ADGI causal memory retrieval design")
            self.assertEqual(loaded["items"][0]["status"], "VERIFYING")
            self.assertEqual(loaded["items"][0]["confidence"], 0.25)
            self.assertEqual(loaded["handles"][0]["version"], 1)
            self.assertEqual(loaded["tokens_used_method"], "utf8_bytes_upper_bound")
            # Provider context receives a minimal reasoning projection, never
            # canonical storage or ACL/governance fields.
            for private_field in (
                "tenant_id", "domain_id", "idempotency_key",
                "allowed_subjects", "allowed_purposes", "sensitivity",
                "metadata", "source_hash",
            ):
                self.assertNotIn(private_field, loaded["items"][0])
            rules = self.provider.requests[-1].context["context_rules"]
            self.assertTrue(any("Memory status is a workflow state" in rule for rule in rules))
        finally:
            memory.close()

    def test_live_capture_only_persists_reviewable_memory_candidates(self):
        memory = CausalMemoryRuntime()
        try:
            def trusted_scope(conversation_id):
                if conversation_id != "owned-conversation":
                    raise PermissionError("conversation is not owned by authenticated subject")
                return {
                    "subject": "alice", "purpose": "conversation",
                    "tenant_id": "tenant-1", "domain_id": "project-1",
                }

            nlp = NLPSystem(
                provider=self.provider, store=self.store, memory_runtime=memory,
                memory_scope_resolver=trusted_scope,
            )
            # Create a real persisted source turn; capture must bind to it rather
            # than trusting caller-supplied source reference strings.
            nlp.process("owned-conversation", "User stated a project constraint")
            source_turn = next(
                turn for turn in nlp.get_conversation("owned-conversation").turns
                if turn.source == "user_input"
            )
            # Deliberately hostile candidate scope and wildcard ACL must be ignored.
            candidate = MemoryRecord(
                tenant_id="attacker-tenant", domain_id="attacker-domain",
                idempotency_key="turn-candidate", entity_type="FACT",
                content="User stated a project constraint",
                source_refs=("conversation:owned-conversation", f"turn:{source_turn.turn_id}"),
                status="PENDING", allowed_subjects=("*", "mallory"),
                allowed_purposes=("*", "admin"),
            )
            handle = nlp.capture_memory_candidate("owned-conversation", candidate)
            stored = memory.get(
                handle, subject="alice", purpose="conversation",
                tenant_id="tenant-1", domain_id="project-1")
            self.assertEqual(stored["status"], "PENDING")
            self.assertEqual(stored["tenant_id"], "tenant-1")
            self.assertEqual(stored["domain_id"], "project-1")
            self.assertEqual(stored["metadata"]["capture_provenance"]["conversation_id"],
                             "owned-conversation")
            self.assertEqual(stored["metadata"]["capture_provenance"]["conversation_version"], 1)
            with self.assertRaises(PermissionError):
                memory.get(handle, subject="mallory", purpose="admin",
                           tenant_id="tenant-1", domain_id="project-1")
            with self.assertRaises(ValueError):
                nlp.capture_memory_candidate(
                    "owned-conversation",
                    MemoryRecord(
                        tenant_id="tenant-1", domain_id="project-1",
                        idempotency_key="unsafe", entity_type="FACT",
                        content="unverified statement",
                        source_refs=("conversation:owned-conversation",
                                     "turn:not-a-persisted-turn"),
                        status="PENDING",
                    ))
            with self.assertRaises(ValueError):
                nlp.capture_memory_candidate(
                    "owned-conversation",
                    MemoryRecord(
                        tenant_id="tenant-1", domain_id="project-1",
                        idempotency_key="wrong-conversation", entity_type="FACT",
                        content="wrong source", source_refs=("conversation:other",),
                        status="PENDING",
                    ))
            with self.assertRaises(ValueError):
                nlp.capture_memory_candidate("foreign-conversation", candidate)
        finally:
            memory.close()

    def test_live_capture_provenance_works_with_sqlite_conversation_store(self):
        with tempfile.TemporaryDirectory() as directory:
            store = SQLiteConversationStore(str(Path(directory) / "conversations.sqlite"))
            memory = CausalMemoryRuntime()
            try:
                nlp = NLPSystem(
                    provider=self.provider, store=store, memory_runtime=memory,
                    memory_scope_resolver=lambda conversation_id: {
                        "subject": "alice", "purpose": "conversation",
                        "tenant_id": "tenant-1", "domain_id": "project-1",
                    },
                )
                nlp.process("sqlite-capture", "Persisted user statement")
                source_turn = next(
                    turn for turn in nlp.get_conversation("sqlite-capture").turns
                    if turn.source == "user_input"
                )
                handle = nlp.capture_memory_candidate(
                    "sqlite-capture",
                    MemoryRecord(
                        tenant_id="untrusted", domain_id="untrusted",
                        idempotency_key="sqlite-candidate", entity_type="FACT",
                        content="Persisted user statement",
                        source_refs=("conversation:sqlite-capture", f"turn:{source_turn.turn_id}"),
                        status="PENDING",
                    ),
                )
                stored = memory.get(
                    handle, subject="alice", purpose="conversation",
                    tenant_id="tenant-1", domain_id="project-1")
                self.assertEqual(stored["status"], "PENDING")
                self.assertEqual(
                    stored["metadata"]["capture_provenance"]["turn_digests"].keys(),
                    {f"turn:{source_turn.turn_id}"},
                )
            finally:
                memory.close()

    def test_live_capture_rejects_concurrent_conversation_change(self):
        class MutatingStore(InMemoryConversationStore):
            mutate_on_second_load = False
            load_count = 0

            def load(self, conversation_id):
                self.load_count += 1
                if self.mutate_on_second_load and self.load_count == 2:
                    current = super().load(conversation_id)
                    concurrent_turn = ConversationTurn(
                        turn_id="concurrent-append", role="system",
                        content="concurrent append", source="system_notice",
                        created_at="2026-01-02T00:00:00+00:00",
                    )
                    replacement = ConversationState(
                        conversation_id=conversation_id,
                        version=current.version,
                        turns=current.turns + (concurrent_turn,),
                        interpretations=current.interpretations,
                        created_at=current.created_at,
                        updated_at=current.updated_at,
                    )
                    self.save(replacement, expected_version=current.version)
                return super().load(conversation_id)

        memory = CausalMemoryRuntime()
        store = MutatingStore()
        try:
            nlp = NLPSystem(
                provider=self.provider, store=store, memory_runtime=memory,
                memory_scope_resolver=lambda conversation_id: {
                    "subject": "alice", "purpose": "conversation",
                    "tenant_id": "tenant-1", "domain_id": "project-1",
                },
            )
            nlp.process("race-conversation", "source turn")
            user_turn = next(t for t in nlp.get_conversation("race-conversation").turns
                             if t.source == "user_input")
            store.load_count = 0
            store.mutate_on_second_load = True
            candidate = MemoryRecord(
                tenant_id="attacker", domain_id="attacker",
                idempotency_key="race", entity_type="FACT", content="candidate",
                source_refs=("conversation:race-conversation", f"turn:{user_turn.turn_id}"),
                status="PENDING",
            )
            with self.assertRaises(ValueError):
                nlp.capture_memory_candidate("race-conversation", candidate)
            self.assertEqual(memory.stats(tenant_id="tenant-1", domain_id="project-1")["ACTIVE"], 0)
        finally:
            memory.close()

    def test_context_budget_evicts_low_priority_memory_before_recent_turns(self):
        nlp = NLPSystem(
            provider=self.provider, store=self.store,
            config=NLPConfig(context_turn_limit=8, context_char_limit=3000),
        )
        state = ConversationState(
            conversation_id="c-memory-budget",
            turns=(ConversationTurn(
                turn_id="recent-user", role="user", content="KEEP_RECENT_DIALOGUE " * 12,
                source="user_input", created_at="2026-01-01T00:00:00Z"),),
        )
        memory_context = {
            "status": "loaded",
            "items": [
                {"memory_id": "high-priority", "version": 1,
                 "priority": 0.99, "content": "HIGH " + "x" * 650},
                {"memory_id": "low-priority", "version": 1,
                 "priority": 0.10, "content": "LOW " + "y" * 650},
            ],
            "handles": [
                {"memory_id": "high-priority", "version": 1},
                {"memory_id": "low-priority", "version": 1},
            ],
            "candidate_count": 2, "tokens_used": 400,
            "cache_hits": 0, "omitted_due_to_budget": 0,
        }
        context = nlp._context(state, memory_context=memory_context)
        retained = context["retrieved_memory"]
        self.assertEqual([x["memory_id"] for x in retained["items"]], ["high-priority"])
        self.assertEqual([x["memory_id"] for x in retained["handles"]], ["high-priority"])
        self.assertEqual(retained["omitted_due_to_context_budget"], 1)
        self.assertEqual(retained["retrieval_tokens_used"], 400)
        self.assertEqual(retained["tokens_used_scope"],
                         "model_visible_memory_projection_before_context_eviction")
        self.assertEqual(context["recent_turns"][0]["turn_id"], "recent-user")
        self.assertTrue(context["context_truncated"])
        self.assertEqual(
            context["context_loss_manifest"]["character_budget"]["dropped_memory_count"], 1)

    def test_context_budget_can_evict_all_memory_without_dropping_current_dialogue(self):
        nlp = NLPSystem(
            provider=self.provider, store=self.store,
            config=NLPConfig(context_turn_limit=8, context_char_limit=2600),
        )
        state = ConversationState(
            conversation_id="c-memory-budget-all",
            turns=(ConversationTurn(
                turn_id="recent-user", role="user", content="KEEP_THIS_TURN",
                source="user_input", created_at="2026-01-01T00:00:00Z"),),
        )
        memory_context = {
            "status": "loaded",
            "items": [{"memory_id": "large-memory", "version": 1,
                       "priority": 0.5, "content": "z" * 4000}],
            "handles": [{"memory_id": "large-memory", "version": 1}],
            "candidate_count": 1, "tokens_used": 500,
            "cache_hits": 0, "omitted_due_to_budget": 0,
        }
        context = nlp._context(state, memory_context=memory_context)
        self.assertEqual(context["retrieved_memory"]["items"], [])
        self.assertEqual(context["retrieved_memory"]["handles"], [])
        self.assertEqual(context["recent_turns"][0]["content"], "KEEP_THIS_TURN")
        self.assertEqual(
            context["retrieved_memory"]["omitted_due_to_context_budget"], 1)

    def test_memory_runtime_requires_explicit_scope_resolver(self):
        memory = CausalMemoryRuntime()
        try:
            with self.assertRaises(ValueError):
                NLPSystem(provider=self.provider, store=self.store, memory_runtime=memory)
        finally:
            memory.close()

    def test_multi_turn_context_is_carried_with_provenance(self):
        first = self.nlp.process("c-1", "员工 E-100 属于销售部")
        second = self.nlp.process("c-1", "不对，他现在属于市场部")
        self.assertEqual(first["conversation_version"], 1)
        self.assertEqual(second["conversation_version"], 2)
        request = self.provider.requests[1]
        context = request.context
        # The current utterance is supplied as request.text and also marked in
        # recent_turns for grounding; it is never eligible as a prior target.
        self.assertEqual(request.text, "不对，他现在属于市场部")
        self.assertEqual(len(context["recent_turns"]), 2)
        self.assertEqual(context["recent_turns"][0]["source"], "user_input")
        self.assertEqual(context["recent_turns"][0]["content"], "员工 E-100 属于销售部")
        self.assertFalse(context["recent_turns"][0]["is_current"])
        self.assertEqual(context["recent_turns"][1]["content"], "不对，他现在属于市场部")
        self.assertTrue(context["recent_turns"][1]["is_current"])
        self.assertEqual(second["epistemic_status"], "candidate_not_verified_fact")
        self.assertEqual(second["semantic_frame"]["discourse_updates"][0]["update_type"], "correct")
        self.assertEqual(
            second["semantic_frame"]["discourse_updates"][0]["target_turn_id"],
            first["turn_id"])
        self.assertFalse(second["world_state_mutated"])

    def test_prior_correction_events_remain_visible_as_unapplied_candidates(self):
        first = self.nlp.process("c-correction", "员工 E-100 属于销售部")
        second = self.nlp.process("c-correction", "不对，他现在属于市场部")
        third = self.nlp.process("c-correction", "那他现在属于哪里？")
        context = self.provider.requests[2].context
        self.assertTrue(any(
            "append-only unverified proposals" in rule
            and "never as already-applied state" in rule
            for rule in context["context_rules"]))
        prior = context["prior_interpretation_candidates"]
        correction = next(item for item in prior
                          if item["turn_id"] == second["turn_id"])
        self.assertEqual(correction["semantic_frame"]["discourse_updates"][0]["new_value"],
                         "市场部")
        self.assertEqual(correction["epistemic_status"], "candidate_not_verified_fact")
        self.assertEqual(third["conversation_version"], 3)
        self.assertFalse(third["world_state_mutated"])

    def test_discourse_update_ledger_survives_interpretation_window_eviction(self):
        first = self.nlp.process("c-ledger", "员工 E-100 属于销售部")
        correction = self.nlp.process("c-ledger", "不对，他现在属于市场部")
        for index in range(10):
            self.nlp.process("c-ledger", f"继续补充普通对话内容 {index}")
        context = self.provider.requests[-1].context
        # The detailed interpretation window is intentionally limited to eight,
        # but the compact update ledger preserves the correction event separately.
        self.assertNotIn(
            correction["turn_id"],
            [item["turn_id"] for item in context["prior_interpretation_candidates"]],
        )
        events = context["discourse_update_ledger"]
        event = next(
            item for item in events
            if item["source_turn_id"] == correction["turn_id"]
        )
        self.assertEqual(event["source_interpretation_id"], correction["interpretation_id"])
        self.assertEqual(event["update"]["target_turn_id"], first["turn_id"])
        self.assertEqual(event["update"]["new_value"], "市场部")
        self.assertFalse(event["applied"])
        self.assertEqual(event["epistemic_status"], "candidate_not_verified_fact")

    def test_discourse_ledger_validates_existing_user_target(self):
        state = ConversationState(
            conversation_id="c-valid-target",
            turns=(
                ConversationTurn(
                    turn_id="user-turn-1", role="user", content="员工 E-100 属于销售部",
                    source="user_input", created_at="2026-01-01T00:00:00Z"),
                ConversationTurn(
                    turn_id="assistant-turn-1", role="assistant", content="收到",
                    source="model_candidate", created_at="2026-01-01T00:00:01Z"),
                ConversationTurn(
                    turn_id="user-turn-2", role="user", content="更正为市场部",
                    source="user_input", created_at="2026-01-01T00:00:02Z"),
            ),
            interpretations=(CandidateInterpretation(
                interpretation_id="interp-correction", turn_id="user-turn-2",
                status="semantic_frame_drafted",
                semantic_frame={"discourse_updates": [{
                    "update_type": "correct", "target_turn_id": "user-turn-1",
                    "target_field": "department", "previous_value": "销售部",
                    "new_value": "市场部",
                }]},
                semantic_graph=None, audit_digest=None,
                created_at="2026-01-01T00:00:03Z"),),
        )
        event = self.nlp._context(state)["discourse_update_ledger"][0]
        self.assertEqual(
            event["target_validation"]["status"], "resolved_user_turn")
        self.assertEqual(event["target_validation"]["target_role"], "user")
        self.assertEqual(event["target_validation"]["target_source"], "user_input")
        self.assertFalse(event["applied"])

    def test_discourse_ledger_marks_missing_target_as_unresolved(self):
        state = ConversationState(
            conversation_id="c-missing-target",
            turns=(ConversationTurn(
                turn_id="user-turn", role="user", content="查询员工部门",
                source="user_input", created_at="2026-01-01T00:00:00Z"),),
            interpretations=(CandidateInterpretation(
                interpretation_id="interp-no-target", turn_id="user-turn",
                status="semantic_frame_drafted",
                semantic_frame={"discourse_updates": [{
                    "update_type": "retract", "target_field": "department",
                }]},
                semantic_graph=None, audit_digest=None,
                created_at="2026-01-01T00:00:01Z"),),
        )
        event = self.nlp._context(state)["discourse_update_ledger"][0]
        self.assertEqual(
            event["target_validation"]["status"], "target_not_specified")
        self.assertFalse(event["applied"])

    def test_discourse_ledger_marks_unknown_target_turn_as_untrusted(self):
        state = ConversationState(
            conversation_id="c-invalid-target",
            turns=(ConversationTurn(
                turn_id="turn-known", role="user", content="员工属于销售部",
                source="user_input", created_at="2026-01-01T00:00:00Z"),),
            interpretations=(CandidateInterpretation(
                interpretation_id="interp-correction", turn_id="turn-known",
                status="semantic_frame_drafted",
                semantic_frame={"discourse_updates": [{
                    "update_type": "correct", "target_turn_id": "hallucinated-turn",
                    "target_field": "department", "new_value": "市场部",
                }]},
                semantic_graph=None, audit_digest=None,
                created_at="2026-01-01T00:00:01Z"),),
        )
        context = self.nlp._context(state)
        event = context["discourse_update_ledger"][0]
        self.assertEqual(event["target_validation"]["status"], "unknown_target_turn")
        self.assertFalse(event["applied"])
        self.assertEqual(
            event["epistemic_status"], "candidate_not_verified_fact")
        self.assertTrue(any(
            "unknown, non-user, or non-prior targets must not supersede" in rule
            for rule in context["context_rules"]))

    def test_discourse_ledger_rejects_future_user_target(self):
        state = ConversationState(
            conversation_id="c-future-target",
            turns=(
                ConversationTurn(
                    turn_id="source-user-turn", role="user", content="先说销售部",
                    source="user_input", created_at="2026-01-01T00:00:00Z"),
                ConversationTurn(
                    turn_id="future-user-turn", role="user", content="后来补充市场部",
                    source="user_input", created_at="2026-01-01T00:00:02Z"),
            ),
            interpretations=(CandidateInterpretation(
                interpretation_id="interp-future-target", turn_id="source-user-turn",
                status="semantic_frame_drafted",
                semantic_frame={"discourse_updates": [{
                    "update_type": "correct", "target_turn_id": "future-user-turn",
                    "target_field": "department", "new_value": "研发部",
                }]},
                semantic_graph=None, audit_digest=None,
                created_at="2026-01-01T00:00:01Z"),),
        )
        event = self.nlp._context(state)["discourse_update_ledger"][0]
        self.assertEqual(
            event["target_validation"]["status"], "target_not_prior_user_turn")
        self.assertFalse(event["applied"])

    def test_discourse_ledger_marks_assistant_target_as_non_user(self):
        state = ConversationState(
            conversation_id="c-assistant-target",
            turns=(ConversationTurn(
                turn_id="assistant-turn", role="assistant", content="建议查询销售部",
                source="model_candidate", created_at="2026-01-01T00:00:00Z"),),
            interpretations=(CandidateInterpretation(
                interpretation_id="interp-correction", turn_id="assistant-turn",
                status="semantic_frame_drafted",
                semantic_frame={"discourse_updates": [{
                    "update_type": "correct", "target_turn_id": "assistant-turn",
                    "target_field": "department", "new_value": "市场部",
                }]},
                semantic_graph=None, audit_digest=None,
                created_at="2026-01-01T00:00:01Z"),),
        )
        event = self.nlp._context(state)["discourse_update_ledger"][0]
        self.assertEqual(
            event["target_validation"]["status"], "target_is_not_user_input")
        self.assertEqual(event["target_validation"]["target_role"], "assistant")
        self.assertFalse(event["applied"])

    def test_prior_model_interpretations_are_labelled_candidates(self):
        self.nlp.process("c-2", "查询员工 E-100")
        self.nlp.process("c-2", "他在哪个部门？")
        context = self.provider.requests[1].context
        self.assertEqual(
            context["prior_interpretation_candidates"][0]["epistemic_status"],
            "candidate_not_verified_fact")

    def test_saturated_interpretation_retention_marks_context_incomplete(self):
        provider = ContextAwareMock()
        nlp = NLPSystem(
            provider=provider,
            store=InMemoryConversationStore(),
            config=NLPConfig(
                context_turn_limit=16,
                context_char_limit=12000,
                max_interpretations=2,
            ),
        )
        nlp.process("c-retention", "第一轮用户信息")
        nlp.process("c-retention", "第二轮用户信息")
        nlp.process("c-retention", "第三轮用户信息")
        context = provider.requests[2].context
        self.assertTrue(context["interpretation_history_saturated"])
        self.assertTrue(context["context_truncated"])
        self.assertEqual(
            context["context_continuity_status"],
            "incomplete_requires_clarification",
        )
        self.assertTrue(
            context["context_loss_manifest"]["character_budget"]
            ["interpretation_history_saturated"]
        )

    def test_optimistic_version_prevents_lost_update(self):
        self.nlp.process("c-3", "第一轮")
        with self.assertRaises(ConversationConflict):
            self.nlp.process("c-3", "过期客户端的第二轮", expected_version=0)

    def test_assistant_draft_is_retained_as_non_factual_context(self):
        class AssistantProvider:
            def generate_intent_draft(self, request):
                return ProviderResponse(
                    provider="mock", model="assistant-test", model_version="1",
                    intent_draft={
                        "operation_hint": "clarify", "arguments": {},
                        "user_goal": "继续对话", "response_draft": "我理解为查询员工部门，请确认。",
                        "entities": [], "relations": [], "constraints": [],
                        "temporal_context": [], "coreferences": [],
                        "ambiguities": [], "clarification_questions": [],
                    })

        nlp = NLPSystem(provider=AssistantProvider(), store=InMemoryConversationStore())
        nlp.process("c-assistant", "帮我查一下员工部门")
        state = nlp.get_conversation("c-assistant")
        self.assertEqual(len(state.turns), 2)
        self.assertEqual(state.turns[1].role, "assistant")
        self.assertEqual(state.turns[1].source, "model_candidate")
        self.assertIn("请确认", state.turns[1].content)

    def test_request_id_is_idempotent_and_rejects_changed_payload(self):
        first = self.nlp.process("c-idem", "查询员工 E-100", request_id="request-1")
        repeated = self.nlp.process(
            "c-idem", "查询员工 E-100", request_id="request-1", expected_version=0)
        self.assertEqual(first, repeated)
        self.assertEqual(len(self.provider.requests), 1)
        self.assertEqual(self.nlp.get_conversation("c-idem").version, 1)
        with self.assertRaises(ValueError):
            self.nlp.process("c-idem", "删除员工 E-100", request_id="request-1")

    def test_sqlite_store_survives_reconstruction_and_deduplicates_requests(self):
        with tempfile.TemporaryDirectory() as temp:
            path = str(Path(temp) / "conversations.sqlite3")
            first_provider = ContextAwareMock()
            first_nlp = NLPSystem(
                provider=first_provider, store=SQLiteConversationStore(path))
            first = first_nlp.process(
                "durable-c1", "员工 E-100 属于销售部", request_id="durable-request-1")
            # Simulate a process restart: new adapter and new NLPSystem instance.
            second_provider = ContextAwareMock()
            second_nlp = NLPSystem(
                provider=second_provider, store=SQLiteConversationStore(path))
            repeated = second_nlp.process(
                "durable-c1", "员工 E-100 属于销售部", request_id="durable-request-1")
            self.assertEqual(first, repeated)
            self.assertEqual(len(second_provider.requests), 0)
            next_result = second_nlp.process(
                "durable-c1", "他现在属于哪个部门？", request_id="durable-request-2")
            self.assertEqual(next_result["conversation_version"], 2)
            self.assertEqual(
                second_provider.requests[0].context["recent_turns"][0]["content"],
                "员工 E-100 属于销售部")
            reloaded = SQLiteConversationStore(path).load("durable-c1")
            self.assertEqual(reloaded.version, 2)
            self.assertEqual(len(reloaded.turns), 2)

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
            config=NLPConfig(context_turn_limit=20, context_char_limit=700))
        # A 700-character envelope cannot preserve the current user turn plus
        # the minimum safety metadata. The runtime must fail closed rather than
        # return an over-budget or safety-stripped provider context.
        with self.assertRaisesRegex(NLPSystemError, "context_char_limit is too small"):
            nlp.process("c-5", "第一轮" * 100)
        self.assertEqual(self.provider.requests, [])
        self.assertEqual(context["context_continuity_status"], "incomplete_requires_clarification")
        self.assertEqual(context["recent_turns"][-1]["content"], "第二轮")
        character_loss = context["context_loss_manifest"]["character_budget"]
        self.assertGreater(character_loss["dropped_turn_count"], 0)
        self.assertEqual(len(character_loss["dropped_ids_sha256"]), 64)
        self.assertTrue(result["requires_clarification"])
        encoded_context = json.dumps(context, ensure_ascii=False,
                                     separators=(",", ":"))
        self.assertLessEqual(len(encoded_context), 700)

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


    def test_persisted_conversation_turns_are_append_only_for_both_stores(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            stores = [
                InMemoryConversationStore(),
                SQLiteConversationStore(str(Path(temp_dir) / "conversation.sqlite")),
            ]
            for index, store in enumerate(stores):
                conversation_id = f"append-only-{index}"
                original = ConversationTurn(
                    turn_id=f"turn-{index}", role="user", content="immutable source",
                    source="user_input", created_at="2026-01-01T00:00:00+00:00",
                )
                store.save(
                    ConversationState(conversation_id=conversation_id, turns=(original,)),
                    expected_version=0,
                )
                with self.assertRaisesRegex(ValueError, "append-only"):
                    store.save(
                        ConversationState(conversation_id=conversation_id, turns=()),
                        expected_version=1,
                    )
                with self.assertRaisesRegex(ValueError, "append-only"):
                    changed = ConversationTurn(
                        turn_id=original.turn_id, role="user", content="rewritten source",
                        source="user_input", created_at=original.created_at,
                    )
                    store.save(
                        ConversationState(conversation_id=conversation_id, turns=(changed,)),
                        expected_version=1,
                    )
                self.assertEqual(store.load(conversation_id).turns, (original,))



if __name__ == "__main__":
    unittest.main()
