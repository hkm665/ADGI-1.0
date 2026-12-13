import tempfile
import unittest
from pathlib import Path

from adgi.cognition import CognitiveStateStore
from adgi.language_provider import ProviderResponse, configure_language_provider
from adgi.nlp_memory_bridge import (NLPMemoryBridgeError, record_nlp_candidate,
                                    retrieve_nlp_memory_candidates)


class NLPMemoryBridgeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.store = CognitiveStateStore(Path(self.temp.name) / "cognition.json")
        self.kwargs = {
            "conversation_id": "conversation-1",
            "turn_id": "turn-1",
            "interpretation_id": "interpretation-1",
            "raw_text": "员工 E-100 属于销售部",
            "semantic_frame": {
                "operation_hint": "query",
                "user_goal": "查询员工所属部门",
                "entities": [{"type": "employee", "value": "E-100"}],
            },
            "provider": "openai-compatible",
            "model": "test-model",
            "prompt_version": "adgi-nlp-system-v1",
            "scope": {"tenant": "tenant-A", "domain": "hr"},
        }

    def tearDown(self):
        self.temp.cleanup()

    def test_candidate_is_persisted_in_existing_cognitive_ledger(self):
        result = record_nlp_candidate(self.store, **self.kwargs)
        snapshot = self.store.snapshot()
        claim = snapshot["claims"][result["claim_id"]]
        evidence = snapshot["evidence"][result["evidence_id"]]
        self.assertEqual(result["status"], "recorded")
        self.assertEqual(claim["status"], "candidate")
        self.assertEqual(claim["scope"], {"tenant": "tenant-A", "domain": "hr"})
        self.assertEqual(claim["evidence_ids"], [result["evidence_id"]])
        self.assertIn("model_generated_candidate_not_verified_fact", evidence["content"])
        self.assertIn("interpretation-1", evidence["content"])
        self.assertFalse(result["automatic_validation"])

    def test_repeated_interpretation_is_idempotent(self):
        first = record_nlp_candidate(self.store, **self.kwargs)
        second = record_nlp_candidate(self.store, **self.kwargs)
        self.assertEqual(first["evidence_id"], second["evidence_id"])
        self.assertEqual(first["claim_id"], second["claim_id"])
        self.assertEqual(second["status"], "already_recorded")
        snapshot = self.store.snapshot()
        self.assertEqual(len(snapshot["evidence"]), 1)
        self.assertEqual(len(snapshot["claims"]), 1)

    def test_runtime_capability_records_candidate_in_existing_store(self):
        from adgi.capability_registry import CAPABILITIES
        payload = dict(self.kwargs)
        payload["cognitive_state_path"] = str(Path(self.temp.name) / "runtime-cognition.json")
        handler = CAPABILITIES["nlp_candidate_record"][0]
        result = handler(payload)
        self.assertEqual(result["status"], "recorded")
        self.assertEqual(result["memory_store"], "existing_cognitive_state_store")
        self.assertEqual(result["dispatch_authority"], "none")
        persisted = CognitiveStateStore(payload["cognitive_state_path"]).snapshot()
        self.assertEqual(persisted["claims"][result["claim_id"]]["status"], "candidate")

    def test_nlp_runtime_can_persist_candidate_into_existing_cognitive_ledger(self):
        class Provider:
            def __init__(self):
                self.requests = []

            def generate_intent_draft(self, request):
                self.requests.append(request)
                return ProviderResponse(
                    provider="mock-provider", model="mock-model", model_version="test-1",
                    intent_draft={
                        "operation_hint": "query",
                        "arguments": {},
                        "user_goal": "查询员工所属部门",
                        "speech_act": "question",
                        "entities": [{"type": "employee", "value": "E-100"}],
                        "relations": [], "constraints": [], "temporal_context": [],
                        "coreferences": [], "ambiguities": [],
                        "clarification_questions": [],
                    })

        from adgi.capability_registry import CAPABILITIES
        path = Path(self.temp.name) / "nlp-runtime-cognition.json"
        conversation_path = Path(self.temp.name) / "conversations.sqlite3"
        provider = Provider()
        configure_language_provider(provider)
        try:
            handler = CAPABILITIES["nlp_system_process"][0]
            result = handler({
                "conversation_id": "integrated-conversation",
                "text": "员工 E-100 属于哪个部门？",
                "request_id": "runtime-request-1",
                "conversation_db_path": str(conversation_path),
                "cognitive_state_path": str(path),
                "scope": {"tenant": "tenant-A", "domain": "hr"},
            })
            next_result = handler({
                "conversation_id": "integrated-conversation",
                "text": "他现在在哪个部门？",
                "request_id": "runtime-request-2",
                "conversation_db_path": str(conversation_path),
                "cognitive_state_path": str(path),
                "scope": {"tenant": "tenant-A", "domain": "hr"},
            })
        finally:
            configure_language_provider(None)
        self.assertEqual(result["status"], "semantic_frame_drafted")
        self.assertEqual(result["memory_record"]["status"], "recorded")
        self.assertEqual(result["memory_record"]["claim_status"], "candidate")
        self.assertEqual(result["runtime_store_scope"], "durable_sqlite")
        self.assertEqual(next_result["conversation_version"], 2)
        self.assertEqual(
            provider.requests[1].context["recent_turns"][0]["content"],
            "员工 E-100 属于哪个部门？")
        persisted = CognitiveStateStore(path).snapshot()
        self.assertEqual(len(persisted["claims"]), 2)
        self.assertTrue(all(item["status"] == "candidate"
                            for item in persisted["claims"].values()))

    def test_idempotent_interpretation_cannot_change_scope(self):
        record_nlp_candidate(self.store, **self.kwargs)
        kwargs = dict(self.kwargs)
        kwargs["scope"] = {"tenant": "tenant-B", "domain": "hr"}
        with self.assertRaises(NLPMemoryBridgeError):
            record_nlp_candidate(self.store, **kwargs)

    def test_candidate_claim_is_not_returned_as_reusable_knowledge(self):
        record_nlp_candidate(self.store, **self.kwargs)
        result = retrieve_nlp_memory_candidates(
            self.store, query="员工 E-100 销售部", target_scope={"tenant": "tenant-A"})
        self.assertEqual(result["retrieval_method"], "deterministic_lexical_overlap")
        self.assertFalse(result["semantic_similarity_available"])
        self.assertEqual(result["returned_count"], 0)
        self.assertTrue(result["transfer_requires_current_task_revalidation"])

    def test_runtime_memory_retrieval_capability_uses_existing_store(self):
        from adgi.capability_registry import CAPABILITIES
        path = Path(self.temp.name) / "retrieval-cognition.json"
        store = CognitiveStateStore(path)
        store.add_evidence("ev-validated", "employee E-100 belongs to sales department",
                           "independent audit", "audit-A")
        store.add_claim("claim-validated", "Employee E-100 belongs to sales department",
                        ["ev-validated"], scope={"tenant": "tenant-A"})
        store.set_claim_status("claim-validated", "validated", "reviewed evidence")
        handler = CAPABILITIES["nlp_memory_retrieve"][0]
        result = handler({
            "cognitive_state_path": str(path),
            "query": "employee E-100 sales department",
            "target_scope": {"tenant": "tenant-A"},
        })
        self.assertEqual(result["memory_store"], "existing_cognitive_state_store")
        self.assertEqual(result["dispatch_authority"], "none")
        self.assertEqual(result["returned_count"], 1)
        self.assertEqual(result["results"][0]["claim_id"], "claim-validated")

    def test_invalid_frame_is_rejected(self):
        kwargs = dict(self.kwargs)
        kwargs["semantic_frame"] = {}
        with self.assertRaises(NLPMemoryBridgeError):
            record_nlp_candidate(self.store, **kwargs)

    def test_revised_candidate_identity_is_not_silently_overwritten(self):
        record_nlp_candidate(self.store, **self.kwargs)
        kwargs = dict(self.kwargs)
        kwargs["semantic_frame"] = {"operation_hint": "delete"}
        # Same interpretation ID is immutable: an altered payload cannot silently
        # be treated as the original successful write.
        with self.assertRaises(NLPMemoryBridgeError):
            record_nlp_candidate(self.store, **kwargs)


if __name__ == "__main__":
    unittest.main()
