import tempfile
import unittest
from pathlib import Path

from adgi.cognition import CognitiveStateStore
from adgi.nlp_memory_bridge import NLPMemoryBridgeError, record_nlp_candidate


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
