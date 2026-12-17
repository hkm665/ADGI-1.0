import unittest
from types import SimpleNamespace
from unittest.mock import patch

try:
    import torch
except ImportError:
    torch = None

from adgi.foundation_retrieval import FoundationRetrievalHit
from adgi.native_evidence import EvidenceRecord
from adgi.native_evidence_answerer import NativeTransformerEvidenceAnswerer
from adgi.native_rag import NativeEvidenceRAGPipeline
from adgi.nlp_system import NLPSystem, NLPSystemError


class StubRetriever:
    def __init__(self, hits):
        self.hits = hits
        self.last_kwargs = None

    def __call__(self, **kwargs):
        self.last_kwargs = kwargs
        return self.hits


@unittest.skipIf(torch is None, "PyTorch optional dependency not installed")
class NativeEvidenceRAGTests(unittest.TestCase):
    def setUp(self):
        self.tokenizer = __import__(
            "adgi.native_transformer", fromlist=["ByteTokenizer"]
        ).ByteTokenizer()
        self.model = self.FakeModel(self.tokenizer)
        self.calls = []

        def authorize(record):
            self.calls.append(record.record_id)
            return True

        self.authorize = authorize
        self.evidence = EvidenceRecord(
            record_id="foundation-1",
            content="Feature X is supported in version 4.2.",
            source_ref="https://example.invalid/docs/feature-x",
            domain="software",
            verification_status="verified",
            observed_at="2026-12-17T00:00:00Z",
            version="4.2",
        )
        self.hit = FoundationRetrievalHit(
            evidence=self.evidence, score=0.91, topic="feature-x",
            task_type="configuration",
        )
        self.retriever = StubRetriever([self.hit])
        self.answerer = NativeTransformerEvidenceAnswerer(
            self.model,
            tokenizer=self.tokenizer,
            max_new_tokens=64,
            as_of="2026-12-17T01:00:00Z",
            authorization_check=self.authorize,
        )

    class FakeModel:
        def __init__(self, tokenizer):
            self.anchor = torch.nn.Parameter(torch.zeros(1))
            self.config = SimpleNamespace(max_seq_len=2048)
            self.tokenizer = tokenizer
            self.last_generation_kwargs = None

        def parameters(self):
            return iter((self.anchor,))

        def generate(self, input_ids, **kwargs):
            self.last_generation_kwargs = kwargs
            answer = torch.tensor(
                [self.tokenizer.encode(
                    "The approved evidence supports feature X.",
                    add_bos=False, add_eos=False,
                )],
                dtype=torch.long,
                device=input_ids.device,
            )
            return torch.cat((input_ids, answer), dim=1)

    def pipeline(self, retriever=None, authorize=None):
        return NativeEvidenceRAGPipeline(
            retriever or self.retriever,
            self.answerer,
            domain="software",
            trusted_scope={"tenant_id": "tenant-a", "subject": "user-a"},
            authorize_evidence=authorize or self.authorize,
        )

    def test_retrieval_is_authorized_then_consumed_by_native_answerer(self):
        result = self.pipeline().answer(
            "Does feature X work?", knowledge_kind="capability",
            entities=["feature X"], limit=3,
        )
        self.assertEqual(result["status"], "answer_candidate_generated")
        self.assertIn("supports feature X", result["answer_text"])
        self.assertEqual(result["retrieval"]["hit_count"], 1)
        self.assertEqual(result["retrieval"]["hits"][0]["record_id"], "foundation-1")
        self.assertTrue(result["independent_answer_verification_required"])
        self.assertFalse(result["external_capability_dispatch"])
        self.assertFalse(result["world_state_mutated"])
        self.assertEqual(self.calls, ["foundation-1", "foundation-1"])
        self.assertIsNotNone(self.model.last_generation_kwargs["context_input_ids"])
        self.assertTrue(self.retriever.last_kwargs["authorization_required"])
        self.assertEqual(
            self.retriever.last_kwargs["trusted_scope"],
            {"tenant_id": "tenant-a", "subject": "user-a"},
        )

    def test_denied_record_never_reaches_model_generation(self):
        calls = []

        def deny(record):
            calls.append(record.record_id)
            return False

        answerer = NativeTransformerEvidenceAnswerer(
            self.model, tokenizer=self.tokenizer,
            authorization_check=deny,
            as_of="2026-12-17T01:00:00Z",
        )
        pipeline = NativeEvidenceRAGPipeline(
            self.retriever, answerer, domain="software",
            trusted_scope={"tenant_id": "tenant-a"},
            authorize_evidence=deny,
        )
        with self.assertRaises(PermissionError):
            pipeline.answer("Does feature X work?", knowledge_kind="capability")
        self.assertEqual(calls, ["foundation-1"])
        self.assertIsNone(self.model.last_generation_kwargs)

    def test_empty_retrieval_is_explicit_and_does_not_claim_evidence(self):
        result = self.pipeline(retriever=StubRetriever([])).answer(
            "Can feature Y be used?", knowledge_kind="capability",
        )
        self.assertEqual(result["status"], "no_evidence_answer_candidate")
        self.assertEqual(result["retrieval"]["hit_count"], 0)
        self.assertEqual(self.calls, [])
        self.assertTrue(result["independent_answer_verification_required"])
        self.assertIsNotNone(self.model.last_generation_kwargs["context_input_ids"])

    def test_nlp_system_exposes_the_host_configured_evidence_pipeline(self):
        pipeline = self.pipeline()
        system = NLPSystem(provider=object(), evidence_pipeline=pipeline)
        result = system.answer_with_evidence(
            "Does feature X work?", knowledge_kind="capability",
            entities=["feature X"], limit=2,
        )
        self.assertEqual(result["status"], "answer_candidate_generated")
        self.assertEqual(result["retrieval"]["hit_count"], 1)

    def test_nlp_system_fails_closed_when_evidence_pipeline_is_not_configured(self):
        system = NLPSystem(provider=object())
        with self.assertRaisesRegex(NLPSystemError, "not configured"):
            system.answer_with_evidence(
                "Does feature X work?", knowledge_kind="capability",
            )

    def test_checkpoint_factory_loads_native_answerer_with_host_acl(self):
        with patch(
            "adgi.native_evidence_answerer.NativeTransformerEvidenceAnswerer.from_checkpoint",
            return_value=self.answerer,
        ) as load:
            pipeline = NativeEvidenceRAGPipeline.from_checkpoint(
                self.retriever,
                "native-base.pt",
                domain="software",
                trusted_scope={"tenant_id": "tenant-a"},
                authorize_evidence=self.authorize,
                device="cpu",
                max_new_tokens=96,
            )
        self.assertIs(pipeline.answerer, self.answerer)
        load.assert_called_once_with(
            "native-base.pt",
            device="cpu",
            max_new_tokens=96,
            authorization_check=self.authorize,
        )

    def test_same_authorization_callback_is_required(self):
        def different_callback(record):
            return True

        with self.assertRaisesRegex(ValueError, "identical authorization callback"):
            self.pipeline(authorize=different_callback)

    def test_duplicate_retrieval_records_fail_closed(self):
        with self.assertRaisesRegex(ValueError, "duplicate evidence"):
            self.pipeline(retriever=StubRetriever([self.hit, self.hit])).answer(
                "Does feature X work?", knowledge_kind="capability",
            )


if __name__ == "__main__":
    unittest.main()
