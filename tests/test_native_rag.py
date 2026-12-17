import hashlib
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

try:
    import torch
except ImportError:
    torch = None

from adgi.native_evidence_prompt import EVIDENCE_ANSWER_PROMPT_TEMPLATE_SHA256

from adgi.foundation_retrieval import FoundationRetrievalHit
from adgi.native_evidence import EvidenceRecord, build_evidence_context
from adgi.native_evidence_answerer import NativeTransformerEvidenceAnswerer
from adgi.native_rag import NativeEvidenceRAGError, NativeEvidenceRAGPipeline
from adgi.nlp_system import NLPSystem, NLPSystemError

if torch is not None:
    class LongContextFakeModel(torch.nn.Module):
        def __init__(self, tokenizer):
            super().__init__()
            self.anchor = torch.nn.Parameter(torch.zeros(1))
            self.token_embedding = torch.nn.Embedding(260, 4)
            self.layers = torch.nn.ModuleList([torch.nn.Identity() for _ in range(48)])
            self.config = SimpleNamespace(
                max_seq_len=2048, n_layers=48, d_model=4,
                enable_lcsi=False, vocab_size=260,
            )
            self.tokenizer = tokenizer
            self.forward_calls = 0

        def forward(self, input_ids, **kwargs):
            self.forward_calls += 1
            hidden = self.token_embedding(input_ids)
            for layer in self.layers:
                hidden = layer(hidden)
            return {"hidden_states": hidden}

        def generate(self, input_ids, **kwargs):
            answer = torch.tensor(
                [self.tokenizer.encode(
                    "The approved source supports feature X.",
                    add_bos=False, add_eos=False,
                )],
                dtype=torch.long,
                device=input_ids.device,
            )
            return torch.cat((input_ids, answer), dim=1)
else:
    class LongContextFakeModel:
        pass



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
            allow_unqualified_answerer=True,
        )

    def test_direct_pipeline_constructor_requires_explicit_unqualified_opt_in(self):
        with self.assertRaisesRegex(NativeEvidenceRAGError, "direct pipeline construction is unqualified"):
            NativeEvidenceRAGPipeline(
                self.retriever,
                self.answerer,
                domain="software",
                trusted_scope={"tenant_id": "tenant-a", "subject": "user-a"},
                authorize_evidence=self.authorize,
            )
        pipeline = NativeEvidenceRAGPipeline(
            self.retriever,
            self.answerer,
            domain="software",
            trusted_scope={"tenant_id": "tenant-a", "subject": "user-a"},
            authorize_evidence=self.authorize,
            allow_unqualified_answerer=True,
        )
        self.assertEqual(pipeline.answerer_qualification_status, "unqualified_smoke_only")

    def test_retrieval_is_authorized_then_consumed_by_native_answerer(self):
        result = self.pipeline().answer(
            "Does feature X work?", knowledge_kind="capability",
            entities=["feature X"], limit=3,
        )
        self.assertEqual(result["status"], "answer_candidate_generated")
        self.assertEqual(result["answerer_qualification_status"], "unqualified_smoke_only")
        self.assertIn("supports feature X", result["answer_text"])
        self.assertEqual(result["retrieval"]["hit_count"], 1)
        self.assertEqual(result["retrieval"]["hits"][0]["record_id"], "foundation-1")
        self.assertTrue(result["independent_answer_verification_required"])
        self.assertFalse(result["external_capability_dispatch"])
        self.assertFalse(result["world_state_mutated"])
        self.assertEqual(self.calls, ["foundation-1", "foundation-1", "foundation-1"])
        self.assertIsNotNone(self.model.last_generation_kwargs["context_input_ids"])
        self.assertTrue(self.retriever.last_kwargs["authorization_required"])
        self.assertEqual(
            self.retriever.last_kwargs["trusted_scope"],
            {"tenant_id": "tenant-a", "subject": "user-a"},
        )


    def test_rag_selects_whole_evidence_records_within_context_budget(self):
        large = EvidenceRecord(
            record_id="oversized",
            content="X" * 1900,
            source_ref="https://example.invalid/large",
            domain="software",
            verification_status="candidate",
        )
        small = EvidenceRecord(
            record_id="fits",
            content="Feature X is supported in version 4.2.",
            source_ref="https://example.invalid/small",
            domain="software",
            verification_status="verified",
        )
        retriever = StubRetriever([
            FoundationRetrievalHit(evidence=large, score=1.0, topic="large", task_type="source_span"),
            FoundationRetrievalHit(evidence=small, score=0.9, topic="small", task_type="source_span"),
        ])
        result = self.pipeline(retriever=retriever).answer(
            "Does feature X work?", knowledge_kind="capability", limit=2,
        )
        self.assertEqual(result["retrieval"]["hit_count"], 2)
        self.assertEqual(result["retrieval"]["context_selected_hit_count"], 1)
        self.assertEqual(result["retrieval"]["context_excluded_record_ids"], ["oversized"])
        self.assertFalse(result["retrieval"]["hits"][0]["selected_for_context"])
        self.assertTrue(result["retrieval"]["hits"][1]["selected_for_context"])
        self.assertEqual(result["generation"]["evidence_record_ids"], ["fits"])

    def test_long_source_is_processed_in_windows_then_answered_from_source_scoped_evidence(self):
        from adgi.long_context_runtime import LongContextRuntime

        model = LongContextFakeModel(self.tokenizer)
        answerer = NativeTransformerEvidenceAnswerer(
            model,
            tokenizer=self.tokenizer,
            max_new_tokens=64,
            as_of="2026-12-17T01:00:00Z",
            authorization_check=self.authorize,
        )
        pipeline = NativeEvidenceRAGPipeline(
            self.retriever,
            answerer,
            domain="software",
            trusted_scope={"tenant_id": "tenant-a", "subject": "user-a"},
            authorize_evidence=self.authorize,
            allow_unqualified_answerer=True,
        )
        runtime = LongContextRuntime(model, self.tokenizer, chunk_tokens=64)
        raw = ("Feature X is supported in version 4.2. " * 12).encode("utf-8")
        source_authorizations = []

        def authorize_source(scope, source_id, digest):
            source_authorizations.append((dict(scope), source_id, digest))
            return True

        system = NLPSystem(provider=object(), evidence_pipeline=pipeline)
        result = system.answer_from_long_source(
            runtime,
            source_id="tenant-a-document-1",
            raw_bytes=raw,
            question="Is feature X supported?",
            knowledge_kind="capability",
            authorize_source=authorize_source,
        )
        self.assertEqual(result["status"], "answer_candidate_generated")
        self.assertGreater(result["long_context"]["processed_chunk_count"], 1)
        self.assertEqual(result["long_context"]["source_byte_length"], len(raw))
        self.assertTrue(result["long_context"]["all_source_bytes_preserved"])
        self.assertTrue(result["long_context"]["all_source_tokens_processed"])
        self.assertEqual(
            result["long_context"]["attention_semantics"],
            "bounded_windows_not_dense_global_attention",
        )
        self.assertTrue(result["retrieval"]["hits"])
        self.assertTrue(all(
            hit["source_ref"].startswith("adgi-context://tenant-a-document-1/")
            for hit in result["retrieval"]["hits"]
        ))
        self.assertEqual(model.forward_calls, result["long_context"]["processed_chunk_count"])
        self.assertGreaterEqual(len(source_authorizations), 2)

    def test_long_source_acl_denial_happens_before_any_model_window(self):
        from adgi.long_context_runtime import LongContextRuntime

        model = LongContextFakeModel(self.tokenizer)
        answerer = NativeTransformerEvidenceAnswerer(
            model, tokenizer=self.tokenizer,
            authorization_check=self.authorize,
            as_of="2026-12-17T01:00:00Z",
        )
        pipeline = NativeEvidenceRAGPipeline(
            self.retriever, answerer, domain="software",
            trusted_scope={"tenant_id": "tenant-a"},
            authorize_evidence=self.authorize,
            allow_unqualified_answerer=True,
        )
        runtime = LongContextRuntime(model, self.tokenizer, chunk_tokens=64)
        with self.assertRaisesRegex(PermissionError, "denied"):
            pipeline.answer_from_long_source(
                runtime,
                source_id="forbidden-source",
                raw_bytes=b"private source material",
                question="What is in this source?",
                knowledge_kind="capability",
                authorize_source=lambda scope, source_id, digest: False,
            )
        self.assertEqual(model.forward_calls, 0)
        self.assertNotIn("forbidden-source", runtime.sources)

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
            allow_unqualified_answerer=True,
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

    def test_long_source_rejects_cross_source_session_before_model_processing(self):
        from adgi.long_context_runtime import LongContextRuntime

        model = LongContextFakeModel(self.tokenizer)
        answerer = NativeTransformerEvidenceAnswerer(
            model, tokenizer=self.tokenizer, authorization_check=self.authorize,
        )
        pipeline = NativeEvidenceRAGPipeline(
            self.retriever, answerer, domain="software",
            trusted_scope={"tenant_id": "tenant-a"},
            authorize_evidence=self.authorize,
            allow_unqualified_answerer=True,
        )
        runtime = LongContextRuntime(model, self.tokenizer, chunk_tokens=64)
        with self.assertRaisesRegex(ValueError, "source-isolated session_id"):
            pipeline.answer_from_long_source(
                runtime,
                source_id="immutable-doc-1",
                raw_bytes=b"Source evidence for feature X.",
                question="What does this source say?",
                knowledge_kind="document_evidence",
                authorize_source=lambda scope, source_id, digest: True,
                session_id="shared-conversation-session",
            )
        self.assertEqual(model.forward_calls, 0)
        self.assertEqual(runtime.sources, {})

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
                require_evidence_sft=False,
            )
        self.assertIs(pipeline.answerer, self.answerer)
        self.assertEqual(pipeline.answerer_qualification_status, "unqualified_smoke_only")
        load.assert_called_once_with(
            "native-base.pt",
            device="cpu",
            max_new_tokens=96,
            authorization_check=self.authorize,
        )

    def _write_evidence_sft_checkpoint(self, path, *, partial=False):
        metadata = {
            "objective": "native-evidence-conditioned-answer-sft-v1",
            "loss_scope": "answer-completion-only; evidence-is-context-only",
            "context_channel": "evidence",
            "prompt_template_id": "adgi-evidence-answer-prompt-v1",
            "prompt_template_sha256": EVIDENCE_ANSWER_PROMPT_TEMPLATE_SHA256,
            "pretrained_checkpoint_sha256": "a" * 64,
            "pretrained_global_step": 4,
            "dataset_sha256": "b" * 64,
            "example_count": 2,
            "train_example_ids": ["train-1"],
            "validation_example_ids": ["validation-1"],
        }
        state = {
            "completed_epochs": 1,
            "global_step": 3,
            "partial_epoch": partial,
            "checkpoint_kind": "partial_inference_snapshot" if partial else "trained_checkpoint",
            "resume_supported": not partial,
        }
        torch.save({
            "schema": "adgi-native-transformer-checkpoint-v1",
            "model_config": {},
            "model_state": {},
            "training_state": state,
            "tokenizer_metadata": metadata,
        }, path)
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()

    def test_checkpoint_factory_rejects_unqualified_base_checkpoint_by_default(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "base.pt"
            torch.save({
                "schema": "adgi-native-transformer-checkpoint-v1",
                "training_state": {"completed_epochs": 2, "global_step": 8},
                "tokenizer_metadata": {"kind": "byte-utf8-v1"},
            }, path)
            with patch(
                "adgi.native_evidence_answerer.NativeTransformerEvidenceAnswerer.from_checkpoint",
                return_value=self.answerer,
            ) as load:
                with self.assertRaisesRegex(ValueError, "objective is not"):
                    NativeEvidenceRAGPipeline.from_checkpoint(
                        self.retriever, str(path), domain="software",
                        trusted_scope={"tenant_id": "tenant-a"},
                        authorize_evidence=self.authorize,
                    )
            load.assert_not_called()

    def test_checkpoint_factory_accepts_completed_evidence_sft_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "evidence-sft.pt"
            digest = self._write_evidence_sft_checkpoint(path)
            self.answerer.checkpoint_sha256 = digest
            with patch(
                "adgi.native_evidence_answerer.NativeTransformerEvidenceAnswerer.from_checkpoint",
                return_value=self.answerer,
            ) as load:
                pipeline = NativeEvidenceRAGPipeline.from_checkpoint(
                    self.retriever, str(path), domain="software",
                    trusted_scope={"tenant_id": "tenant-a"},
                    authorize_evidence=self.authorize,
                )
            self.assertIs(pipeline.answerer, self.answerer)
            self.assertEqual(
                pipeline.answerer_qualification_status,
                "qualified_evidence_sft_checkpoint",
            )
            load.assert_called_once()

    def test_checkpoint_factory_rejects_prompt_template_mismatch(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "wrong-prompt.pt"
            self._write_evidence_sft_checkpoint(path)
            payload = torch.load(path, weights_only=True)
            payload["tokenizer_metadata"]["prompt_template_sha256"] = "0" * 64
            torch.save(payload, path)
            with patch(
                "adgi.native_evidence_answerer.NativeTransformerEvidenceAnswerer.from_checkpoint",
                return_value=self.answerer,
            ) as load:
                with self.assertRaisesRegex(ValueError, "prompt template identity"):
                    NativeEvidenceRAGPipeline.from_checkpoint(
                        self.retriever, str(path), domain="software",
                        trusted_scope={"tenant_id": "tenant-a"},
                        authorize_evidence=self.authorize,
                    )
            load.assert_not_called()

    def test_checkpoint_factory_rejects_partial_evidence_sft_snapshot(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "partial-evidence-sft.pt"
            self._write_evidence_sft_checkpoint(path, partial=True)
            with patch(
                "adgi.native_evidence_answerer.NativeTransformerEvidenceAnswerer.from_checkpoint",
                return_value=self.answerer,
            ) as load:
                with self.assertRaisesRegex(ValueError, "partial inference snapshots"):
                    NativeEvidenceRAGPipeline.from_checkpoint(
                        self.retriever, str(path), domain="software",
                        trusted_scope={"tenant_id": "tenant-a"},
                        authorize_evidence=self.authorize,
                    )
            load.assert_not_called()

    def test_checkpoint_factory_rejects_checkpoint_changed_after_qualification(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "evidence-sft.pt"
            self._write_evidence_sft_checkpoint(path)
            self.answerer.checkpoint_sha256 = "f" * 64
            with patch(
                "adgi.native_evidence_answerer.NativeTransformerEvidenceAnswerer.from_checkpoint",
                return_value=self.answerer,
            ):
                with self.assertRaisesRegex(ValueError, "changed between"):
                    NativeEvidenceRAGPipeline.from_checkpoint(
                        self.retriever, str(path), domain="software",
                        trusted_scope={"tenant_id": "tenant-a"},
                        authorize_evidence=self.authorize,
                    )

    def test_context_selection_reserves_configured_generation_tokens(self):
        question = "Does feature X work?"
        prompt_tokens = len(self.tokenizer.encode(
            self.answerer._prompt_text(question), add_bos=True,
        ))
        available = self.model.config.max_seq_len - prompt_tokens - self.answerer.max_new_tokens
        candidate = None
        for size in range(1, self.model.config.max_seq_len):
            record = EvidenceRecord(
                record_id="near-budget",
                content="X" * size,
                source_ref="https://example.invalid/near-budget",
                domain="software",
                verification_status="candidate",
            )
            context = build_evidence_context(
                [record], as_of=self.answerer.as_of,
                authorized=True, tokenizer=self.tokenizer,
            )
            if available < context["token_count"] <= (
                self.model.config.max_seq_len - prompt_tokens - 1
            ):
                candidate = record
                break
        self.assertIsNotNone(candidate, "test must construct an evidence record that only fits if output is starved")
        selected = self.answerer.select_evidence_for_context(
            question=question, evidence=[candidate],
        )
        self.assertEqual(selected["records"], [])
        self.assertEqual(selected["output_reserve_tokens"], self.answerer.max_new_tokens)
        self.assertEqual(selected["available_evidence_token_budget"], available)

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
