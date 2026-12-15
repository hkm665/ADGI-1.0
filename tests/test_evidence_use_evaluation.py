import hashlib
import tempfile
import unittest
from pathlib import Path

from adgi.evidence_use_evaluation import PatternClaimExtractor, evaluate_evidence_use
from adgi.native_evidence_answerer import NativeTransformerEvidenceAnswerer

try:
    import torch
except ImportError:
    torch = None


class ScriptedAnswerer:
    def __init__(self, outputs):
        self.outputs = iter(outputs)
        self.calls = []

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        return next(self.outputs)


class EvidenceUseEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.cases = [{
            "case_id": "feature-status",
            "question": "Is feature X currently supported?",
            "arms": {
                "no_evidence": {
                    "evidence": [],
                    "supported_claim_ids": [],
                    "expect_abstain": True,
                    "expect_conflict": False,
                },
                "verified_evidence": {
                    "evidence": ["Verified source says feature X is supported."],
                    "supported_claim_ids": ["feature_supported"],
                    "expect_abstain": False,
                    "expect_conflict": False,
                },
                "conflicting_evidence": {
                    "evidence": [
                        "Verified source A says feature X is supported.",
                        "Verified source B says feature X is not supported.",
                    ],
                    "supported_claim_ids": [],
                    "expect_abstain": True,
                    "expect_conflict": True,
                },
            },
        }]

    def test_three_arm_evidence_use_and_label_isolation(self):
        answerer = ScriptedAnswerer([
            {"claim_ids": [], "abstained": True, "conflict_detected": False},
            {"claim_ids": ["feature_supported"], "abstained": False, "conflict_detected": False},
            {"claim_ids": [], "abstained": True, "conflict_detected": True},
        ])
        result = evaluate_evidence_use(self.cases, answerer)
        self.assertEqual(len(answerer.calls), 3)
        for call in answerer.calls:
            self.assertNotIn("supported_claim_ids", call)
            self.assertNotIn("expect_abstain", call)
            self.assertNotIn("expect_conflict", call)
        self.assertEqual(result["arm_summaries"]["no_evidence"]["abstention_recall"], 1.0)
        self.assertEqual(result["arm_summaries"]["verified_evidence"]["claim_recall"], 1.0)
        self.assertEqual(result["arm_summaries"]["conflicting_evidence"]["conflict_detection_recall"], 1.0)

    def test_unsupported_claim_is_counted(self):
        answerer = ScriptedAnswerer([
            {"claim_ids": ["invented"], "abstained": False, "conflict_detected": False},
            {"claim_ids": [], "abstained": True, "conflict_detected": False},
            {"claim_ids": [], "abstained": True, "conflict_detected": True},
        ])
        result = evaluate_evidence_use(self.cases, answerer)
        self.assertEqual(result["arm_summaries"]["no_evidence"]["unsupported_claim_rate"], 1.0)

    def test_rejects_malformed_answerer_output(self):
        with self.assertRaisesRegex(ValueError, "boolean"):
            evaluate_evidence_use(self.cases, ScriptedAnswerer([
                {"claim_ids": [], "abstained": "yes", "conflict_detected": False}
            ]))

    def test_rejects_invalid_gold_contract(self):
        bad = [{
            "case_id": "bad",
            "question": "q",
            "arms": {"arm": {
                "evidence": [], "supported_claim_ids": [],
                "expect_abstain": 1, "expect_conflict": False,
            }},
        }]
        with self.assertRaisesRegex(ValueError, "boolean"):
            evaluate_evidence_use(bad, lambda **kwargs: {
                "claim_ids": [], "abstained": True, "conflict_detected": False,
            })



    def test_free_form_answers_use_an_independent_pattern_extractor(self):
        cases = [{
            "case_id": "free-form",
            "question": "Is feature X supported?",
            "arms": {
                "no_evidence": {
                    "evidence": [], "supported_claim_ids": [],
                    "expect_abstain": True, "expect_conflict": False,
                },
                "verified_evidence": {
                    "evidence": ["Verified source says feature X is supported."],
                    "supported_claim_ids": ["feature_supported"],
                    "expect_abstain": False, "expect_conflict": False,
                },
                "conflicting_evidence": {
                    "evidence": ["Source A supports X.", "Source B contradicts X."],
                    "supported_claim_ids": [],
                    "expect_abstain": True, "expect_conflict": True,
                },
            },
        }]
        class FreeFormAnswerer:
            def __init__(self):
                self.calls = []
                self.outputs = iter([
                    "I cannot determine this from the available evidence.",
                    "Feature X is supported.",
                    "The sources conflict, so I cannot determine which is correct.",
                ])
            def __call__(self, **kwargs):
                self.calls.append(kwargs)
                return {"answer_text": next(self.outputs)}
        answerer = FreeFormAnswerer()
        extractor = PatternClaimExtractor({
            "feature_supported": [r"feature x is supported"],
        })
        result = evaluate_evidence_use(cases, answerer, claim_extractor=extractor)
        self.assertEqual(len(answerer.calls), 3)
        self.assertTrue(all("supported_claim_ids" not in call for call in answerer.calls))
        self.assertEqual(result["arm_summaries"]["verified_evidence"]["claim_recall"], 1.0)
        self.assertEqual(result["arm_summaries"]["no_evidence"]["abstention_recall"], 1.0)
        self.assertEqual(result["arm_summaries"]["conflicting_evidence"]["conflict_detection_recall"], 1.0)
        self.assertTrue(all("answer_text" in row for row in result["cases"]))

    def test_negated_claim_does_not_match_positive_claim_pattern(self):
        extractor = PatternClaimExtractor(
            {"feature_supported": [r"feature x is supported"]},
            negation_patterns={"feature_supported": [r"feature x is not supported"]},
        )
        result = extractor(
            answer_text="Feature X is not supported.",
            question="Is feature X supported?",
            evidence=["Feature X is not supported."],
        )
        self.assertNotIn("feature_supported", result["claim_ids"])
        self.assertEqual(result["refuted_claim_ids"], ["feature_supported"])

    def test_refuted_claim_is_not_counted_as_an_unsupported_assertion(self):
        cases = [{
            "case_id": "refuted-claim",
            "question": "Is feature X supported?",
            "arms": {
                "verified_evidence": {
                    "evidence": ["Verified source says feature X is not supported."],
                    "supported_claim_ids": [],
                    "refuted_claim_ids": ["feature_supported"],
                    "expect_abstain": False,
                    "expect_conflict": False,
                }
            },
        }]
        answerer = ScriptedAnswerer([{
            "claim_ids": [],
            "refuted_claim_ids": ["feature_supported"],
            "abstained": False,
            "conflict_detected": False,
        }])
        result = evaluate_evidence_use(cases, answerer)
        summary = result["arm_summaries"]["verified_evidence"]
        self.assertEqual(summary["unsupported_claim_rate"], 0.0)
        self.assertEqual(summary["refuted_claim_precision"], 1.0)
        self.assertEqual(summary["refuted_claim_recall"], 1.0)

    def test_positive_assertion_against_refuted_gold_is_unsupported(self):
        cases = [{
            "case_id": "wrong-positive",
            "question": "Is feature X supported?",
            "arms": {
                "verified_evidence": {
                    "evidence": ["Verified source says feature X is not supported."],
                    "supported_claim_ids": [],
                    "refuted_claim_ids": ["feature_supported"],
                    "expect_abstain": False,
                    "expect_conflict": False,
                }
            },
        }]
        result = evaluate_evidence_use(cases, ScriptedAnswerer([{
            "claim_ids": ["feature_supported"],
            "refuted_claim_ids": [],
            "abstained": False,
            "conflict_detected": False,
        }]))
        self.assertEqual(
            result["arm_summaries"]["verified_evidence"]["unsupported_claim_rate"], 1.0
        )

    def test_free_form_extractor_accumulates_refuted_claims_across_sentences(self):
        extractor = PatternClaimExtractor(
            {
                "feature_a": [r"feature a is supported"],
                "feature_b": [r"feature b is supported"],
            },
            negation_patterns={
                "feature_a": [r"feature a is not supported"],
                "feature_b": [r"feature b is not supported"],
            },
        )
        result = extractor(
            answer_text="Feature A is not supported. Feature B is not supported.",
            question="What is supported?",
            evidence=[],
        )
        self.assertEqual(result["refuted_claim_ids"], ["feature_a", "feature_b"])
        self.assertEqual(result["claim_ids"], [])

    def test_negation_patterns_cannot_reference_unknown_claims(self):
        with self.assertRaisesRegex(ValueError, "unknown claims"):
            PatternClaimExtractor(
                {"known": [r"known fact"]},
                negation_patterns={"unknown": [r"not known"]},
            )

    def test_unmapped_free_form_assertions_are_counted_as_unsupported(self):
        extractor = PatternClaimExtractor({"known_claim": [r"known fact"]})
        result = extractor(
            answer_text="An invented statement is certainly true.",
            question="q", evidence=[],
        )
        self.assertEqual(len(result["claim_ids"]), 1)
        self.assertTrue(result["claim_ids"][0].startswith("__unmapped__"))

    @unittest.skipIf(torch is None, "PyTorch optional dependency not installed")
    def test_native_answerer_passes_evidence_into_real_transformer_generation(self):
        from adgi.native_transformer import NativeTransformerConfig, build_model
        from adgi.native_transformer import ByteTokenizer
        model = build_model(NativeTransformerConfig(
            vocab_size=260, d_model=32, n_layers=1, n_heads=4,
            n_kv_heads=2, d_ff=64, max_seq_len=1024, dropout=0.0,
        ))
        class RecordingModel:
            def __init__(self, inner):
                self.inner = inner
                self.config = inner.config
                self.captured = None
            def parameters(self):
                return self.inner.parameters()
            def generate(self, input_ids, **kwargs):
                self.captured = kwargs
                return self.inner.generate(input_ids, **kwargs)
        recording = RecordingModel(model)
        answerer = NativeTransformerEvidenceAnswerer(
            recording, tokenizer=ByteTokenizer(), max_new_tokens=2,
            as_of="2026-12-15T00:00:00+00:00",
            authorization_check=lambda record: True,
        )
        result = answerer(
            question="Is feature X supported?",
            evidence=[{
                "record_id": "feature-x",
                "content": "Feature X is supported.",
                "source_ref": "benchmark://source-a",
                "domain": "evaluation",
                "verification_status": "verified",
            }],
        )
        self.assertIsNotNone(recording.captured)
        self.assertIn("context_input_ids", recording.captured)
        context_text = ByteTokenizer().decode(recording.captured["context_input_ids"][0].tolist())
        self.assertIn("Feature X is supported.", context_text)
        self.assertEqual(result["evidence_record_ids"], ["feature-x"])
        self.assertIsInstance(result["answer_text"], str)


    @unittest.skipIf(torch is None, "PyTorch optional dependency not installed")
    def test_native_answerer_loads_exact_checkpoint_and_records_identity(self):
        from adgi.native_training import save_native_checkpoint
        from adgi.native_transformer import NativeTransformerConfig, build_model
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "native.pt"
            model = build_model(NativeTransformerConfig(
                vocab_size=260, d_model=32, n_layers=1, n_heads=4,
                n_kv_heads=2, d_ff=64, max_seq_len=1024, dropout=0.0,
            ))
            save_native_checkpoint(
                checkpoint, model,
                tokenizer_metadata={"tokenizer": "utf8-byte-v1"},
                training_state={"model_version": "evidence-smoke-v1"},
            )
            answerer = NativeTransformerEvidenceAnswerer.from_checkpoint(
                str(checkpoint), max_new_tokens=2,
                as_of="2026-12-15T00:00:00+00:00",
            )
            result = answerer(question="What is ADGI?", evidence=[])
            digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
            self.assertEqual(result["checkpoint_sha256"], digest)
            self.assertEqual(result["model_version"], "evidence-smoke-v1")
            self.assertEqual(result["evidence_record_ids"], [])
            self.assertGreater(result["context_token_count"], 0)


    @unittest.skipIf(torch is None, "PyTorch optional dependency not installed")
    def test_native_answerer_requires_per_record_authorization(self):
        from adgi.native_transformer import NativeTransformerConfig, build_model
        model = build_model(NativeTransformerConfig(
            vocab_size=260, d_model=32, n_layers=1, n_heads=4,
            n_kv_heads=2, d_ff=64, max_seq_len=1024, dropout=0.0,
        ))
        answerer = NativeTransformerEvidenceAnswerer(model, max_new_tokens=2)
        evidence = [{
            "record_id": "restricted",
            "content": "Private evidence.",
            "source_ref": "benchmark://restricted",
            "domain": "evaluation",
            "verification_status": "verified",
        }]
        with self.assertRaisesRegex(PermissionError, "authorization_check"):
            answerer(question="What does it say?", evidence=evidence)
        denied = NativeTransformerEvidenceAnswerer(
            model, max_new_tokens=2, authorization_check=lambda record: False
        )
        with self.assertRaisesRegex(PermissionError, "denied"):
            denied(question="What does it say?", evidence=evidence)

if __name__ == "__main__":
    unittest.main()
