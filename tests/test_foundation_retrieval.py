import hashlib
import json
import tempfile
import unittest
from pathlib import Path

try:
    import torch
except ImportError:
    torch = None

from adgi.foundation_retrieval import FoundationCorpusRetriever, generate_with_foundation_retrieval
from adgi.native_evidence import build_evidence_context
from adgi.cognitive_context import CognitiveContextItem
from adgi.native_transformer import ByteTokenizer, NativeTransformerConfig, build_model
from adgi.native_training import save_native_checkpoint, load_native_checkpoint
from adgi.native_semantic_retrieval import NativeSemanticRetrievalHead, NativeDenseCorpusRetriever, HybridFoundationRetriever


def row(record_id, prompt, answer, topic):
    value = {
        "id": record_id,
        "domain": "python",
        "topic": topic,
        "task_type": "concept_application",
        "difficulty": "foundation",
        "scenario": "A Python engineering task.",
        "prompt": prompt,
        "reference_answer": answer,
        "split": "train",
        "split_family": "family-" + record_id,
        "provenance": {
            "source_id": "adgi-original-" + record_id,
            "source_url": "https://example.org/source/" + record_id,
            "source_version": "curriculum-v1",
            "content_hash": "source-content-hash-" + record_id,
        },
        "license": {
            "status": "approved_reuse",
            "reuse_allowed": True,
            "spdx": "CC0-1.0",
            "evidence_url": "https://example.org/license",
        },
        "review": {"status": "approved"},
        "verification": {
            "status": "passed",
            "method": "independent executable check",
            "acceptance": "expected output matched",
            "negative_case": {
                "input": {},
                "expected_failure_kind": "invalid_input",
                "status": "passed",
                "evidence": "negative control produced expected rejection",
            },
        },
    }
    value["content_sha256"] = hashlib.sha256(
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    value["record_schema"] = "adgi.foundation.record.v1"
    value["quarantine_reasons"] = []
    value["eligibility"] = "training_eligible"
    return value


class FoundationCorpusRetrieverTests(unittest.TestCase):
    def _write(self, directory, rows, name="training_eligible.jsonl"):
        path = Path(directory) / name
        path.write_text(
            "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in rows),
            encoding="utf-8",
        )
        return path

    def test_only_approved_training_records_are_retrieved_with_fresh_acl_checks(self):
        calls = []
        def authorize(scope, record):
            calls.append((dict(scope), record["id"]))
            return scope.get("tenant") == "tenant-a" and record["id"] != "denied"
        with tempfile.TemporaryDirectory() as directory:
            path = self._write(directory, [
                row("functions", "Explain Python functions, return values and exceptions.",
                    "return sends a value to the caller; exceptions signal error paths.", "functions"),
                row("mutability", "Explain mutable Python lists and dictionaries.",
                    "Lists and dictionaries can be mutated in place.", "mutability"),
                row("denied", "Python function exception handling.",
                    "Use try and except.", "exceptions"),
            ])
            retriever = FoundationCorpusRetriever(path, authorize=authorize)
            first = retriever(
                query="Python functions exceptions return",
                domain="python", knowledge_kind="procedural_skill", entities=[],
                limit=5, trusted_scope={"tenant": "tenant-a", "subject": "hr-admin"},
                authorization_required=True,
            )
            second = retriever(
                query="Python functions exceptions return",
                domain="python", knowledge_kind="procedural_skill", entities=[],
                limit=5, trusted_scope={"tenant": "tenant-a", "subject": "hr-admin"},
                authorization_required=True,
            )
            self.assertTrue(first)
            self.assertEqual(first[0].evidence.record_id, "functions")
            self.assertNotIn("denied", [hit.evidence.record_id for hit in first])
            self.assertEqual(len(calls), 6)
            context = build_evidence_context(
                [hit.evidence for hit in first],
                as_of="2026-12-15T12:00:00Z", authorized=True,
            )
            self.assertIn(first[0].evidence.record_id, context["selected_record_ids"])
            decoded_context = ByteTokenizer().decode(context["input_ids"])
            self.assertIn("observed_at=unknown", decoded_context)
            strict = build_evidence_context(
                [hit.evidence for hit in first],
                as_of="2026-12-15T12:00:00Z", authorized=True,
                max_age_seconds=3600,
            )
            self.assertEqual(strict["selected_record_ids"], [])


    def test_end_to_end_model_plan_retrieve_and_evidence_conditioned_generation(self):
        tokenizer = ByteTokenizer()
        plan_json = json.dumps({
            "schema": "adgi-native-retrieval-plan-v1",
            "action": "retrieve",
            "query": "Python functions exceptions return",
            "domain": "python",
            "knowledge_kind": "procedural_skill",
            "entities": ["functions"],
            "max_results": 3,
            "reason": "The user asks for technical details.",
        }, ensure_ascii=False, separators=(",", ":"))
        class StubModel:
            def __init__(self):
                self.anchor = torch.nn.Parameter(torch.zeros(1))
                self.config = type("Config", (), {"max_seq_len": 4096})()
                self.calls = 0
                self.received_evidence = False
                self.received_planning_context = False
            def parameters(self):
                return iter([self.anchor])
            def generate(self, input_ids, **kwargs):
                self.calls += 1
                if self.calls == 1:
                    self.received_planning_context = kwargs.get("context_input_ids") is not None
                    text = plan_json
                else:
                    self.received_evidence = kwargs.get("context_input_ids") is not None
                    text = "The answer is supported by evidence."
                suffix = torch.tensor([tokenizer.encode(text, add_bos=False)], device=input_ids.device)
                return torch.cat((input_ids, suffix), dim=1)
        if torch is None:
            self.skipTest("PyTorch optional dependency not installed")
        with tempfile.TemporaryDirectory() as directory:
            path = self._write(directory, [
                row("functions", "Explain Python functions, return values and exceptions.",
                    "return sends a value to the caller; exceptions signal error paths.", "functions"),
            ])
            retriever = FoundationCorpusRetriever(path, authorize=lambda scope, record: scope.get("tenant") == "tenant-a")
            model = StubModel()
            result = generate_with_foundation_retrieval(
                model,
                "Explain Python functions and exception handling.",
                retriever=retriever,
                trusted_scope={"tenant": "tenant-a"},
                as_of="2026-12-15T12:00:00Z",
                tokenizer=tokenizer,
                cognitive_context=[CognitiveContextItem(
                    channel="memory", text="Current project is ADGI.",
                    source_ref="memory:session", trust="verified",
                )],
            )
            self.assertEqual(model.calls, 2)
            self.assertTrue(model.received_planning_context)
            self.assertTrue(model.received_evidence)
            self.assertGreater(result["cognitive_context_token_count"], 0)
            self.assertEqual(result["plan"].action, "retrieve")
            self.assertEqual(result["evidence_context"]["selected_record_ids"], ["functions"])
            self.assertIn("supported by evidence", result["answer"])
            self.assertEqual(result["model_capability_status"], "pipeline_integrated_not_quality_verified")

    @unittest.skipIf(torch is None, "PyTorch optional dependency not installed")
    def test_base_bound_dense_provider_rechecks_acl_for_every_record_each_call(self):
        calls = []
        def authorize(scope, record):
            calls.append(record["id"])
            return scope.get("tenant") == "tenant-a" and record["id"] != "denied"
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            corpus = self._write(root, [
                row("functions", "Explain Python functions and return values.", "A return statement sends a value to the caller.", "functions"),
                row("exceptions", "Explain Python exception handling.", "Exceptions represent error paths.", "exceptions"),
                row("denied", "Explain Python classes.", "Classes define object structure.", "classes"),
            ])
            base_path = root / "base.pt"
            retrieval_path = root / "retrieval.pt"
            model = build_model(NativeTransformerConfig(
                vocab_size=260, d_model=32, n_layers=1, n_heads=4,
                n_kv_heads=2, d_ff=64, max_seq_len=256, dropout=0.0,
            ))
            save_native_checkpoint(base_path, model, tokenizer_metadata={"kind": "byte-utf8-v1"})
            base_meta = load_native_checkpoint(base_path, model)
            base_sha = hashlib.sha256(base_path.read_bytes()).hexdigest()
            head = NativeSemanticRetrievalHead(model, projection_dim=12)
            torch.save({
                "schema": "adgi-native-semantic-retrieval-checkpoint-v1",
                "base_checkpoint_sha256": base_sha,
                "model_config": model.config.to_dict(),
                "tokenizer_metadata": base_meta["tokenizer_metadata"],
                "projection_dim": 12,
                "projection_state_dict": head.projection.state_dict(),
                "corpus_fingerprint": "fixture-corpus",
                "split_manifest": {},
                "sealed_test_metrics": {},
            }, retrieval_path)
            foundation = FoundationCorpusRetriever(corpus, authorize=authorize)
            dense = NativeDenseCorpusRetriever(
                foundation, head, ByteTokenizer(), base_checkpoint_path=base_path,
                retrieval_checkpoint_path=retrieval_path,
                expected_tokenizer_metadata=base_meta["tokenizer_metadata"],
            )
            first = dense(
                query="Python functions return values", domain="python",
                knowledge_kind="procedural_skill", entities=["functions"], limit=5,
                trusted_scope={"tenant": "tenant-a"}, authorization_required=True,
            )
            second = dense(
                query="Python functions return values", domain="python",
                knowledge_kind="procedural_skill", entities=["functions"], limit=5,
                trusted_scope={"tenant": "tenant-a"}, authorization_required=True,
            )
            self.assertTrue(first)
            self.assertEqual(len(first), 2)
            self.assertNotIn("denied", [hit.evidence.record_id for hit in first])
            self.assertEqual(len(calls), 6)
            self.assertEqual({hit.evidence.verification_status for hit in second}, {"verified"})

            plan_text = json.dumps({
                "schema": "adgi-native-retrieval-plan-v1",
                "action": "retrieve",
                "query": "Python functions return values",
                "domain": "python",
                "knowledge_kind": "procedural_skill",
                "entities": ["functions"],
                "max_results": 3,
                "reason": "The answer needs reviewed technical evidence.",
            }, separators=(",", ":"))
            class StubModel:
                def __init__(self):
                    self.anchor = torch.nn.Parameter(torch.zeros(1))
                    self.config = type("Config", (), {"max_seq_len": 4096})()
                    self.calls = 0
                def parameters(self):
                    return iter([self.anchor])
                def generate(self, input_ids, **kwargs):
                    self.calls += 1
                    text = plan_text if self.calls == 1 else "Dense evidence was consumed."
                    suffix = torch.tensor([ByteTokenizer().encode(text, add_bos=False)], device=input_ids.device)
                    return torch.cat((input_ids, suffix), dim=1)
            native = StubModel()
            response = generate_with_foundation_retrieval(
                native, "Explain Python functions.", retriever=dense,
                trusted_scope={"tenant": "tenant-a"},
                as_of="2026-12-15T12:00:00Z", tokenizer=ByteTokenizer(),
            )
            self.assertEqual(native.calls, 2)
            self.assertTrue(response["hits"])
            self.assertIn("consumed", response["answer"])
            hybrid = HybridFoundationRetriever(foundation, dense, rrf_constant=10)
            combined = hybrid(
                query="Python functions return values", domain="python",
                knowledge_kind="procedural_skill", entities=["functions"], limit=5,
                trusted_scope={"tenant": "tenant-a"}, authorization_required=True,
            )
            combined_ids = [hit.evidence.record_id for hit in combined]
            self.assertEqual(len(combined_ids), len(set(combined_ids)))
            self.assertTrue(combined)
            self.assertTrue(all(hit.score > 0 for hit in combined))
            self.assertEqual(len(calls), 15)

    def test_rejects_non_training_file_and_ineligible_records(self):
        with tempfile.TemporaryDirectory() as directory:
            path = self._write(directory, [row("x", "prompt", "answer", "topic")],
                               name="sealed_test_eligible.jsonl")
            with self.assertRaisesRegex(ValueError, "training_eligible"):
                FoundationCorpusRetriever(path, authorize=lambda scope, record: True)
        with tempfile.TemporaryDirectory() as directory:
            invalid = row("x", "prompt", "answer", "topic")
            invalid["split"] = "sealed_test"
            path = self._write(directory, [invalid])
            with self.assertRaisesRegex(ValueError, "not a training-eligible"):
                FoundationCorpusRetriever(path, authorize=lambda scope, record: True)


    def test_tampered_content_and_unapproved_license_evidence_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            altered = row("tampered", "Original prompt", "Original answer", "topic")
            altered["prompt"] = "Changed after corpus validation"
            path = self._write(directory, [altered])
            with self.assertRaisesRegex(ValueError, "content hash mismatch"):
                FoundationCorpusRetriever(path, authorize=lambda scope, record: True)
        with tempfile.TemporaryDirectory() as directory:
            invalid = row("bad-license", "prompt", "answer", "topic")
            invalid["license"]["evidence_url"] = "https://creativecommons.org/publicdomain/zero/1.0"
            # Recompute the corpus row hash to isolate the license-policy failure.
            derived = {"record_schema", "content_sha256", "quarantine_reasons", "eligibility"}
            raw = {key: value for key, value in invalid.items() if key not in derived}
            invalid["content_sha256"] = hashlib.sha256(
                json.dumps(raw, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
            ).hexdigest()
            path = self._write(directory, [invalid])
            with self.assertRaisesRegex(ValueError, "approved license evidence"):
                FoundationCorpusRetriever(path, authorize=lambda scope, record: True)

    def test_authorization_and_result_bounds_are_mandatory(self):
        with tempfile.TemporaryDirectory() as directory:
            path = self._write(directory, [row("x", "Python prompt", "Python answer", "topic")])
            retriever = FoundationCorpusRetriever(path, authorize=lambda scope, record: True)
            with self.assertRaises(PermissionError):
                retriever(
                    query="Python", domain="python", knowledge_kind="principle",
                    entities=[], limit=2, trusted_scope={"tenant": "t"},
                    authorization_required=False,
                )
            with self.assertRaises(ValueError):
                retriever(
                    query="Python", domain="python", knowledge_kind="principle",
                    entities=[], limit=100, trusted_scope={"tenant": "t"},
                    authorization_required=True,
                )


if __name__ == "__main__":
    unittest.main()
