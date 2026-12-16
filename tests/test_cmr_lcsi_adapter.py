import unittest
from types import SimpleNamespace

try:
    import torch
except ImportError:
    torch = None

from adgi.native_transformer import ByteTokenizer
from adgi.cmr_lcsi_adapter import build_cmr_cognitive_state


@unittest.skipIf(torch is None, "PyTorch optional dependency not installed")
class CMRLCSIAdapterTests(unittest.TestCase):
    def item(self, memory_id="m1", version=1, **overrides):
        value = {
            "memory_id": memory_id,
            "version": version,
            "entity_type": "FACT",
            "content": "ADGI memory must preserve uncertainty and negation.",
            "status": "VERIFYING",
            "confidence": 0.42,
            "reliability": 0.7,
            "recorded_at": "2026-12-01T00:00:00+00:00",
            "valid_from": None,
            "valid_to": None,
            "source_refs": ["conversation:c1", "turn:t1"],
            "metadata": {"epistemic_status": "HYPOTHESIS"},
            "priority": 0.5,
            "query_relevance": 1.0,
            "semantic_relevance": 0.0,
            "score_components": {"confidence": 0.1},
            "causal_relations": [],
        }
        value.update(overrides)
        return value

    def build(self, items, **kwargs):
        return build_cmr_cognitive_state(
            {"items": items}, tokenizer=ByteTokenizer(), **kwargs
        )

    def test_exact_handle_dedup_and_distinct_versions_are_preserved(self):
        result = self.build([
            self.item("same", 1),
            self.item("same", 1, content="duplicate payload"),
            self.item("same", 2, content="corrected version"),
        ])
        self.assertEqual(result["budget"]["candidate_records"], 2)
        self.assertEqual(
            [(p["handle"]["memory_id"], p["handle"]["version"])
             for p in result["provenance"]],
            [("same", 2), ("same", 1)],
        )
        self.assertEqual(result["cognitive_state_input_ids"].shape[0], 1)
        self.assertEqual(result["record_mask"].tolist(), [[True, True]])

    def test_materialized_item_must_match_exact_version_pinned_handle(self):
        item = self.item("memory-1", 2)
        result = SimpleNamespace(
            items=[item],
            handles=[SimpleNamespace(memory_id="memory-1", version=1)],
        )
        with self.assertRaisesRegex(ValueError, "does not match"):
            build_cmr_cognitive_state(result, tokenizer=ByteTokenizer())

    def test_epistemic_and_provenance_fields_survive_adapter(self):
        result = self.build([self.item()])
        record = result["provenance"][0]
        self.assertEqual(record["lifecycle_status"], "VERIFYING")
        self.assertIsNone(record["epistemic_status"])
        self.assertEqual(record["epistemic_status_claim"], "HYPOTHESIS")
        self.assertEqual(record["epistemic_status_claim_source"], "unverified_memory_metadata")
        self.assertAlmostEqual(record["confidence"], 0.42)
        self.assertEqual(record["source_refs"], ["conversation:c1", "turn:t1"])
        self.assertEqual(len(record["content_sha256"]), 64)
        self.assertEqual(record["channel_id"], 3)

    def test_evidence_channel_requires_explicit_validated_exact_handle(self):
        evidence = self.item("evidence-1", entity_type="EVIDENCE")
        ordinary = self.build([evidence])
        validated = self.build(
            [evidence], validated_evidence_handles={("evidence-1", 1)}
        )
        self.assertEqual(ordinary["provenance"][0]["channel_id"], 3)
        self.assertEqual(validated["provenance"][0]["channel_id"], 4)
        self.assertTrue(torch.all(validated["cognitive_state_type_ids"] == 4).item())

    def test_counterevidence_is_prioritized_for_dispute_intent_not_discarded(self):
        support = self.item("support", priority=0.99)
        counter = self.item("counter", priority=0.1, status="CONFLICTED")
        counter["causal_relations"] = [{
            "edge_type": "CONTRADICTS",
            "epistemic_status": "OBSERVED",
            "confidence": 0.7,
            "source": {"memory_id": "counter", "version": 1},
            "target": {"memory_id": "support", "version": 1},
            "evidence_refs": ["source:counter"],
        }]
        ordinary = self.build([support, counter], max_records=1)
        dispute = self.build(
            [support, counter], max_records=1, query_intent="counterexample"
        )
        self.assertEqual(ordinary["provenance"][0]["handle"]["memory_id"], "support")
        self.assertEqual(dispute["provenance"][0]["handle"]["memory_id"], "counter")
        self.assertTrue(dispute["budget"]["counterevidence_intent"])

    def test_chinese_counterevidence_intent_is_recognized(self):
        support = self.item("support", priority=0.99)
        counter = self.item("counter", priority=0.1, status="CONFLICTED")
        counter["causal_relations"] = [{
            "edge_type": "CONTRADICTS",
            "epistemic_status": "OBSERVED",
            "confidence": 0.7,
            "source": {"memory_id": "counter", "version": 1},
            "target": {"memory_id": "support", "version": 1},
            "evidence_refs": ["source:counter"],
        }]
        result = self.build(
            [support, counter], max_records=1, query_intent="请找出反例和争议"
        )
        self.assertEqual(result["provenance"][0]["handle"]["memory_id"], "counter")
        self.assertTrue(result["budget"]["counterevidence_intent"])

    def test_relation_is_omitted_when_other_exact_endpoint_was_not_packed(self):
        left = self.item("left", priority=1.0)
        right = self.item("right", priority=0.1)
        edge = {
            "edge_type": "CONTRADICTS",
            "epistemic_status": "OBSERVED",
            "confidence": 0.8,
            "source": {"memory_id": "left", "version": 1},
            "target": {"memory_id": "right", "version": 1},
            "evidence_refs": ["source:edge"],
        }
        left["causal_relations"] = [edge]
        right["causal_relations"] = [edge]
        result = self.build([left, right], max_records=1)
        self.assertEqual(len(result["provenance"]), 1)
        self.assertEqual(result["provenance"][0]["causal_relations"], [])

    def test_relation_tokens_are_removed_when_other_endpoint_misses_total_budget(self):
        left = self.item("left", priority=1.0)
        right = self.item("right", priority=0.1)
        edge = {
            "edge_type": "CONTRADICTS",
            "epistemic_status": "OBSERVED",
            "confidence": 0.8,
            "source": {"memory_id": "left", "version": 1},
            "target": {"memory_id": "right", "version": 1},
            "evidence_refs": ["source:edge"],
        }
        left["causal_relations"] = [edge]
        right["causal_relations"] = [edge]
        base_only = self.build([left], max_records=1, max_total_tokens=4096)
        first_record_budget = base_only["budget"]["selected_tokens"]
        bounded = self.build(
            [left, right], max_records=2, max_total_tokens=first_record_budget
        )
        self.assertEqual(bounded["budget"]["selected_records"], 1)
        self.assertEqual(bounded["provenance"][0]["causal_relations"], [])
        ids = bounded["cognitive_state_input_ids"][0, 0][
            bounded["cognitive_state_attention_mask"][0, 0]
        ].tolist()
        decoded = ByteTokenizer().decode(ids)
        self.assertNotIn("CONTRADICTS", decoded)
        self.assertEqual(bounded["budget"]["selected_tokens"], first_record_budget)

    def test_empty_result_is_fully_masked_without_fabricated_memory(self):
        result = self.build([])
        self.assertEqual(tuple(result["cognitive_state_input_ids"].shape), (1, 1, 1))
        self.assertEqual(result["record_mask"].tolist(), [[False]])
        self.assertEqual(result["cognitive_state_attention_mask"].tolist(), [[[False]]])
        self.assertEqual(result["provenance"], [])
        self.assertEqual(result["budget"]["selected_records"], 0)

    def test_record_and_total_token_budgets_are_hard_caps(self):
        items = [self.item("a"), self.item("b", content="second memory")]
        result = self.build(items, max_record_tokens=1, max_total_tokens=1)
        self.assertEqual(result["provenance"], [])
        self.assertEqual(result["budget"]["selected_tokens"], 0)
        self.assertEqual(result["budget"]["omitted_records"], 2)

    def test_adapter_tensors_run_through_native_lcsi_forward_and_generate(self):
        from adgi.native_transformer import NativeTransformerConfig, build_model

        model = build_model(NativeTransformerConfig(
            vocab_size=260, d_model=32, n_layers=2, n_heads=4,
            n_kv_heads=2, d_ff=64, max_seq_len=32, enable_lcsi=True,
        )).eval()
        memory = self.build([self.item()])
        tokens = torch.tensor([[1, 10, 11]], dtype=torch.long)
        with torch.no_grad():
            for layer in model.layers:
                layer.cognitive_state_cross_gate.fill_(0.25)
            output = model(
                tokens,
                cognitive_state_input_ids=memory["cognitive_state_input_ids"],
                cognitive_state_type_ids=memory["cognitive_state_type_ids"],
                cognitive_state_attention_mask=memory["cognitive_state_attention_mask"],
                cognitive_state_mode="cross_attention",
            )
            generated = model.generate(
                tokens,
                max_new_tokens=2,
                cognitive_state_input_ids=memory["cognitive_state_input_ids"],
                cognitive_state_type_ids=memory["cognitive_state_type_ids"],
                cognitive_state_attention_mask=memory["cognitive_state_attention_mask"],
                cognitive_state_mode="cross_attention",
            )
        self.assertEqual(tuple(output["logits"].shape), (1, 3, 260))
        self.assertEqual(tuple(generated.shape), (1, 5))
        self.assertTrue(torch.isfinite(output["logits"]).all().item())

        empty = self.build([])
        with torch.no_grad():
            baseline = model(tokens)["logits"]
            masked = model(
                tokens,
                cognitive_state_input_ids=empty["cognitive_state_input_ids"],
                cognitive_state_type_ids=empty["cognitive_state_type_ids"],
                cognitive_state_attention_mask=empty["cognitive_state_attention_mask"],
                cognitive_state_mode="cross_attention",
            )["logits"]
        self.assertTrue(torch.allclose(baseline, masked, atol=1e-6, rtol=1e-6))

    def test_adapter_rejects_malformed_identity_and_budget(self):
        with self.assertRaises(ValueError):
            self.build([self.item(version=True)])
        with self.assertRaises(ValueError):
            self.build([self.item()], max_total_tokens=0)
        with self.assertRaises(ValueError):
            self.build([self.item()], memory_channel_id=2, evidence_channel_id=2)


    def test_lcsi_cross_attention_gates_and_projections_receive_gradients(self):
        from adgi.native_transformer import NativeTransformerConfig, build_model

        torch.manual_seed(1234)
        model = build_model(NativeTransformerConfig(
            vocab_size=64, d_model=32, n_layers=3, n_heads=4,
            n_kv_heads=2, d_ff=64, max_seq_len=16, enable_lcsi=True,
        )).eval()
        tokens = torch.tensor([[1, 7, 9, 3]], dtype=torch.long)
        memory = torch.randn(1, 3, 32)
        memory_mask = torch.ones(1, 3, dtype=torch.bool)

        with torch.no_grad():
            baseline = model(tokens)["logits"]
            zero_gated = model(
                tokens,
                cognitive_state_vectors=memory,
                cognitive_state_mask=memory_mask,
                cognitive_state_mode="cross_attention",
            )["logits"]
        self.assertTrue(torch.equal(baseline, zero_gated))

        gates = [layer.cognitive_state_cross_gate for layer in model.layers]
        optimizer = torch.optim.SGD(gates, lr=1.0)
        first_loss = model(
            tokens,
            cognitive_state_vectors=memory,
            cognitive_state_mask=memory_mask,
            cognitive_state_mode="cross_attention",
        )["logits"].square().mean()
        first_loss.backward()
        for gate in gates:
            self.assertIsNotNone(gate.grad)
            self.assertTrue(torch.isfinite(gate.grad).all().item())
            self.assertGreater(float(gate.grad.abs().sum()), 0.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        model.zero_grad(set_to_none=True)

        second_loss = model(
            tokens,
            cognitive_state_vectors=memory,
            cognitive_state_mask=memory_mask,
            cognitive_state_mode="cross_attention",
        )["logits"].square().mean()
        second_loss.backward()
        for layer in model.layers:
            for name in (
                "cognitive_state_cross_q",
                "cognitive_state_cross_k",
                "cognitive_state_cross_v",
                "cognitive_state_cross_o",
            ):
                parameter = getattr(layer, name).weight
                self.assertIsNotNone(parameter.grad, name)
                self.assertTrue(torch.isfinite(parameter.grad).all().item(), name)
                self.assertGreater(float(parameter.grad.abs().sum()), 0.0, name)


if __name__ == "__main__":
    unittest.main()
