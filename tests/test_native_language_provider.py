import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from adgi.language_provider import LanguageRequest, configure_language_provider
from adgi.native_sft_data import SemanticSFTExample, _prompt as sft_prompt
from adgi.native_language_provider import (
    NativeLanguageProviderError,
    NativeTransformerLanguageProvider,
)
from adgi.native_transformer import ByteTokenizer, NativeTransformerConfig, build_model
from adgi.native_training import save_native_checkpoint
from adgi.nlp_system import NLPSystem


class FakeNativeModel:
    def __init__(self, response, max_seq_len=1024):
        self.config = NativeTransformerConfig(
            vocab_size=260, d_model=32, n_layers=1, n_heads=4,
            n_kv_heads=2, d_ff=64, max_seq_len=max_seq_len,
        )
        self.response = response
        self.tokenizer = ByteTokenizer()

    def to(self, device):
        return self

    def eval(self):
        return self

    def generate(self, input_ids, *, max_new_tokens, eos_token_id):
        self.last_input_length = int(input_ids.shape[1])
        output = self.tokenizer.encode(
            json.dumps(self.response, ensure_ascii=False, separators=(",", ":")),
            add_bos=False,
            add_eos=True,
        )
        if len(output) > max_new_tokens:
            raise AssertionError("test response exceeds generation budget")
        suffix = torch.tensor([output], dtype=torch.long, device=input_ids.device)
        return torch.cat((input_ids, suffix), dim=1)


class FakeLCSINativeModel(FakeNativeModel):
    def __init__(self, response, max_seq_len=1024):
        super().__init__(response, max_seq_len=max_seq_len)
        self.config = NativeTransformerConfig(
            vocab_size=260, d_model=32, n_layers=1, n_heads=4,
            n_kv_heads=2, d_ff=64, max_seq_len=max_seq_len, enable_lcsi=True,
        )
        self.encoded_state = None
        self.generation_state = None

    def encode_cognitive_state_records(self, input_ids, type_ids, attention_mask):
        self.encoded_state = (input_ids.detach().clone(), type_ids.detach().clone(),
                              attention_mask.detach().clone())
        return torch.ones((input_ids.shape[0], input_ids.shape[1], 32),
                          device=input_ids.device), attention_mask.bool().any(dim=2)

    def generate(self, input_ids, *, max_new_tokens, eos_token_id, **kwargs):
        self.generation_state = kwargs
        return super().generate(input_ids, max_new_tokens=max_new_tokens, eos_token_id=eos_token_id)


def valid_frame():
    return {
        "operation_hint": "查询",
        "arguments": {"employee_id": "E-100"},
    }


class NativeTransformerLanguageProviderTests(unittest.TestCase):
    def make_provider(self, response=None):
        return NativeTransformerLanguageProvider(
            FakeNativeModel(valid_frame() if response is None else response),
            model_version="test-checkpoint-v1",
            checkpoint_digest="a" * 64,
        )

    def test_lcsi_provider_encodes_only_typed_non_authoritative_state(self):
        model = FakeLCSINativeModel(valid_frame(), max_seq_len=4096)
        provider = NativeTransformerLanguageProvider(
            model, cognitive_state_mode="cross_attention",
        )
        context = {
            "recent_turns": [
                {"turn_id": "u1", "role": "user", "source": "user_input", "content": "我需要北京的酒店"},
                {"turn_id": "a1", "role": "assistant", "source": "model", "content": "你想住在北京"},
                {"turn_id": "u2", "role": "user", "source": "user_input", "content": "预算每晚一千元以内"},
            ],
            "prior_interpretation_candidates": [
                {"epistemic_status": "candidate_not_verified_fact",
                 "semantic_frame": {"constraints": [{"field": "city", "value": "北京"}]}},
                {"epistemic_status": "verified_fact",
                 "semantic_frame": {"constraints": [{"field": "budget", "value": 1000}]}},
            ],
            "discourse_update_ledger": [
                {"target_turn_id": "u1", "target_validation": {"status": "resolved_user_turn"},
                 "epistemic_status": "candidate_not_verified_fact", "applied": False,
                 "update": {"update_type": "supplement", "new_value": "北京"}},
                {"target_turn_id": "missing", "target_validation": {"status": "resolved_user_turn"},
                 "epistemic_status": "candidate_not_verified_fact", "applied": False,
                 "update": {"update_type": "correct", "new_value": "上海"}},
            ],
        }
        result = provider.generate_intent_draft(LanguageRequest(
            request_id="native-lcsi-state",
            text="帮我找酒店",
            context=context,
        ))
        self.assertEqual(result.intent_draft["operation_hint"], "查询")
        self.assertEqual(result.raw_response["cognitive_state"]["record_count"], 4)
        self.assertEqual(result.raw_response["cognitive_state"]["mode"], "cross_attention")
        ids, types, mask = model.encoded_state
        self.assertEqual(tuple(ids.shape[:2]), (1, 4))
        channel_ids = [int(types[0, index, 0].item()) for index in range(4)]
        self.assertEqual(channel_ids, [0, 0, 1, 2])
        self.assertEqual(model.generation_state["cognitive_state_mode"], "cross_attention")
        self.assertIn("cognitive_state_vectors", model.generation_state)
        self.assertTrue(torch.equal(mask.bool().any(dim=2), torch.ones((1, 4), dtype=torch.bool)))

    def test_lcsi_provider_injects_authorized_cmr_materialization_as_memory_channel(self):
        model = FakeLCSINativeModel(valid_frame(), max_seq_len=4096)
        provider = NativeTransformerLanguageProvider(
            model, cognitive_state_mode="cross_attention",
        )
        memory_item = {
            "memory_id": "memory-1", "version": 2,
            "entity_type": "FACT", "content": "员工 E-100 属于销售部",
            "status": "ACTIVE", "confidence": 0.91, "reliability": 0.88,
            "recorded_at": "2026-12-16T00:00:00+00:00",
            "valid_from": None, "valid_to": None,
            "source_refs": ["conversation:c1", "turn:t1"],
            "source_hash": "sha256-source",
            "metadata": {"epistemic_status": "SUPPORTED"},
            "priority": 0.9, "query_relevance": 1.0,
            "semantic_relevance": 0.0, "score_components": {"confidence": 0.1},
            "causal_relations": [],
        }
        context = {
            "retrieved_memory": {
                "status": "loaded",
                "items": [memory_item],
                "handles": [{"memory_id": "memory-1", "version": 2}],
            },
        }
        result = provider.generate_intent_draft(LanguageRequest(
            request_id="native-cmr-memory", text="员工 E-100 属于哪个部门？",
            context=context,
        ))
        self.assertEqual(result.raw_response["cognitive_state"]["memory"]["selected_records"], 1)
        self.assertEqual(
            result.raw_response["cognitive_state"]["memory"]["provenance"][0]["handle"],
            {"memory_id": "memory-1", "version": 2},
        )
        self.assertIn("cognitive_state_vectors", model.generation_state)
        ids, types, mask = model.encoded_state
        self.assertEqual(tuple(ids.shape[:2]), (1, 1))
        self.assertTrue(mask.bool().all().item())
        self.assertEqual(int(types[0, 0, 0].item()), 3)

    def test_lcsi_budget_fairly_preserves_user_interpretation_and_update_channels(self):
        model = FakeLCSINativeModel(valid_frame(), max_seq_len=50000)
        provider = NativeTransformerLanguageProvider(model)
        turns = [
            {"turn_id": f"u{index}", "role": "user", "source": "user_input",
             "content": f"用户原始陈述 {index}：" + ("预算与时间约束" * 40)}
            for index in range(16)
        ]
        context = {
            "recent_turns": turns,
            "prior_interpretation_candidates": [
                {"epistemic_status": "candidate_not_verified_fact",
                 "semantic_frame": {"interpretation": f"候选解释 {index}：" + ("推测" * 80)}}
                for index in range(8)
            ],
            "discourse_update_ledger": [
                {"target_turn_id": f"u{index}", "target_validation": {"status": "resolved_user_turn"},
                 "epistemic_status": "candidate_not_verified_fact", "applied": False,
                 "update": {"update_type": "correct", "new_value": f"修正值 {index}：" + ("更正" * 80)}}
                for index in range(8)
            ],
        }
        provider.generate_intent_draft(LanguageRequest(
            request_id="native-lcsi-fair-budget",
            text="请继续处理",
            context=context,
        ))
        _, types, mask = model.encoded_state
        valid_types = types[mask.bool()]
        counts = {channel: int((valid_types == channel).sum().item()) for channel in (0, 1, 2)}
        self.assertEqual(counts, {0: 1024, 1: 512, 2: 512})
        self.assertEqual(int(mask.sum().item()), 2048)

    def test_lcsi_does_not_reintroduce_history_dropped_by_prompt_budget(self):
        model = FakeLCSINativeModel(valid_frame(), max_seq_len=1024)
        provider = NativeTransformerLanguageProvider(model)
        context = {
            "recent_turns": [
                {"turn_id": f"old-{index}", "role": "user", "source": "user_input",
                 "content": "旧上下文" * 400}
                for index in range(8)
            ],
            "prior_interpretation_candidates": [],
            "discourse_update_ledger": [],
        }
        result = provider.generate_intent_draft(LanguageRequest(
            request_id="native-lcsi-budget",
            text="当前问题：查员工",
            context=context,
            max_tokens=64,
        ))
        self.assertTrue(result.raw_response["context_truncated"])
        self.assertEqual(result.raw_response["cognitive_state"]["record_count"], 0)
        self.assertIsNone(model.encoded_state)
        self.assertNotIn("cognitive_state_vectors", model.generation_state)

    def test_from_checkpoint_restores_trained_lcsi_reader_mode(self):
        config = NativeTransformerConfig(
            vocab_size=260, d_model=32, n_layers=1, n_heads=4,
            n_kv_heads=2, d_ff=64, max_seq_len=128, enable_lcsi=True,
        )
        model = build_model(config)
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "lcsi-cross-attention.pt"
            save_native_checkpoint(
                checkpoint,
                model,
                training_state={
                    "training_config": {"cognitive_state_mode": "cross_attention"},
                },
                tokenizer_metadata={"tokenizer": "utf8-byte-v1"},
            )
            provider = NativeTransformerLanguageProvider.from_checkpoint(checkpoint)
        self.assertEqual(provider.cognitive_state_mode, "cross_attention")
        self.assertTrue(provider.model.config.enable_lcsi)

    def test_from_checkpoint_rejects_cross_attention_mode_without_lcsi(self):
        config = NativeTransformerConfig(
            vocab_size=260, d_model=32, n_layers=1, n_heads=4,
            n_kv_heads=2, d_ff=64, max_seq_len=128, enable_lcsi=False,
        )
        model = build_model(config)
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "invalid-mode.pt"
            save_native_checkpoint(
                checkpoint,
                model,
                training_state={
                    "training_config": {"cognitive_state_mode": "cross_attention"},
                },
                tokenizer_metadata={"tokenizer": "utf8-byte-v1"},
            )
            with self.assertRaisesRegex(NativeLanguageProviderError, "requires an LCSI-enabled"):
                NativeTransformerLanguageProvider.from_checkpoint(checkpoint)

    def test_native_model_emits_validated_semantic_candidate(self):
        provider = self.make_provider()
        result = provider.generate_intent_draft(LanguageRequest(
            request_id="native-1",
            text="查询员工 E-100 的当前部门",
            context={"recent_turns": [], "prior_interpretation_candidates": []},
        ))
        self.assertEqual(result.provider, "adgi-native-transformer")
        self.assertEqual(result.model_version, "test-checkpoint-v1")
        self.assertEqual(result.intent_draft["arguments"]["employee_id"], "E-100")
        self.assertTrue(result.raw_response["output_validated"])
        self.assertGreater(result.raw_response["prompt_token_count"], 0)
        self.assertEqual(
            result.raw_response["prompt_token_count"],
            provider.model.last_input_length,
        )
        self.assertEqual(
            result.raw_response["active_context_window_tokens"],
            provider.model.config.max_seq_len,
        )
        self.assertEqual(
            result.raw_response["prompt_token_count"]
            + result.raw_response["output_reserve_tokens"]
            + result.raw_response["remaining_context_tokens"],
            result.raw_response["active_context_window_tokens"],
        )
        self.assertGreaterEqual(result.raw_response["remaining_context_tokens"], 0)

    def test_short_context_checkpoint_reserves_dynamic_output_budget(self):
        model = FakeNativeModel({"operation_hint": "查询", "arguments": {}}, max_seq_len=256)
        provider = NativeTransformerLanguageProvider(model)
        result = provider.generate_intent_draft(LanguageRequest(
            request_id="native-short-window",
            text="查员工",
            context={},
            max_tokens=256,
        ))
        self.assertEqual(result.intent_draft["operation_hint"], "查询")
        self.assertLessEqual(result.raw_response["generated_token_count"], 256)

    def test_sft_and_inference_share_identical_prompt_bytes(self):
        text = "查询员工 E-100 的当前部门"
        context = {"recent_turns": [{"role": "user", "content": "上一轮"}]}
        training_prompt = sft_prompt(SemanticSFTExample(
            example_id="prompt-contract",
            group_id="entity-lookup",
            text=text,
            target={"operation_hint": "查询", "arguments": {}},
            context=context,
        ))
        provider = NativeTransformerLanguageProvider(
            FakeNativeModel(valid_frame()),
            prompt_contract_version="adgi-semantic-frame-prompt-v2",
        )
        inference_prompt = provider._prompt(text, context)
        self.assertEqual(training_prompt, inference_prompt)

    def test_native_prompt_requests_the_same_complete_frame_as_sft(self):
        provider = NativeTransformerLanguageProvider(
            FakeNativeModel(valid_frame()),
            prompt_contract_version="adgi-semantic-frame-prompt-v2",
        )
        prompt = provider._prompt("查询员工 E-100", {})
        for field in (
            "operation_hint", "arguments", "speech_act", "entities", "relations",
            "constraints", "temporal_context", "coreferences", "ambiguities",
            "clarification_questions", "discourse_updates",
        ):
            with self.subTest(field=field):
                self.assertIn(field, prompt)
        self.assertIn("Never invent facts", prompt)

    def test_native_output_cannot_claim_execution_authority(self):
        unsafe = valid_frame()
        unsafe["capability_id"] = "delete_employee"
        provider = self.make_provider(unsafe)
        with self.assertRaisesRegex(Exception, "may not choose/execute"):
            provider.generate_intent_draft(LanguageRequest(
                request_id="native-unsafe", text="删除员工 E-100"))

    def test_malformed_native_output_fails_closed(self):
        class MalformedModel(FakeNativeModel):
            def generate(self, input_ids, *, max_new_tokens, eos_token_id):
                suffix = torch.tensor(
                    [self.tokenizer.encode('{"operation_hint":', add_bos=False)],
                    dtype=torch.long,
                    device=input_ids.device,
                )
                return torch.cat((input_ids, suffix), dim=1)

        provider = NativeTransformerLanguageProvider(MalformedModel(valid_frame()))
        with self.assertRaisesRegex(NativeLanguageProviderError, "complete JSON"):
            provider.generate_intent_draft(LanguageRequest(
                request_id="native-malformed", text="查询员工 E-100"))

    def test_oversized_context_is_trimmed_without_dropping_current_utterance(self):
        provider = self.make_provider()
        context = {
            "recent_turns": [
                {"turn_id": f"old-{index}", "role": "user",
                 "content": "旧上下文" * 400, "source": "user_input"}
                for index in range(8)
            ],
            "prior_interpretation_candidates": [],
        }
        result = provider.generate_intent_draft(LanguageRequest(
            request_id="native-context",
            text="当前问题：查询员工 E-100",
            context=context,
            max_tokens=256,
        ))
        self.assertEqual(result.intent_draft["operation_hint"], "查询")
        self.assertTrue(result.raw_response["context_truncated"])
        self.assertEqual(
            result.raw_response["context_continuity_status"],
            "incomplete_requires_clarification",
        )
        token_loss = result.raw_response["context_loss_manifest"]["native_token_budget"]
        self.assertGreater(token_loss["dropped_turn_count"], 0)
        self.assertEqual(len(token_loss["dropped_ids_sha256"]), 64)

    def test_oversized_discourse_update_ledger_is_trimmed_and_audited(self):
        model = FakeNativeModel({"operation_hint": "查询", "arguments": {}}, max_seq_len=512)
        provider = NativeTransformerLanguageProvider(model)
        context = {
            "discourse_update_ledger": [
                {"event_id": f"update-{index}", "update": {"rationale": "历史纠正" * 250}}
                for index in range(8)
            ],
            "recent_turns": [],
            "prior_interpretation_candidates": [],
        }
        result = provider.generate_intent_draft(LanguageRequest(
            request_id="native-update-ledger-budget",
            text="查员工",
            context=context,
            max_tokens=64,
        ))
        self.assertEqual(result.intent_draft["operation_hint"], "查询")
        self.assertTrue(result.raw_response["context_truncated"])
        loss = result.raw_response["context_loss_manifest"]["native_token_budget"]
        self.assertGreater(loss["dropped_update_event_count"], 0)
        self.assertEqual(loss["dropped_turn_count"], 0)
        self.assertEqual(len(loss["dropped_ids_sha256"]), 64)
        self.assertTrue(loss["dropped_update_event_ids_preview"])
        self.assertEqual(len(context["discourse_update_ledger"]), 8)

    def test_nlp_system_prefers_explicit_native_checkpoint_configuration(self):
        configure_language_provider(None)
        sentinel = self.make_provider()
        with patch.dict("os.environ", {
            "ADGI_NATIVE_CHECKPOINT": "/tmp/adgi-native-test.pt",
            "ADGI_NATIVE_DEVICE": "cpu",
            "ADGI_LLM_API_BASE": "https://provider.example/v1",
            "ADGI_LLM_MODEL": "external-model",
            "ADGI_LLM_API_KEY": "test-key",
        }, clear=True):
            with patch.object(
                NativeTransformerLanguageProvider,
                "from_checkpoint",
                return_value=sentinel,
            ) as loader:
                system = NLPSystem.from_environment()
        loader.assert_called_once_with("/tmp/adgi-native-test.pt", device="cpu")
        self.assertIs(system.provider, sentinel)


    def test_real_nlp_runtime_provider_and_transformer_preserve_acl_and_empty_mask(self):
        from adgi.causal_memory import CausalMemoryRuntime, MemoryRecord
        from adgi.nlp_system import InMemoryConversationStore, NLPConfig

        model = build_model(NativeTransformerConfig(
            vocab_size=260, d_model=32, n_layers=1, n_heads=4,
            n_kv_heads=2, d_ff=64, max_seq_len=8192, enable_lcsi=True,
        )).eval()
        provider = NativeTransformerLanguageProvider(
            model, cognitive_state_mode="cross_attention",
            model_version="integration-test",
        )
        real_generate = model.generate
        captured = []

        def deterministic_semantic_output(input_ids, **kwargs):
            # Run the real native generation path with its real LCSI tensors;
            # replace only the sampled suffix so this integration test does
            # not depend on random weights producing valid JSON.
            generated = real_generate(input_ids, **kwargs)
            captured.append({
                key: value.detach().clone() if torch.is_tensor(value) else value
                for key, value in kwargs.items()
            })
            response = json.dumps(valid_frame(), ensure_ascii=False, separators=(",", ":"))
            suffix = torch.tensor(
                [ByteTokenizer().encode(response, add_bos=False, add_eos=True)],
                dtype=torch.long, device=input_ids.device,
            )
            return torch.cat((input_ids, suffix), dim=1)

        model.generate = deterministic_semantic_output
        memory = CausalMemoryRuntime()
        try:
            memory.write(MemoryRecord(
                tenant_id="tenant-integration", domain_id="domain-integration",
                idempotency_key="employee-e100", entity_type="FACT",
                content="员工 E-100 属于销售部",
                source_refs=("conversation:integration",), decay_class="STABLE",
                importance=0.9, reliability=0.9, confidence=0.9,
                status="ACTIVE", allowed_subjects=("alice",),
                allowed_purposes=("conversation",),
            ))

            def scope_for(subject):
                return lambda conversation_id: {
                    "subject": subject, "purpose": "conversation",
                    "tenant_id": "tenant-integration", "domain_id": "domain-integration",
                }

            config = NLPConfig(max_tokens=128, memory_token_budget=4096)
            authorized = NLPSystem(
                provider=provider, store=InMemoryConversationStore(), config=config,
                memory_runtime=memory, memory_scope_resolver=scope_for("alice"),
            )
            denied = NLPSystem(
                provider=provider, store=InMemoryConversationStore(), config=config,
                memory_runtime=memory, memory_scope_resolver=scope_for("mallory"),
            )
            authorized_result = authorized.process("authorized-c1", "查询员工 E-100")
            denied_result = denied.process("denied-c1", "查询员工 E-100")

            self.assertEqual(authorized_result["status"], "semantic_frame_drafted")
            self.assertEqual(denied_result["status"], "semantic_frame_drafted")
            self.assertEqual(len(captured), 2)
            authorized_state, denied_state = captured
            self.assertIn("cognitive_state_vectors", authorized_state)
            self.assertIn("cognitive_state_mask", authorized_state)
            self.assertTrue(authorized_state["cognitive_state_mask"].any().item())
            self.assertIn("cognitive_state_vectors", denied_state)
            # The denied request still carries its own user utterance as an
            # unverified dialogue record. Assert that no protected memory
            # record (channel 3) crosses the ACL boundary, rather than
            # incorrectly requiring the entire cognitive state to be empty.
            authorized_cognitive = authorized_result["audit"]["response_body"]["raw_response"]["cognitive_state"]
            denied_cognitive = denied_result["audit"]["response_body"]["raw_response"]["cognitive_state"]
            self.assertEqual(authorized_cognitive["memory"]["selected_records"], 1)
            self.assertEqual(denied_cognitive["memory"]["selected_records"], 0)
            self.assertIn("3", authorized_cognitive["channel_counts"])
            self.assertNotIn("3", denied_cognitive["channel_counts"])
            self.assertGreater(
                int(authorized_state["cognitive_state_mask"].sum().item()),
                int(denied_state["cognitive_state_mask"].sum().item()),
            )
            self.assertEqual(
                authorized_state["cognitive_state_mode"], "cross_attention"
            )
            self.assertEqual(
                denied_state["cognitive_state_mode"], "cross_attention"
            )
        finally:
            memory.close()


if __name__ == "__main__":
    unittest.main()
