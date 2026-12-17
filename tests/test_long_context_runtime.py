import hashlib
import unittest

import torch

from adgi.long_context_runtime import LongContextRuntime, RuntimeContextError
from adgi.context_intake import DEFAULT_MAX_REQUEST_BYTES, DEFAULT_MAX_RETAINED_SOURCE_BYTES
from adgi.native_tokenizer import ByteBPETokenizer
from adgi.causal_memory_runtime import CausalMemoryRuntime
from adgi.native_transformer import ADGINativeTransformer, NativeTransformerConfig


class _PassLayer(torch.nn.Module):
    def forward(self, hidden):
        return hidden


class _RuntimeModel(torch.nn.Module):
    def __init__(self, *, n_layers=48, max_seq_len=64, skip_layer=None, enable_lcsi=False):
        super().__init__()
        self.config = type("Config", (), {
            "n_layers": n_layers, "max_seq_len": max_seq_len,
            "d_model": 4, "enable_lcsi": enable_lcsi,
        })()
        self.layers = torch.nn.ModuleList([_PassLayer() for _ in range(n_layers)])
        self.skip_layer = skip_layer
        self.token_embedding = torch.nn.Embedding(260, 4)
        self.anchor = torch.nn.Parameter(torch.zeros(1))
        self.calls = []
        self.memory_conditioned_calls = 0

    def forward(self, input_ids, *, compute_logits, return_hidden_states, **kwargs):
        self.calls.append(tuple(input_ids.shape))
        if kwargs.get("cognitive_state_vectors") is not None:
            self.memory_conditioned_calls += 1
        hidden = torch.nn.functional.one_hot(input_ids % 4, num_classes=4).float()
        for index, layer in enumerate(self.layers):
            if index != self.skip_layer:
                hidden = layer(hidden)
        return {"hidden_states": hidden}


class _FailOnSecondWindowModel(_RuntimeModel):
    def forward(self, input_ids, *, compute_logits, return_hidden_states, **kwargs):
        if len(self.calls) == 1:
            raise RuntimeError("injected second-window failure")
        return super().forward(
            input_ids,
            compute_logits=compute_logits,
            return_hidden_states=return_hidden_states,
            **kwargs,
        )


class LongContextRuntimeTests(unittest.TestCase):
    def setUp(self):
        self.model = _RuntimeModel()
        self.tokenizer = ByteBPETokenizer()
        self.runtime = LongContextRuntime(
            self.model, self.tokenizer, chunk_tokens=64, max_input_bytes=4 * 1024 * 1024
        )

    def test_process_request_enforces_exact_serialized_prompt_budget_before_model_call(self):
        model = _RuntimeModel(max_seq_len=64)
        runtime = LongContextRuntime(model, self.tokenizer, chunk_tokens=64)
        raw = "用户输入".encode("utf-8")
        serialized = "<system>policy</system><history>previous turn</history><user>用户输入</user>"
        source, budget = runtime.process_request(
            "budget-ok", raw, serialized_prompt=serialized,
            context_window_tokens=1000, output_reserve_tokens=10,
        )
        self.assertEqual(source.raw_bytes, serialized.encode("utf-8"))
        self.assertEqual(budget.prompt_tokens, len(self.tokenizer.encode(serialized, add_bos=False, add_eos=False)))
        self.assertEqual(sum(shape[1] for shape in model.calls), budget.prompt_tokens)
        self.assertEqual(b"".join(runtime.get_evidence_bytes(span) for span in source.spans), serialized.encode("utf-8"))

    def test_process_request_tokenizes_exact_serialization_once(self):
        model = _RuntimeModel(max_seq_len=64)
        tokenizer = ByteBPETokenizer()
        original_encode = tokenizer.encode
        calls = []
        def counted_encode(*args, **kwargs):
            calls.append(args[0])
            return original_encode(*args, **kwargs)
        tokenizer.encode = counted_encode
        runtime = LongContextRuntime(model, tokenizer, chunk_tokens=64)
        raw = "问题".encode("utf-8")
        serialized = "<system>policy</system><user>问题</user>"
        source, budget = runtime.process_request(
            "single-tokenization", raw, serialized_prompt=serialized,
            context_window_tokens=1000, output_reserve_tokens=10,
        )
        self.assertEqual(calls, [serialized])
        self.assertEqual(source.token_count, budget.prompt_tokens)
        self.assertEqual(sum(shape[1] for shape in model.calls), budget.prompt_tokens)

    def test_process_request_rejects_over_budget_before_any_model_call_or_state_commit(self):
        model = _RuntimeModel(max_seq_len=64)
        runtime = LongContextRuntime(model, self.tokenizer, chunk_tokens=64)
        with self.assertRaisesRegex(RuntimeContextError, "exceeds context window"):
            runtime.process_request(
                "budget-over", b"payload", serialized_prompt="payload" + "x" * 94,
                context_window_tokens=100, output_reserve_tokens=10,
            )
        self.assertEqual(model.calls, [])
        self.assertNotIn("budget-over", runtime.sources)
        self.assertEqual(runtime._retained_bytes, 0)

    def test_default_byte_limits_are_separate_configurable_safety_guards(self):
        self.assertEqual(self.runtime.max_input_bytes, DEFAULT_MAX_REQUEST_BYTES)
        self.assertEqual(self.runtime.max_retained_bytes, DEFAULT_MAX_RETAINED_SOURCE_BYTES)
        self.assertGreater(self.runtime.max_input_bytes, 614400)
        self.assertEqual(DEFAULT_MAX_REQUEST_BYTES, 4 * 1024 * 1024)

    def test_exact_utf8_roundtrip_and_chunk_coverage(self):
        text = ("第一段 café 数据\n" * 7) + "终"
        source = self.runtime.process_text("turn-1", text)
        self.assertEqual(source.raw_bytes, text.encode("utf-8"))
        self.assertEqual(source.sha256, hashlib.sha256(source.raw_bytes).hexdigest())
        self.assertEqual(b"".join(self.runtime.get_evidence_bytes(s) for s in source.spans), source.raw_bytes)
        self.assertEqual(source.spans[0].byte_start, 0)
        self.assertEqual(source.spans[-1].byte_end, len(source.raw_bytes))
        for left, right in zip(source.spans, source.spans[1:]):
            self.assertEqual(left.byte_end, right.byte_start)
            self.assertEqual(left.token_end, right.token_start)
        self.assertTrue(all(call[1] <= 64 for call in self.model.calls))

    def test_multiturn_sources_remain_retrievable_with_exact_evidence(self):
        first = self.runtime.process_text("turn-1", "The order is 42 and delivery is tomorrow.")
        second = self.runtime.process_text("turn-2", "The customer changed delivery to Friday.")
        matches = self.runtime.retrieve_evidence("delivery Friday", top_k=5)
        self.assertTrue(matches)
        self.assertEqual(matches[0].source_id, "turn-2")
        self.assertEqual(self.runtime.get_evidence_bytes(matches[0]).decode("utf-8"), matches[0].text)
        self.assertEqual(first.raw_bytes, b"The order is 42 and delivery is tomorrow.")
        self.assertEqual(second.raw_bytes, b"The customer changed delivery to Friday.")

    def test_source_scoped_retrieval_cannot_mix_other_sources(self):
        self.runtime.process_text("tenant-a-doc", "The order delivery is Friday.")
        self.runtime.process_text("tenant-b-doc", "The order delivery is Monday.")
        scoped = self.runtime.retrieve_evidence(
            "order delivery", top_k=10, source_ids=("tenant-a-doc",),
        )
        self.assertTrue(scoped)
        self.assertEqual({span.source_id for span in scoped}, {"tenant-a-doc"})
        with self.assertRaisesRegex(RuntimeContextError, "sources are unavailable"):
            self.runtime.retrieve_evidence(
                "order delivery", source_ids=("missing-source",),
            )
        with self.assertRaisesRegex(RuntimeContextError, "duplicates"):
            self.runtime.retrieve_evidence(
                "order delivery", source_ids=("tenant-a-doc", "tenant-a-doc"),
            )

    def test_rejects_input_over_configured_four_mib_safety_guard(self):
        runtime = LongContextRuntime(
            self.model, self.tokenizer, chunk_tokens=8, max_input_bytes=4 * 1024 * 1024
        )
        with self.assertRaises(RuntimeContextError):
            runtime.process_text("too-large", "x" * (4 * 1024 * 1024 + 1))
        self.assertNotIn("too-large", runtime.sources)

    def test_rejects_noncanonical_layer_count_and_nonreversible_tokenizer(self):
        with self.assertRaises(RuntimeContextError):
            LongContextRuntime(_RuntimeModel(n_layers=47), self.tokenizer, chunk_tokens=64)
        class BadTokenizer:
            def encode(self, text, *, add_bos=True, add_eos=False):
                return [999]
        runtime = LongContextRuntime(self.model, BadTokenizer(), chunk_tokens=64)
        with self.assertRaises(RuntimeContextError):
            runtime.process_text("bad-tokenizer", "evidence")

    def test_every_physical_layer_is_instrumented_for_each_window(self):
        text = "a" * 140
        source = self.runtime.process_text("layer-proof", text)
        self.assertEqual(len(source.spans), 3)
        skipped = _RuntimeModel(skip_layer=7)
        runtime = LongContextRuntime(skipped, self.tokenizer, chunk_tokens=64)
        with self.assertRaises(RuntimeContextError):
            runtime.process_text("skip-proof", text)
        self.assertEqual(len(skipped.layers[0]._forward_hooks), 0)

    def test_learned_causal_memory_conditions_later_turn_and_returns_source_evidence(self):
        model = _RuntimeModel(enable_lcsi=True)
        memory = CausalMemoryRuntime(d_model=4, n_heads=2, capacity=8, retrieval_slots=2)
        runtime = LongContextRuntime(
            model, self.tokenizer, chunk_tokens=64, causal_memory=memory
        )
        first = runtime.process_text(
            "turn-1", "The shipment reference is ZX-41.", session_id="session-A"
        )
        second = runtime.process_text(
            "turn-2", "The delivery window changed to Friday.", session_id="session-A"
        )
        self.assertIsNotNone(first.spans[0].memory_id)
        self.assertIsNotNone(second.spans[0].memory_id)
        self.assertIn(first.spans[0].memory_id, second.spans[0].retrieved_memory_ids)
        state = runtime._session_memory_states["session-A"]
        second_memory_index = int(
            (state.memory_ids[0] == second.spans[0].memory_id).nonzero(as_tuple=True)[0].item()
        )
        self.assertIn(
            first.spans[0].memory_id,
            state.parent_memory_ids[0, second_memory_index].tolist(),
        )
        self.assertTrue(
            all(timestamp < runtime._session_positions["session-A"]
                for timestamp in state.timestamps[0].tolist())
        )
        self.assertGreater(model.memory_conditioned_calls, 0)
        self.assertEqual(
            runtime.retrieve_causal_evidence("shipment ZX-41", session_id="session-B"),
            [],
        )
        retrieved = runtime.retrieve_causal_evidence("shipment ZX-41", session_id="session-A")
        self.assertTrue(retrieved)
        self.assertIn("turn-1", {span.source_id for span in retrieved})
        for span in retrieved:
            self.assertEqual(runtime.get_evidence_bytes(span).decode("utf-8"), span.text)

    def test_release_source_reclaims_retained_bytes_and_allows_reingestion(self):
        source = self.runtime.process_text("release-me", "retained source bytes")
        self.assertEqual(self.runtime._retained_bytes, len(source.raw_bytes))
        self.assertTrue(self.runtime.release_source("release-me"))
        self.assertNotIn("release-me", self.runtime.sources)
        self.assertEqual(self.runtime._retained_bytes, 0)
        self.assertFalse(self.runtime.release_source("release-me"))
        replacement = self.runtime.process_text("release-me", "new source bytes")
        self.assertEqual(replacement.raw_bytes, b"new source bytes")

    def test_release_source_preserves_other_sources_without_causal_memory(self):
        self.runtime.process_text("shared-one", "first source", session_id="shared")
        self.runtime.process_text("shared-two", "second source", session_id="shared")
        self.assertTrue(self.runtime.release_source("shared-one"))
        self.assertNotIn("shared-one", self.runtime.sources)
        self.assertIn("shared-two", self.runtime.sources)
        self.assertEqual(self.runtime._session_sources["shared"], {"shared-two"})
        self.assertEqual(self.runtime._retained_bytes, len(b"second source"))

    def test_shared_causal_memory_source_release_requires_whole_session_release(self):
        model = _RuntimeModel(enable_lcsi=True)
        memory = CausalMemoryRuntime(d_model=4, n_heads=2, capacity=8, retrieval_slots=2)
        runtime = LongContextRuntime(
            model, self.tokenizer, chunk_tokens=64, causal_memory=memory,
        )
        runtime.process_text("session-doc-1", "The shipment reference is ZX-41.", session_id="session-A")
        runtime.process_text("session-doc-2", "The delivery window changed to Friday.", session_id="session-A")
        with self.assertRaisesRegex(RuntimeContextError, "shared causal-memory session"):
            runtime.release_source("session-doc-1")
        self.assertIn("session-doc-1", runtime.sources)
        self.assertIn("session-doc-2", runtime.sources)
        self.assertEqual(runtime.release_session("session-A"), 2)
        self.assertEqual(runtime.sources, {})
        self.assertEqual(runtime._retained_bytes, 0)
        self.assertNotIn("session-A", runtime._session_memory_states)
        self.assertNotIn("session-A", runtime._session_memory_evidence)
        self.assertFalse(runtime.release_session("session-A"))

    def test_real_48_layer_transformer_uses_causal_memory_on_later_windows(self):
        config = NativeTransformerConfig(
            vocab_size=260,
            d_model=16,
            n_layers=48,
            n_heads=4,
            n_kv_heads=2,
            d_ff=32,
            max_seq_len=64,
            enable_lcsi=True,
        )
        model = ADGINativeTransformer(config)
        memory = CausalMemoryRuntime(d_model=16, n_heads=4, capacity=8, retrieval_slots=2)
        runtime = LongContextRuntime(
            model, self.tokenizer, chunk_tokens=64, causal_memory=memory
        )
        source = runtime.process_text(
            "actual-48-layer",
            "A" * 130,
            session_id="actual-session",
        )
        self.assertEqual(len(source.spans), 3)
        self.assertTrue(all(span.memory_id is not None for span in source.spans))
        self.assertTrue(all(span.retrieved_memory_ids for span in source.spans[1:]))
        self.assertEqual(
            b"".join(runtime.get_evidence_bytes(span) for span in source.spans),
            source.raw_bytes,
        )
        self.assertEqual(len(model.layers), 48)

    def test_failed_later_window_does_not_commit_partial_source_or_session_memory(self):
        model = _FailOnSecondWindowModel(enable_lcsi=True)
        memory = CausalMemoryRuntime(d_model=4, n_heads=2, capacity=8, retrieval_slots=2)
        runtime = LongContextRuntime(
            model, self.tokenizer, chunk_tokens=8, causal_memory=memory
        )
        with self.assertRaisesRegex(RuntimeError, "injected second-window failure"):
            runtime.process_text(
                "atomic-source",
                "A" * 24,
                session_id="atomic-session",
            )

        self.assertNotIn("atomic-source", runtime.sources)
        self.assertEqual(runtime._retained_bytes, 0)
        self.assertNotIn("atomic-session", runtime._session_memory_states)
        self.assertNotIn("atomic-session", runtime._session_positions)
        self.assertNotIn("atomic-session", runtime._session_memory_evidence)
        self.assertEqual(len(model.layers[0]._forward_hooks), 0)

        # A failed attempt must not reserve the source ID or poison a retry.
        model.forward = _RuntimeModel.forward.__get__(model, _RuntimeModel)
        recovered = runtime.process_text(
            "atomic-source",
            "A" * 24,
            session_id="atomic-session",
        )
        self.assertEqual(recovered.raw_bytes, b"A" * 24)
        self.assertIn("atomic-session", runtime._session_memory_states)

    def test_causal_memory_requires_lcsi_enabled_model(self):
        memory = CausalMemoryRuntime(d_model=4, n_heads=2)
        with self.assertRaises(RuntimeContextError):
            LongContextRuntime(self.model, self.tokenizer, chunk_tokens=64, causal_memory=memory)

    def test_one_mib_ingress_fits_configurable_four_mib_raw_guard(self):
        # This is an ingress/partition contract test using a lightweight test double.
        # Real 48-layer compute is separately exercised by the native-model test and benchmark CLI.
        model = _RuntimeModel(max_seq_len=4096)
        runtime = LongContextRuntime(
            model, self.tokenizer, chunk_tokens=4096, max_input_bytes=4 * 1024 * 1024
        )
        text = "x" * (1024 * 1024)
        source = runtime.process_bytes("one-mib-input", text.encode("utf-8"))
        self.assertEqual(len(source.raw_bytes), 1024 * 1024)
        self.assertEqual(source.token_count, 1024 * 1024)
        self.assertEqual(len(source.spans), 256)
        self.assertEqual(source.spans[0].byte_start, 0)
        self.assertEqual(source.spans[-1].byte_end, 1024 * 1024)
        self.assertEqual(sum(span.byte_end - span.byte_start for span in source.spans), 1024 * 1024)
        self.assertEqual(len(model.calls), 256)
        self.assertTrue(all(call == (1, 4096) for call in model.calls))
        self.assertEqual(
            b"".join(runtime.get_evidence_bytes(span) for span in source.spans),
            source.raw_bytes,
        )

    def test_raw_byte_ingress_rejects_invalid_utf8_without_replacement(self):
        with self.assertRaises(RuntimeContextError):
            self.runtime.process_bytes("invalid-utf8", b"prefix\xffsuffix")
        self.assertNotIn("invalid-utf8", self.runtime.sources)

    def test_total_retained_raw_source_bytes_are_bounded(self):
        runtime = LongContextRuntime(
            self.model,
            self.tokenizer,
            chunk_tokens=64,
            max_input_bytes=100,
            max_retained_bytes=100,
        )
        runtime.process_text("first", "a" * 60)
        with self.assertRaises(RuntimeContextError):
            runtime.process_text("second", "b" * 50)
        self.assertNotIn("second", runtime.sources)
        self.assertEqual(runtime._retained_bytes, 60)

    def test_duplicate_source_ids_fail_closed(self):
        self.runtime.process_text("stable-id", "source")
        with self.assertRaises(RuntimeContextError):
            self.runtime.process_text("stable-id", "replacement")


if __name__ == "__main__":
    unittest.main()
