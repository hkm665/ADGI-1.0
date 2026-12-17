import hashlib
import unittest

import torch

from adgi.long_context_runtime import LongContextRuntime, RuntimeContextError
from adgi.native_tokenizer import ByteBPETokenizer


class _RuntimeModel(torch.nn.Module):
    def __init__(self, *, n_layers=48, max_seq_len=64):
        super().__init__()
        self.config = type("Config", (), {"n_layers": n_layers, "max_seq_len": max_seq_len})()
        self.layers = [object() for _ in range(n_layers)]
        self.anchor = torch.nn.Parameter(torch.zeros(1))
        self.calls = []

    def forward(self, input_ids, *, compute_logits, return_hidden_states):
        self.calls.append(tuple(input_ids.shape))
        hidden = torch.nn.functional.one_hot(input_ids % 4, num_classes=4).float()
        return {"hidden_states": hidden, "executed_layers": self.config.n_layers}


class LongContextRuntimeTests(unittest.TestCase):
    def setUp(self):
        self.model = _RuntimeModel()
        self.tokenizer = ByteBPETokenizer()
        self.runtime = LongContextRuntime(
            self.model, self.tokenizer, chunk_tokens=64, max_input_bytes=614400
        )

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

    def test_rejects_input_over_600kib_without_truncating(self):
        runtime = LongContextRuntime(
            self.model, self.tokenizer, chunk_tokens=8, max_input_bytes=614400
        )
        with self.assertRaises(RuntimeContextError):
            runtime.process_text("too-large", "x" * 614401)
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

    def test_duplicate_source_ids_fail_closed(self):
        self.runtime.process_text("stable-id", "source")
        with self.assertRaises(RuntimeContextError):
            self.runtime.process_text("stable-id", "replacement")


if __name__ == "__main__":
    unittest.main()
