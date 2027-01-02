import unittest

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None

from adgi.native_code_transformer import ADGINativeCodeLanguageModel, ADGINativeContextEncoder
from adgi.natural_language_codec import (
    BOS_CODE, DICTIONARY_CODE_BASE, EOS_CODE, RAW_UNICODE_BASE,
)


@unittest.skipIf(torch is None, "PyTorch is required")
class NativeMemoryPrefixTests(unittest.TestCase):
    def _encoder(self):
        torch.manual_seed(1729)
        return ADGINativeContextEncoder(
            [DICTIONARY_CODE_BASE], d_model=16, n_heads=4, n_layers=2,
            dropout=0.0, max_sequence_length=8, causal=True,
        ).eval()

    def test_memory_prefix_changes_continuation_states(self):
        encoder = self._encoder()
        codes = torch.tensor([[BOS_CODE, RAW_UNICODE_BASE + ord("a"), EOS_CODE]])
        memory = torch.randn(1, 3, 16)
        changed_memory = memory + torch.randn_like(memory) * 0.5
        with torch.no_grad():
            original = encoder(codes, memory_states=memory)
            changed = encoder(codes, memory_states=changed_memory)
        self.assertEqual(tuple(original.shape), (1, 3, 16))
        self.assertFalse(torch.allclose(original, changed))

    def test_memory_slots_cannot_read_continuation_tokens(self):
        encoder = self._encoder()
        memory = torch.randn(1, 2, 16)
        prefix = torch.tensor([[BOS_CODE, RAW_UNICODE_BASE + ord("a")]])
        first = torch.cat((prefix, torch.tensor([[EOS_CODE]])), dim=1)
        changed_future = torch.cat((prefix, torch.tensor([[RAW_UNICODE_BASE + ord("z")]])), dim=1)
        with torch.no_grad():
            a = encoder(first, memory_states=memory)
            b = encoder(changed_future, memory_states=memory)
        # The first two continuation states cannot depend on a later code.
        self.assertTrue(torch.allclose(a[:, :2], b[:, :2], atol=1e-6, rtol=1e-6))

    def test_language_model_objective_accepts_memory_prefix(self):
        model = ADGINativeCodeLanguageModel(
            [DICTIONARY_CODE_BASE], d_model=16, n_heads=4, n_layers=1,
            dropout=0.0, max_sequence_length=8,
        )
        inputs = torch.tensor([[BOS_CODE, RAW_UNICODE_BASE + ord("a")]])
        targets = torch.tensor([[RAW_UNICODE_BASE + ord("a"), EOS_CODE]])
        memory = torch.randn(1, 2, 16)
        result = model(inputs, targets, memory_states=memory)
        self.assertEqual(tuple(result["hidden_states"].shape), (1, 2, 16))
        self.assertTrue(torch.isfinite(result["loss"]))

    def test_rejects_invalid_memory_shape_and_noncausal_use(self):
        encoder = self._encoder()
        codes = torch.tensor([[BOS_CODE, EOS_CODE]])
        with self.assertRaisesRegex(ValueError, "batch and width"):
            encoder(codes, memory_states=torch.randn(2, 2, 16))
        with self.assertRaisesRegex(ValueError, "at least one slot"):
            encoder(codes, memory_states=torch.empty(1, 0, 16))
        noncausal = ADGINativeContextEncoder(
            [DICTIONARY_CODE_BASE], d_model=16, n_heads=4, n_layers=1,
            dropout=0.0, max_sequence_length=8, causal=False,
        )
        with self.assertRaisesRegex(ValueError, "causal=True"):
            noncausal(codes, memory_states=torch.randn(1, 2, 16))


    def test_serialized_quantized_memory_runs_through_native_prefix(self):
        from adgi.experimental_memory_serialization import (
            deserialize_quantized_memory,
            quantize_memory_states,
            serialize_quantized_memory,
        )

        model = ADGINativeCodeLanguageModel(
            [DICTIONARY_CODE_BASE], d_model=16, n_heads=4, n_layers=1,
            dropout=0.0, max_sequence_length=8,
        ).eval()
        inputs = torch.tensor([[BOS_CODE, RAW_UNICODE_BASE + ord("a")]])
        memory = torch.randn(1, 2, 16)
        quantized, scales = quantize_memory_states(memory)
        blob = serialize_quantized_memory(quantized, scales)
        restored, _, _ = deserialize_quantized_memory(blob)
        with torch.no_grad():
            direct = model(inputs, memory_states=restored)["hidden_states"]
            roundtrip, _, _ = deserialize_quantized_memory(blob)
            replayed = model(inputs, memory_states=roundtrip)["hidden_states"]
        self.assertEqual(len(blob), 17 + 1 * 2 * 4 + 1 * 2 * 16)
        self.assertTrue(torch.equal(restored, roundtrip))
        self.assertTrue(torch.allclose(direct, replayed, atol=0.0, rtol=0.0))
        self.assertTrue(torch.isfinite(replayed).all())


if __name__ == "__main__":
    unittest.main()
