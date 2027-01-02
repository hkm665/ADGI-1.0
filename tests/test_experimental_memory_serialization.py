import unittest

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None

from adgi.experimental_memory_serialization import (
    dequantize_memory_states,
    fake_quantize_memory_states,
    deserialize_quantized_memory,
    quantize_memory_states,
    serialize_quantized_memory,
)


@unittest.skipIf(torch is None, "PyTorch is required")
class ExperimentalMemorySerializationTests(unittest.TestCase):
    def test_roundtrip_has_exact_byte_accounting_and_bounded_error(self):
        torch.manual_seed(1729)
        memory = torch.randn(2, 3, 16, dtype=torch.float32)
        quantized, scales = quantize_memory_states(memory)
        blob = serialize_quantized_memory(quantized, scales)
        restored, restored_q, restored_scales = deserialize_quantized_memory(blob)
        expected_bytes = 17 + (2 * 3 * 4) + (2 * 3 * 16)
        self.assertEqual(len(blob), expected_bytes)
        self.assertTrue(torch.equal(quantized, restored_q))
        self.assertTrue(torch.equal(scales, restored_scales))
        self.assertTrue(torch.allclose(restored, dequantize_memory_states(quantized, scales)))
        self.assertLessEqual(float((memory - restored).abs().max()), float(scales.max()) / 2 + 1e-6)

    def test_zero_slots_are_finite_and_roundtrip(self):
        memory = torch.zeros(1, 2, 4)
        quantized, scales = quantize_memory_states(memory)
        restored, _, _ = deserialize_quantized_memory(serialize_quantized_memory(quantized, scales))
        self.assertTrue(torch.equal(restored, memory))

    def test_rejects_nonfinite_input_and_corrupt_blobs(self):
        bad = torch.tensor([[[float("nan"), 0.0]]])
        with self.assertRaisesRegex(ValueError, "finite"):
            quantize_memory_states(bad)
        q, s = quantize_memory_states(torch.ones(1, 1, 2))
        blob = serialize_quantized_memory(q, s)
        with self.assertRaisesRegex(ValueError, "length mismatch"):
            deserialize_quantized_memory(blob[:-1])
        with self.assertRaisesRegex(ValueError, "magic or version"):
            deserialize_quantized_memory(b"NOPE" + blob[4:])


    def test_fake_quantization_preserves_forward_rounding_and_backward_gradient(self):
        memory = torch.randn(2, 2, 8, requires_grad=True)
        simulated, quantized, scales = fake_quantize_memory_states(memory)
        expected = dequantize_memory_states(quantized, scales, dtype=memory.dtype)
        self.assertTrue(torch.equal(simulated.detach(), expected))
        simulated.square().sum().backward()
        self.assertTrue(torch.equal(memory.grad, 2 * simulated.detach()))


if __name__ == "__main__":
    unittest.main()
