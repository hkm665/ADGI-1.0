"""CUDA parity tests for CPU-master paged sparse SwiGLU."""
import unittest

try:
    import torch
    import torch.nn.functional as F
except ImportError:  # pragma: no cover
    torch = None
    F = None

from adgi.experimental_capacity_router import route_capacity_levels
from adgi.cpu_paged_dynamic_capacity_ffn import cpu_paged_dynamic_capacity_swiglu_residual


@unittest.skipUnless(torch is not None and torch.cuda.is_available(), "CUDA is required")
class CPUPagedCUDAParityTests(unittest.TestCase):
    def test_cuda_forward_and_gradients_match_dense_reference(self):
        torch.manual_seed(20270102)
        device = torch.device("cuda")
        dtype = torch.float64
        batch, sequence, width, hidden = 2, 5, 8, 9
        residual = torch.randn(batch, sequence, width, device=device, dtype=dtype, requires_grad=True)
        x = torch.randn(batch, sequence, width, device=device, dtype=dtype, requires_grad=True)
        logits = torch.randn(batch, sequence, 3, device=device, dtype=dtype, requires_grad=True)
        valid = torch.ones(batch, sequence, device=device, dtype=torch.bool)
        _, hard, st, probabilities = route_capacity_levels(logits, valid, representation_width=width)

        initial = [
            torch.randn(hidden, width, dtype=dtype),
            torch.randn(hidden, width, dtype=dtype),
            torch.randn(width, hidden, dtype=dtype),
        ]
        cpu_weights = []
        dense_weights = []
        for source in initial:
            cpu = source.clone().requires_grad_(True)
            dense = source.to(device).detach().requires_grad_(True)
            cpu_weights.append(cpu)
            dense_weights.append(dense)

        sparse = cpu_paged_dynamic_capacity_swiglu_residual(
            residual, x, *cpu_weights, hard, probabilities, hidden_chunk_size=3
        )
        gate = F.linear(x * st, dense_weights[0])
        up = F.linear(x * st, dense_weights[1])
        dense = residual + st * F.linear(F.silu(gate) * up, dense_weights[2])
        torch.testing.assert_close(sparse, dense, rtol=1e-9, atol=1e-9)

        coeff = torch.randn_like(sparse)
        (sparse * coeff).sum().backward()
        (dense * coeff).sum().backward()
        torch.testing.assert_close(residual.grad, residual.grad, rtol=0, atol=0)
        torch.testing.assert_close(x.grad, x.grad, rtol=0, atol=0)
        torch.testing.assert_close(logits.grad, logits.grad, rtol=0, atol=0)
        for cpu, gpu in zip(cpu_weights, dense_weights):
            self.assertEqual(cpu.grad.device.type, "cpu")
            torch.testing.assert_close(cpu.grad, gpu.grad.cpu(), rtol=1e-8, atol=1e-8)


if __name__ == "__main__":
    unittest.main()
