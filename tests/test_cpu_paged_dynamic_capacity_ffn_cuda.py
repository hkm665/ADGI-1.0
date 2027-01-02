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

        residual0 = torch.randn(batch, sequence, width, dtype=dtype)
        x0 = torch.randn(batch, sequence, width, dtype=dtype)
        logits0 = torch.randn(batch, sequence, 3, dtype=dtype)
        initial = [
            torch.randn(hidden, width, dtype=dtype),
            torch.randn(hidden, width, dtype=dtype),
            torch.randn(width, hidden, dtype=dtype),
        ]

        residual_sparse = residual0.to(device).detach().requires_grad_(True)
        x_sparse = x0.to(device).detach().requires_grad_(True)
        logits_sparse = logits0.to(device).detach().requires_grad_(True)
        valid = torch.ones(batch, sequence, device=device, dtype=torch.bool)
        _, hard, _, probabilities = route_capacity_levels(
            logits_sparse, valid, representation_width=width
        )

        residual_dense = residual0.to(device).detach().requires_grad_(True)
        x_dense = x0.to(device).detach().requires_grad_(True)
        logits_dense = logits0.to(device).detach().requires_grad_(True)
        _, _, st_dense, _ = route_capacity_levels(
            logits_dense, valid, representation_width=width
        )

        cpu_weights = [source.clone().requires_grad_(True) for source in initial]
        dense_weights = [
            source.to(device).detach().requires_grad_(True) for source in initial
        ]

        sparse = cpu_paged_dynamic_capacity_swiglu_residual(
            residual_sparse, x_sparse, *cpu_weights, hard, probabilities,
            hidden_chunk_size=3,
        )
        gate = F.linear(x_dense * st_dense, dense_weights[0])
        up = F.linear(x_dense * st_dense, dense_weights[1])
        dense = residual_dense + st_dense * F.linear(
            F.silu(gate) * up, dense_weights[2]
        )
        torch.testing.assert_close(sparse, dense, rtol=1e-9, atol=1e-9)

        coeff = torch.randn_like(sparse)
        (sparse * coeff).sum().backward()
        (dense * coeff).sum().backward()
        torch.testing.assert_close(residual_sparse.grad, residual_dense.grad, rtol=1e-8, atol=1e-8)
        torch.testing.assert_close(x_sparse.grad, x_dense.grad, rtol=1e-8, atol=1e-8)
        torch.testing.assert_close(logits_sparse.grad, logits_dense.grad, rtol=1e-8, atol=1e-8)
        for cpu, gpu in zip(cpu_weights, dense_weights):
            self.assertEqual(cpu.grad.device.type, "cpu")
            torch.testing.assert_close(cpu.grad, gpu.grad.cpu(), rtol=1e-8, atol=1e-8)


if __name__ == "__main__":
    unittest.main()
