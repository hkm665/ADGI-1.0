import unittest

try:
    import torch
except ImportError:
    torch = None

from adgi.inter_chunk_exchange import RequestLocalLatentReducer


@unittest.skipIf(torch is None, "PyTorch optional dependency not installed")
class RequestLocalLatentReducerTests(unittest.TestCase):
    def _reducer(self):
        torch.manual_seed(307)
        return RequestLocalLatentReducer(d_model=16, n_heads=4, latent_count=3)

    def test_batch_rows_are_independent_requests(self):
        reducer = self._reducer().eval()
        summaries = torch.randn(2, 5, 16)
        mask = torch.tensor([[1, 1, 0, 1, 0], [0, 1, 1, 0, 1]], dtype=torch.bool)
        with torch.no_grad():
            together = reducer(summaries, mask)
            first = reducer(summaries[:1], mask[:1])
            second = reducer(summaries[1:], mask[1:])
        self.assertTrue(torch.allclose(together[:1], first, atol=1e-6, rtol=1e-6))
        self.assertTrue(torch.allclose(together[1:], second, atol=1e-6, rtol=1e-6))

    def test_padding_summaries_do_not_change_latent_update(self):
        reducer = self._reducer().eval()
        summaries = torch.randn(2, 4, 16)
        mask = torch.tensor([[1, 0, 1, 0], [0, 1, 0, 1]], dtype=torch.bool)
        changed = summaries.clone()
        changed[~mask] = 10000.0
        with torch.no_grad():
            original = reducer(summaries, mask)
            altered = reducer(changed, mask)
        self.assertTrue(torch.allclose(original, altered, atol=1e-6, rtol=1e-6))

    def test_previous_latents_are_updated_and_gradients_flow(self):
        reducer = self._reducer().train()
        summaries = torch.randn(2, 4, 16, requires_grad=True)
        previous = torch.randn(2, 3, 16, requires_grad=True)
        mask = torch.tensor([[1, 1, 0, 0], [0, 1, 1, 1]], dtype=torch.bool)
        updated = reducer(summaries, mask, previous_latents=previous)
        initialized = reducer(summaries, mask)
        self.assertEqual(tuple(updated.shape), (2, 3, 16))
        (updated.square().mean() + initialized.square().mean()).backward()
        self.assertIsNotNone(summaries.grad)
        self.assertGreater(float(summaries.grad.abs().sum()), 0.0)
        self.assertIsNotNone(previous.grad)
        self.assertGreater(float(previous.grad.abs().sum()), 0.0)
        self.assertIsNotNone(reducer.latent_queries.grad)
        self.assertIsNotNone(reducer.reducer.in_proj_weight.grad)
        self.assertIsNotNone(reducer.update_gate.grad)

    def test_invalid_empty_request_mask_is_rejected(self):
        reducer = self._reducer()
        summaries = torch.randn(2, 3, 16)
        mask = torch.tensor([[1, 0, 0], [0, 0, 0]], dtype=torch.bool)
        with self.assertRaisesRegex(ValueError, "at least one valid chunk"):
            reducer(summaries, mask)

    def test_shape_and_mask_contracts_are_checked(self):
        reducer = self._reducer()
        with self.assertRaisesRegex(ValueError, "width"):
            reducer(torch.randn(1, 2, 8), torch.ones(1, 2))
        with self.assertRaisesRegex(ValueError, "zero/one"):
            reducer(torch.randn(1, 2, 16), torch.tensor([[1, 2]]))
        with self.assertRaisesRegex(ValueError, "previous_latents"):
            reducer(
                torch.randn(1, 2, 16),
                torch.ones(1, 2),
                previous_latents=torch.randn(1, 2, 16),
            )


if __name__ == "__main__":
    unittest.main()
