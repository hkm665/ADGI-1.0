import unittest

import torch
import torch.nn.functional as F

from adgi.chunked_output_loss import chunked_linear_cross_entropy


class ChunkedOutputLossTests(unittest.TestCase):
    def _compare(self, *, chunk_size, dtype=torch.float64):
        torch.manual_seed(1729)
        positions, width, vocab = 11, 7, 23
        hidden_a = torch.randn(positions, width, dtype=dtype, requires_grad=True)
        weight_a = torch.randn(vocab, width, dtype=dtype, requires_grad=True)
        hidden_b = hidden_a.detach().clone().requires_grad_(True)
        weight_b = weight_a.detach().clone().requires_grad_(True)
        targets = torch.randint(0, vocab, (positions,), dtype=torch.long)
        targets[[1, 5, 9]] = -100

        dense_logits = F.linear(hidden_a, weight_a)
        dense_loss = F.cross_entropy(dense_logits, targets, ignore_index=-100)
        dense_loss.backward()

        chunked_loss = chunked_linear_cross_entropy(
            hidden_b, weight_b, targets, chunk_size=chunk_size
        )
        chunked_loss.backward()

        self.assertTrue(torch.allclose(dense_loss, chunked_loss, atol=1e-11, rtol=1e-10))
        self.assertTrue(torch.allclose(hidden_a.grad, hidden_b.grad, atol=1e-10, rtol=1e-9))
        self.assertTrue(torch.allclose(weight_a.grad, weight_b.grad, atol=1e-10, rtol=1e-9))

    def test_loss_and_gradients_match_dense_for_single_position_chunks(self):
        self._compare(chunk_size=1)

    def test_loss_and_gradients_match_dense_for_partial_chunks(self):
        self._compare(chunk_size=4)

    def test_loss_and_gradients_match_dense_for_chunk_larger_than_sequence(self):
        self._compare(chunk_size=32)

    def test_tied_weight_receives_both_input_and_output_gradients(self):
        torch.manual_seed(2718)
        embedding = torch.nn.Embedding(19, 5, dtype=torch.float64)
        token_ids = torch.tensor([[1, 2, 3, 4, 5, 6]])
        targets = torch.tensor([2, 3, 4, 5, 6], dtype=torch.long)
        hidden = embedding(token_ids[:, :-1]).reshape(-1, 5)
        loss = chunked_linear_cross_entropy(
            hidden, embedding.weight, targets, chunk_size=2
        )
        loss.backward()
        self.assertIsNotNone(embedding.weight.grad)
        self.assertTrue(torch.isfinite(embedding.weight.grad).all())
        self.assertGreater(float(embedding.weight.grad.abs().sum()), 0.0)


    def test_low_precision_loss_and_gradients_match_dense(self):
        for dtype, atol, rtol in (
            (torch.bfloat16, 2e-2, 2e-2),
            (torch.float16, 5e-3, 5e-3),
        ):
            with self.subTest(dtype=dtype):
                torch.manual_seed(2026)
                positions, width, vocab = 13, 8, 31
                hidden_a = torch.randn(positions, width, dtype=dtype, requires_grad=True)
                weight_a = torch.randn(vocab, width, dtype=dtype, requires_grad=True)
                hidden_b = hidden_a.detach().clone().requires_grad_(True)
                weight_b = weight_a.detach().clone().requires_grad_(True)
                targets = torch.randint(0, vocab, (positions,), dtype=torch.long)
                targets[[2, 7, 11]] = -100

                dense_loss = F.cross_entropy(
                    F.linear(hidden_a, weight_a), targets, ignore_index=-100
                )
                dense_loss.backward()
                chunked_loss = chunked_linear_cross_entropy(
                    hidden_b, weight_b, targets, chunk_size=4
                )
                chunked_loss.backward()

                self.assertTrue(torch.isfinite(chunked_loss))
                self.assertTrue(torch.allclose(
                    dense_loss.float(), chunked_loss.float(), atol=atol, rtol=rtol
                ))
                self.assertTrue(torch.isfinite(hidden_b.grad).all())
                self.assertTrue(torch.isfinite(weight_b.grad).all())
                self.assertTrue(torch.allclose(
                    hidden_a.grad.float(), hidden_b.grad.float(), atol=atol, rtol=rtol
                ))
                self.assertTrue(torch.allclose(
                    weight_a.grad.float(), weight_b.grad.float(), atol=atol, rtol=rtol
                ))

    def test_rejects_all_ignored_targets(self):
        hidden = torch.randn(3, 4)
        weight = torch.randn(8, 4)
        targets = torch.full((3,), -100, dtype=torch.long)
        with self.assertRaisesRegex(ValueError, "at least one"):
            chunked_linear_cross_entropy(hidden, weight, targets, chunk_size=2)

    def test_rejects_invalid_non_ignored_target(self):
        hidden = torch.randn(3, 4)
        weight = torch.randn(8, 4)
        targets = torch.tensor([1, 8, -100], dtype=torch.long)
        with self.assertRaisesRegex(ValueError, "outside"):
            chunked_linear_cross_entropy(hidden, weight, targets, chunk_size=2)

    def test_rejects_non_positive_chunk_size(self):
        hidden = torch.randn(3, 4)
        weight = torch.randn(8, 4)
        targets = torch.tensor([1, 2, 3], dtype=torch.long)
        with self.assertRaisesRegex(ValueError, "positive"):
            chunked_linear_cross_entropy(hidden, weight, targets, chunk_size=0)


if __name__ == "__main__":
    unittest.main()
