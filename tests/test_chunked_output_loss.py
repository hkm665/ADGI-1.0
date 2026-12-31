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


    def test_cpu_bf16_autocast_backward_replays_forward_autocast_context(self):
        torch.manual_seed(314159)
        positions, width, vocab = 32, 64, 4096
        hidden_dense = torch.randn(positions, width, requires_grad=True)
        weight_dense = torch.randn(vocab, width, requires_grad=True)
        hidden_chunked = hidden_dense.detach().clone().requires_grad_(True)
        weight_chunked = weight_dense.detach().clone().requires_grad_(True)
        targets = torch.randint(0, vocab, (positions,), dtype=torch.long)
        targets[[3, 11]] = -100

        # Match standard AMP usage: autocast wraps forward; backward runs outside.
        with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
            dense_loss = F.cross_entropy(
                F.linear(hidden_dense, weight_dense), targets, ignore_index=-100
            )
            chunked_loss = chunked_linear_cross_entropy(
                hidden_chunked, weight_chunked, targets,
                chunk_size=7, ignore_index=-100,
            )
        dense_loss.backward()
        chunked_loss.backward()

        self.assertTrue(torch.allclose(
            dense_loss.float(), chunked_loss.float(), atol=1e-5, rtol=1e-5
        ))
        for dense_grad, chunked_grad, label in (
            (hidden_dense.grad, hidden_chunked.grad, "hidden"),
            (weight_dense.grad, weight_chunked.grad, "output weight"),
        ):
            relative_error = (
                (dense_grad.float() - chunked_grad.float()).norm()
                / dense_grad.float().norm().clamp_min(1e-12)
            )
            self.assertLess(
                float(relative_error), 5e-3,
                msg=f"{label} gradient relative error: {relative_error}",
            )

    def test_bf16_hidden_with_fp32_weight_under_autocast_matches_dense(self):
        torch.manual_seed(161803)
        positions, width, vocab = 29, 32, 2048
        hidden_dense = torch.randn(
            positions, width, dtype=torch.bfloat16, requires_grad=True
        )
        weight_dense = torch.randn(
            vocab, width, dtype=torch.float32, requires_grad=True
        )
        hidden_chunked = hidden_dense.detach().clone().requires_grad_(True)
        weight_chunked = weight_dense.detach().clone().requires_grad_(True)
        targets = torch.randint(0, vocab, (positions,), dtype=torch.long)
        targets[[4, 17]] = -100

        with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
            dense_loss = F.cross_entropy(
                F.linear(hidden_dense, weight_dense), targets, ignore_index=-100
            )
            chunked_loss = chunked_linear_cross_entropy(
                hidden_chunked, weight_chunked, targets, chunk_size=6
            )
        dense_loss.backward()
        chunked_loss.backward()

        self.assertTrue(torch.allclose(
            dense_loss.float(), chunked_loss.float(), atol=1e-5, rtol=1e-5
        ))
        self.assertEqual(hidden_chunked.grad.dtype, torch.bfloat16)
        self.assertEqual(weight_chunked.grad.dtype, torch.float32)
        for dense_grad, chunked_grad, label in (
            (hidden_dense.grad, hidden_chunked.grad, "hidden"),
            (weight_dense.grad, weight_chunked.grad, "weight"),
        ):
            relative_error = (
                (dense_grad.float() - chunked_grad.float()).norm()
                / dense_grad.float().norm().clamp_min(1e-12)
            )
            self.assertLess(
                float(relative_error), 1e-2,
                msg=f"{label} gradient relative error: {relative_error}",
            )

    def test_fp32_hidden_and_weight_under_bf16_autocast_match_dense(self):
        torch.manual_seed(223607)
        positions, width, vocab = 31, 32, 2048
        hidden_dense = torch.randn(
            positions, width, dtype=torch.float32, requires_grad=True
        )
        weight_dense = torch.randn(
            vocab, width, dtype=torch.float32, requires_grad=True
        )
        hidden_chunked = hidden_dense.detach().clone().requires_grad_(True)
        weight_chunked = weight_dense.detach().clone().requires_grad_(True)
        targets = torch.randint(0, vocab, (positions,), dtype=torch.long)
        targets[[5, 19]] = -100

        with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
            dense_loss = F.cross_entropy(
                F.linear(hidden_dense, weight_dense), targets, ignore_index=-100
            )
            chunked_loss = chunked_linear_cross_entropy(
                hidden_chunked, weight_chunked, targets, chunk_size=7
            )
        dense_loss.backward()
        chunked_loss.backward()

        self.assertTrue(torch.allclose(
            dense_loss.float(), chunked_loss.float(), atol=1e-5, rtol=1e-5
        ))
        self.assertEqual(hidden_chunked.grad.dtype, torch.float32)
        self.assertEqual(weight_chunked.grad.dtype, torch.float32)
        for dense_grad, chunked_grad, label in (
            (hidden_dense.grad, hidden_chunked.grad, "hidden"),
            (weight_dense.grad, weight_chunked.grad, "weight"),
        ):
            relative_error = (
                (dense_grad - chunked_grad).norm()
                / dense_grad.norm().clamp_min(1e-12)
            )
            self.assertLess(
                float(relative_error), 1e-2,
                msg=f"{label} gradient relative error: {relative_error}",
            )

    def test_many_low_precision_chunks_keep_loss_and_gradients_stable(self):
        torch.manual_seed(57721)
        positions, width, vocab = 257, 32, 257
        for dtype in (torch.bfloat16, torch.float16):
            with self.subTest(dtype=dtype):
                hidden_dense = torch.randn(
                    positions, width, dtype=dtype, requires_grad=True
                )
                weight_dense = torch.randn(
                    vocab, width, dtype=dtype, requires_grad=True
                )
                hidden_chunked = hidden_dense.detach().clone().requires_grad_(True)
                weight_chunked = weight_dense.detach().clone().requires_grad_(True)
                targets = torch.randint(0, vocab, (positions,), dtype=torch.long)
                targets[::13] = -100

                dense_loss = F.cross_entropy(
                    F.linear(hidden_dense, weight_dense),
                    targets,
                    ignore_index=-100,
                )
                dense_loss.backward()
                chunked_loss = chunked_linear_cross_entropy(
                    hidden_chunked, weight_chunked, targets, chunk_size=1
                )
                chunked_loss.backward()

                self.assertTrue(torch.isfinite(chunked_loss))
                self.assertTrue(torch.allclose(
                    dense_loss.float(), chunked_loss.float(),
                    atol=2e-2, rtol=2e-2,
                ))
                for dense_grad, chunked_grad, label in (
                    (hidden_dense.grad, hidden_chunked.grad, "hidden"),
                    (weight_dense.grad, weight_chunked.grad, "weight"),
                ):
                    relative_error = (
                        (dense_grad.float() - chunked_grad.float()).norm()
                        / dense_grad.float().norm().clamp_min(1e-12)
                    )
                    self.assertLess(
                        float(relative_error), 5e-2,
                        msg=f"{dtype} {label} gradient relative error: {relative_error}",
                    )

    def test_float64_inputs_keep_float64_loss_when_autocast_is_enabled(self):
        torch.manual_seed(8675309)
        hidden_dense = torch.randn(9, 5, dtype=torch.float64, requires_grad=True)
        weight_dense = torch.randn(17, 5, dtype=torch.float64, requires_grad=True)
        hidden_chunked = hidden_dense.detach().clone().requires_grad_(True)
        weight_chunked = weight_dense.detach().clone().requires_grad_(True)
        targets = torch.randint(0, 17, (9,), dtype=torch.long)

        with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
            dense_loss = F.cross_entropy(F.linear(hidden_dense, weight_dense), targets)
            chunked_loss = chunked_linear_cross_entropy(
                hidden_chunked, weight_chunked, targets, chunk_size=2
            )
        dense_loss.backward()
        chunked_loss.backward()

        self.assertEqual(dense_loss.dtype, torch.float64)
        self.assertEqual(chunked_loss.dtype, torch.float64)
        self.assertTrue(torch.allclose(dense_loss, chunked_loss, atol=1e-12, rtol=1e-12))
        self.assertTrue(torch.allclose(
            hidden_dense.grad, hidden_chunked.grad, atol=1e-11, rtol=1e-10
        ))
        self.assertTrue(torch.allclose(
            weight_dense.grad, weight_chunked.grad, atol=1e-11, rtol=1e-10
        ))

    def test_rejects_mixed_dtypes_without_autocast(self):
        hidden = torch.randn(3, 4, dtype=torch.bfloat16)
        weight = torch.randn(8, 4, dtype=torch.float32)
        targets = torch.tensor([1, 2, 3], dtype=torch.long)
        with self.assertRaisesRegex(TypeError, "outside autocast"):
            chunked_linear_cross_entropy(hidden, weight, targets, chunk_size=2)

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
