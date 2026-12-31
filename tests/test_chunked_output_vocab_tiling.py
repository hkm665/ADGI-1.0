import unittest

import torch
import torch.nn.functional as F

from adgi.chunked_output_loss import chunked_linear_cross_entropy


class VocabularyTiledGradientTests(unittest.TestCase):
    def test_low_precision_weight_gradients_match_dense_with_partial_vocab_tiles(self):
        torch.manual_seed(314159)
        positions, width, vocab = 19, 7, 23
        for dtype, atol, rtol in (
            (torch.bfloat16, 2e-2, 2e-2),
            (torch.float16, 5e-3, 5e-3),
        ):
            with self.subTest(dtype=dtype):
                hidden_dense = torch.randn(
                    positions, width, dtype=dtype, requires_grad=True
                )
                weight_dense = torch.randn(
                    vocab, width, dtype=dtype, requires_grad=True
                )
                hidden_tiled = hidden_dense.detach().clone().requires_grad_(True)
                weight_tiled = weight_dense.detach().clone().requires_grad_(True)
                targets = torch.randint(0, vocab, (positions,), dtype=torch.long)
                targets[[1, 8, 17]] = -100

                dense_loss = F.cross_entropy(
                    F.linear(hidden_dense, weight_dense),
                    targets,
                    ignore_index=-100,
                )
                tiled_loss = chunked_linear_cross_entropy(
                    hidden_tiled,
                    weight_tiled,
                    targets,
                    chunk_size=4,
                    vocab_chunk_size=6,
                )
                dense_loss.backward()
                tiled_loss.backward()

                self.assertTrue(torch.allclose(
                    dense_loss.float(), tiled_loss.float(), atol=atol, rtol=rtol
                ))
                self.assertEqual(weight_tiled.grad.dtype, dtype)
                for dense_grad, tiled_grad, label in (
                    (hidden_dense.grad, hidden_tiled.grad, "hidden"),
                    (weight_dense.grad, weight_tiled.grad, "weight"),
                ):
                    relative_error = (
                        (dense_grad.float() - tiled_grad.float()).norm()
                        / dense_grad.float().norm().clamp_min(1e-12)
                    )
                    self.assertLess(
                        float(relative_error),
                        3e-2,
                        msg=f"{dtype} {label} relative error: {relative_error}",
                    )

    def test_vocab_chunk_size_rejects_fp32_master_weights(self):
        hidden = torch.randn(3, 4, dtype=torch.float32)
        weight = torch.randn(8, 4, dtype=torch.float32)
        targets = torch.tensor([1, 2, 3], dtype=torch.long)
        with self.assertRaisesRegex(TypeError, "FP16/BF16"):
            chunked_linear_cross_entropy(
                hidden,
                weight,
                targets,
                chunk_size=2,
                vocab_chunk_size=4,
            )

    def test_vocab_chunk_size_must_be_positive(self):
        hidden = torch.randn(3, 4, dtype=torch.bfloat16)
        weight = torch.randn(8, 4, dtype=torch.bfloat16)
        targets = torch.tensor([1, 2, 3], dtype=torch.long)
        with self.assertRaisesRegex(ValueError, "positive"):
            chunked_linear_cross_entropy(
                hidden,
                weight,
                targets,
                chunk_size=2,
                vocab_chunk_size=0,
            )


    def test_tile_sizes_and_upstream_gradient_scale_match_dense(self):
        torch.manual_seed(271828)
        positions, width, vocab = 17, 9, 29
        upstream = torch.tensor(0.375)
        for dtype, tolerance in (
            (torch.bfloat16, 4e-2),
            (torch.float16, 1e-2),
        ):
            with self.subTest(dtype=dtype):
                hidden_ref = torch.randn(positions, width, dtype=dtype, requires_grad=True)
                weight_ref = torch.randn(vocab, width, dtype=dtype, requires_grad=True)
                targets = torch.randint(0, vocab, (positions,), dtype=torch.long)
                # The first position chunk is entirely ignored; later chunks mix labels.
                targets[:3] = -100
                targets[[5, 11, 16]] = -100
                dense_loss = F.cross_entropy(
                    F.linear(hidden_ref, weight_ref), targets, ignore_index=-100
                )
                dense_loss.backward(upstream.to(dtype))

                for tile_size in (1, 5, 23, 29, 37):
                    hidden = hidden_ref.detach().clone().requires_grad_(True)
                    weight = weight_ref.detach().clone().requires_grad_(True)
                    tiled_loss = chunked_linear_cross_entropy(
                        hidden,
                        weight,
                        targets,
                        chunk_size=3,
                        vocab_chunk_size=tile_size,
                    )
                    tiled_loss.backward(upstream.to(tiled_loss.dtype))
                    self.assertTrue(torch.allclose(
                        dense_loss.float(), tiled_loss.float(), atol=tolerance, rtol=tolerance
                    ))
                    for expected, actual, label in (
                        (hidden_ref.grad, hidden.grad, "hidden"),
                        (weight_ref.grad, weight.grad, "weight"),
                    ):
                        relative_error = (
                            (expected.float() - actual.float()).norm()
                            / expected.float().norm().clamp_min(1e-12)
                        )
                        self.assertLess(
                            float(relative_error), tolerance,
                            msg=f"{dtype} tile={tile_size} {label}: {relative_error}",
                        )


    def test_tied_embedding_receives_input_and_vocab_tiled_output_gradients(self):
        torch.manual_seed(271828)
        vocab, width = 29, 8
        token_ids = torch.tensor([1, 3, 5, 7, 9, 11, 13], dtype=torch.long)
        targets = torch.tensor([3, 5, -100, 9, 11, 13, 15], dtype=torch.long)
        for dtype, atol, rtol in (
            (torch.bfloat16, 2e-2, 2e-2),
            (torch.float16, 5e-3, 5e-3),
        ):
            with self.subTest(dtype=dtype):
                dense_embedding = torch.nn.Embedding(vocab, width, dtype=dtype)
                tiled_embedding = torch.nn.Embedding(vocab, width, dtype=dtype)
                tiled_embedding.load_state_dict(dense_embedding.state_dict())

                dense_hidden = dense_embedding(token_ids)
                tiled_hidden = tiled_embedding(token_ids)
                dense_loss = F.cross_entropy(
                    F.linear(dense_hidden, dense_embedding.weight),
                    targets,
                    ignore_index=-100,
                )
                tiled_loss = chunked_linear_cross_entropy(
                    tiled_hidden,
                    tiled_embedding.weight,
                    targets,
                    chunk_size=3,
                    vocab_chunk_size=7,
                )
                dense_loss.backward()
                tiled_loss.backward()

                self.assertTrue(torch.allclose(
                    dense_loss.float(), tiled_loss.float(), atol=atol, rtol=rtol
                ))
                self.assertTrue(torch.allclose(
                    dense_embedding.weight.grad.float(),
                    tiled_embedding.weight.grad.float(),
                    atol=atol,
                    rtol=rtol,
                ))


if __name__ == "__main__":
    unittest.main()
