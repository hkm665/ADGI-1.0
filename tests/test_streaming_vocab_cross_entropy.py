import unittest

import torch
import torch.nn.functional as F

from adgi.streaming_vocab_cross_entropy import streaming_vocab_cross_entropy


class StreamingVocabularyCrossEntropyTests(unittest.TestCase):
    def test_loss_and_gradients_match_dense_across_tile_sizes(self):
        torch.manual_seed(20261231)
        cases = (
            (torch.float64, 1e-10),
            (torch.float32, 2e-6),
            (torch.bfloat16, 3e-2),
            (torch.float16, 8e-3),
        )
        for dtype, tolerance in cases:
            with self.subTest(dtype=dtype):
                n, d, v = 19, 11, 37
                h0 = torch.randn(n, d, dtype=dtype)
                w0 = torch.randn(v, d, dtype=dtype)
                targets = torch.randint(0, v, (n,), dtype=torch.long)
                targets[[0, 6, 18]] = -100
                h_ref = h0.clone().requires_grad_(True)
                w_ref = w0.clone().requires_grad_(True)
                ref = F.cross_entropy(F.linear(h_ref, w_ref), targets, ignore_index=-100)
                ref.backward()
                for tile in (1, 7, 16, 37, 53):
                    h = h0.clone().requires_grad_(True)
                    w = w0.clone().requires_grad_(True)
                    actual = streaming_vocab_cross_entropy(
                        h, w, targets, position_chunk=5, vocab_chunk=tile
                    )
                    actual.backward()
                    self.assertTrue(torch.allclose(
                        ref.float(), actual.float(), atol=tolerance, rtol=tolerance
                    ))
                    for expected, got, label in (
                        (h_ref.grad, h.grad, "hidden"),
                        (w_ref.grad, w.grad, "weight"),
                    ):
                        rel = ((expected.float() - got.float()).norm()
                               / expected.float().norm().clamp_min(1e-12))
                        self.assertLess(float(rel), tolerance * 2,
                                        f"{dtype} tile={tile} {label}: {rel}")

    def test_large_vocabulary_low_precision_loss_and_gradients(self):
        torch.manual_seed(987654)
        positions, width = 24, 16
        for vocab in (4096, 16384):
            for dtype, tolerance in ((torch.bfloat16, 3e-2), (torch.float16, 8e-3)):
                with self.subTest(vocab=vocab, dtype=dtype):
                    h0 = torch.randn(positions, width, dtype=dtype)
                    w0 = torch.randn(vocab, width, dtype=dtype)
                    targets = torch.randint(0, vocab, (positions,), dtype=torch.long)
                    targets[::11] = -100
                    hd = h0.clone().requires_grad_(True)
                    wd = w0.clone().requires_grad_(True)
                    hs = h0.clone().requires_grad_(True)
                    ws = w0.clone().requires_grad_(True)
                    dense = F.cross_entropy(F.linear(hd, wd), targets, ignore_index=-100)
                    streamed = streaming_vocab_cross_entropy(
                        hs, ws, targets, position_chunk=6, vocab_chunk=1024
                    )
                    dense.backward()
                    streamed.backward()
                    self.assertTrue(torch.allclose(dense.float(), streamed.float(), atol=tolerance, rtol=tolerance))
                    for expected, actual, label in ((hd.grad, hs.grad, "hidden"), (wd.grad, ws.grad, "weight")):
                        rel = (expected.float() - actual.float()).norm() / expected.float().norm().clamp_min(1e-12)
                        self.assertLess(float(rel), tolerance * 2, f"{label} vocab={vocab} dtype={dtype}: {rel}")

    def test_all_ignored_and_invalid_targets_are_rejected(self):
        hidden = torch.randn(4, 3)
        weight = torch.randn(9, 3)
        with self.assertRaisesRegex(ValueError, "at least one"):
            streaming_vocab_cross_entropy(
                hidden, weight, torch.full((4,), -100), position_chunk=2, vocab_chunk=3
            )
        with self.assertRaisesRegex(ValueError, "outside"):
            streaming_vocab_cross_entropy(
                hidden, weight, torch.tensor([0, 1, 2, 9]),
                position_chunk=2, vocab_chunk=3
            )


    def test_tied_embedding_low_precision_accumulates_both_gradient_paths(self):
        torch.manual_seed(5678)
        vocab, width = 31, 9
        ids = torch.tensor([1, 2, 4, 8, 11, 13, 17])
        targets = torch.tensor([2, 4, 8, 11, 13, 17, 19])
        for dtype, tolerance in ((torch.bfloat16, 3e-2), (torch.float16, 8e-3)):
            with self.subTest(dtype=dtype):
                dense = torch.nn.Embedding(vocab, width, dtype=dtype)
                streamed = torch.nn.Embedding(vocab, width, dtype=dtype)
                streamed.load_state_dict(dense.state_dict())
                dense_loss = F.cross_entropy(F.linear(dense(ids), dense.weight), targets)
                stream_loss = streaming_vocab_cross_entropy(
                    streamed(ids), streamed.weight, targets,
                    position_chunk=3, vocab_chunk=7
                )
                dense_loss.backward()
                stream_loss.backward()
                self.assertTrue(torch.allclose(
                    dense_loss.float(), stream_loss.float(),
                    atol=tolerance, rtol=tolerance
                ))
                rel = ((dense.weight.grad.float() - streamed.weight.grad.float()).norm()
                       / dense.weight.grad.float().norm().clamp_min(1e-12))
                self.assertLess(float(rel), tolerance * 2)

    def test_three_step_bf16_adamw_update_matches_dense(self):
        torch.manual_seed(8765)
        positions, width, vocab = 13, 8, 29
        dense_h = torch.randn(positions, width, dtype=torch.bfloat16)
        stream_h = dense_h.clone()
        dense_w = torch.randn(vocab, width, dtype=torch.bfloat16, requires_grad=True)
        stream_w = dense_w.detach().clone().requires_grad_(True)
        dense_opt = torch.optim.AdamW([dense_w], lr=1e-3)
        stream_opt = torch.optim.AdamW([stream_w], lr=1e-3)
        for step in range(3):
            targets = torch.randint(0, vocab, (positions,), dtype=torch.long)
            targets[::7] = -100
            dense_opt.zero_grad(set_to_none=True)
            stream_opt.zero_grad(set_to_none=True)
            dense_loss = F.cross_entropy(
                F.linear(dense_h, dense_w), targets, ignore_index=-100
            )
            stream_loss = streaming_vocab_cross_entropy(
                stream_h, stream_w, targets, position_chunk=4, vocab_chunk=6
            )
            dense_loss.backward()
            stream_loss.backward()
            self.assertTrue(torch.allclose(
                dense_loss.float(), stream_loss.float(), atol=3e-2, rtol=3e-2
            ))
            dense_opt.step()
            stream_opt.step()
            self.assertTrue(torch.isfinite(dense_w).all())
            self.assertTrue(torch.isfinite(stream_w).all())
            self.assertTrue(torch.allclose(
                dense_w.float(), stream_w.float(), atol=3e-2, rtol=3e-2
            ), f"parameter mismatch after step {step + 1}")


    def test_upstream_gradient_scale_and_all_ignored_position_chunk(self):
        torch.manual_seed(9981)
        hidden0 = torch.randn(9, 6)
        weight0 = torch.randn(17, 6)
        targets = torch.tensor([-100, -100, -100, 2, 4, 8, -100, 11, 13])
        hd = hidden0.clone().requires_grad_(True)
        wd = weight0.clone().requires_grad_(True)
        hs = hidden0.clone().requires_grad_(True)
        ws = weight0.clone().requires_grad_(True)
        dense = F.cross_entropy(F.linear(hd, wd), targets, ignore_index=-100)
        streamed = streaming_vocab_cross_entropy(
            hs, ws, targets, position_chunk=3, vocab_chunk=5
        )
        dense.backward(torch.tensor(0.375))
        streamed.backward(torch.tensor(0.375))
        self.assertTrue(torch.allclose(dense, streamed, atol=2e-6, rtol=2e-6))
        self.assertTrue(torch.allclose(hd.grad, hs.grad, atol=3e-6, rtol=3e-6))
        self.assertTrue(torch.allclose(wd.grad, ws.grad, atol=3e-6, rtol=3e-6))

    def test_tied_embedding_accumulates_input_and_output_gradients(self):
        torch.manual_seed(1234)
        vocab, width = 23, 7
        ids = torch.tensor([1, 2, 4, 8, 11, 13])
        targets = torch.tensor([2, 4, 8, 11, 13, 17])
        dense = torch.nn.Embedding(vocab, width)
        streamed = torch.nn.Embedding(vocab, width)
        streamed.load_state_dict(dense.state_dict())
        dense_loss = F.cross_entropy(F.linear(dense(ids), dense.weight), targets)
        stream_loss = streaming_vocab_cross_entropy(
            streamed(ids), streamed.weight, targets,
            position_chunk=3, vocab_chunk=5
        )
        dense_loss.backward()
        stream_loss.backward()
        self.assertTrue(torch.allclose(dense_loss, stream_loss, atol=2e-6, rtol=2e-6))
        self.assertTrue(torch.allclose(
            dense.weight.grad, streamed.weight.grad, atol=2e-6, rtol=2e-6
        ))


if __name__ == "__main__":
    unittest.main()
