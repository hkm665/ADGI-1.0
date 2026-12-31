import unittest

import torch
import torch.nn.functional as F

from adgi.streaming_vocab_loss import streaming_vocabulary_cross_entropy


class StreamingVocabularyLossTests(unittest.TestCase):
    def _compare(self, position_chunk, vocab_chunk, scale=1.0):
        torch.manual_seed(314159)
        n, d, v = 17, 9, 37
        h0 = torch.randn(n, d) * scale
        w0 = torch.randn(v, d) * scale
        targets = torch.randint(0, v, (n,), dtype=torch.long)
        targets[[0, 4, 13]] = -100
        hd = h0.clone().requires_grad_(True)
        wd = w0.clone().requires_grad_(True)
        hs = h0.clone().requires_grad_(True)
        ws = w0.clone().requires_grad_(True)

        dense = F.cross_entropy(F.linear(hd, wd), targets, ignore_index=-100)
        streamed = streaming_vocabulary_cross_entropy(
            hs, ws, targets,
            position_chunk_size=position_chunk,
            vocab_chunk_size=vocab_chunk,
        )
        dense.backward()
        streamed.backward()
        self.assertTrue(torch.allclose(dense, streamed, atol=2e-5, rtol=2e-5))
        self.assertTrue(torch.allclose(hd.grad, hs.grad, atol=3e-5, rtol=3e-5))
        self.assertTrue(torch.allclose(wd.grad, ws.grad, atol=3e-5, rtol=3e-5))

    def test_loss_and_gradients_match_dense_across_partial_tiles(self):
        for p, v in ((1, 1), (4, 7), (8, 16), (32, 64)):
            with self.subTest(position_chunk=p, vocab_chunk=v):
                self._compare(p, v)

    def test_online_logsumexp_is_stable_for_large_logits(self):
        self._compare(3, 5, scale=30.0)

    def test_upstream_gradient_scale_matches_dense(self):
        torch.manual_seed(2718)
        h1 = torch.randn(11, 6, requires_grad=True)
        w1 = torch.randn(19, 6, requires_grad=True)
        h2 = h1.detach().clone().requires_grad_(True)
        w2 = w1.detach().clone().requires_grad_(True)
        y = torch.randint(0, 19, (11,))
        a = F.cross_entropy(F.linear(h1, w1), y)
        b = streaming_vocabulary_cross_entropy(
            h2, w2, y, position_chunk_size=4, vocab_chunk_size=6
        )
        a.backward(torch.tensor(0.375))
        b.backward(torch.tensor(0.375))
        self.assertTrue(torch.allclose(h1.grad, h2.grad, atol=2e-5, rtol=2e-5))
        self.assertTrue(torch.allclose(w1.grad, w2.grad, atol=2e-5, rtol=2e-5))

    def test_invalid_inputs_are_rejected(self):
        h = torch.randn(3, 4)
        w = torch.randn(8, 4)
        with self.assertRaisesRegex(ValueError, "at least one"):
            streaming_vocabulary_cross_entropy(
                h, w, torch.full((3,), -100, dtype=torch.long),
                position_chunk_size=2, vocab_chunk_size=3,
            )
        with self.assertRaisesRegex(ValueError, "outside"):
            streaming_vocabulary_cross_entropy(
                h, w, torch.tensor([1, 2, 8]),
                position_chunk_size=2, vocab_chunk_size=3,
            )
        with self.assertRaisesRegex(TypeError, "FP32"):
            streaming_vocabulary_cross_entropy(
                h.bfloat16(), w.bfloat16(), torch.tensor([1, 2, 3]),
                position_chunk_size=2, vocab_chunk_size=3,
            )


if __name__ == "__main__":
    unittest.main()
