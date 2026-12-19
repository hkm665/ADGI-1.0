import unittest

try:
    import torch
except ImportError:
    raise unittest.SkipTest("fixed-width model interface tests require PyTorch")

from adgi.natural_language_codec import DICTIONARY_CODE_BASE, RAW_UNICODE_BASE
from adgi.natural_language_model_interface import FixedWidthCodeEmbedding, FixedWidthCodeOutputHead


class FixedWidthCodeModelInterfaceTests(unittest.TestCase):
    def setUp(self):
        self.codes = [DICTIONARY_CODE_BASE + 10, DICTIONARY_CODE_BASE + 20]

    def test_sparse_embedding_accepts_stable_codes_directly(self):
        embedding = FixedWidthCodeEmbedding(self.codes, d_model=16)
        codes = torch.tensor([[1, self.codes[0], RAW_UNICODE_BASE + ord("🙂"), self.codes[1]]])
        hidden = embedding(codes)
        self.assertEqual(tuple(hidden.shape), (1, 4, 16))
        self.assertTrue(torch.isfinite(hidden).all())

    def test_embedding_rejects_unknown_codes_and_non_integer_tensors(self):
        embedding = FixedWidthCodeEmbedding(self.codes, d_model=8)
        with self.assertRaisesRegex(ValueError, "unknown fixed-width"):
            embedding(torch.tensor([[DICTIONARY_CODE_BASE + 99]]))
        with self.assertRaisesRegex(TypeError, "int32 or int64"):
            embedding(torch.tensor([[1.0]]))

    def test_embedding_rejects_surrogate_fallback_codes(self):
        embedding = FixedWidthCodeEmbedding(self.codes, d_model=8)
        with self.assertRaisesRegex(ValueError, "unknown fixed-width"):
            embedding(torch.tensor([[RAW_UNICODE_BASE + 0xD800]]))

    def test_factorized_output_head_predicts_only_valid_code_ranges(self):
        head = FixedWidthCodeOutputHead(self.codes, d_model=16)
        hidden = torch.randn(2, 5, 16)
        predicted = head.predict_codes(hidden)
        self.assertEqual(tuple(predicted.shape), (2, 5))
        allowed = ((predicted <= 2)
                   | ((predicted >= RAW_UNICODE_BASE) & (predicted < RAW_UNICODE_BASE + 0x110000))
                   | (predicted.unsqueeze(-1) == torch.tensor(self.codes)).any(dim=-1))
        self.assertTrue(bool(allowed.all()))

    def test_factorized_code_loss_backpropagates_through_each_target_family(self):
        head = FixedWidthCodeOutputHead(self.codes, d_model=16)
        hidden = torch.randn(1, 4, 16, requires_grad=True)
        targets = torch.tensor([[1, self.codes[0], RAW_UNICODE_BASE + ord("中"), self.codes[1]]])
        losses = head.loss(hidden, targets)
        self.assertTrue(torch.isfinite(losses["loss"]))
        losses["loss"].backward()
        self.assertIsNotNone(hidden.grad)
        self.assertTrue(torch.isfinite(hidden.grad).all())
        self.assertGreater(float(head.dictionary_head.weight.grad.abs().sum()), 0.0)
        self.assertGreater(float(head.unicode_low_head.weight.grad.abs().sum()), 0.0)

    def test_padding_is_ignored_and_invalid_targets_are_rejected(self):
        head = FixedWidthCodeOutputHead(self.codes, d_model=8)
        hidden = torch.randn(1, 2, 8)
        losses = head.loss(hidden, torch.tensor([[0, self.codes[0]]]))
        self.assertTrue(torch.isfinite(losses["loss"]))
        with self.assertRaisesRegex(ValueError, "unknown fixed-width"):
            head.loss(hidden, torch.tensor([[0, DICTIONARY_CODE_BASE + 99]]))
        with self.assertRaisesRegex(ValueError, "unknown fixed-width"):
            head.loss(hidden, torch.tensor([[0, RAW_UNICODE_BASE + 0xD800]]))


if __name__ == "__main__":
    unittest.main()
