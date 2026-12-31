import unittest

try:
    import torch
except ImportError:
    raise unittest.SkipTest("fixed-width model interface tests require PyTorch")

from adgi.natural_language_codec import DICTIONARY_CODE_BASE, RAW_UNICODE_BASE
from adgi.natural_language_model_interface import (
    ContextPrototypeBank, ContextualCodeEmbedding,
    FixedWidthCodeEmbedding, FixedWidthCodeOutputHead,
)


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


    def test_conditional_unicode_heads_receive_predecessor_gradients(self):
        head = FixedWidthCodeOutputHead(self.codes, d_model=8)
        hidden = torch.randn((1, 1, 8), requires_grad=True)
        target = torch.tensor([[RAW_UNICODE_BASE + 0x1F642]])
        loss = head.loss(hidden, target)["loss"]
        loss.backward()
        self.assertGreater(float(head.unicode_high_context.weight.grad[1].abs().sum()), 0.0)
        self.assertGreater(float(head.unicode_mid_context.weight.grad[0xF6].abs().sum()), 0.0)

    def test_legacy_output_head_checkpoint_loads_strictly(self):
        head = FixedWidthCodeOutputHead(self.codes, d_model=8)
        legacy = dict(head.state_dict())
        legacy.pop("unicode_high_context.weight")
        legacy.pop("unicode_mid_context.weight")
        restored = FixedWidthCodeOutputHead(self.codes, d_model=8)
        restored.load_state_dict(legacy, strict=True)
        self.assertTrue(torch.equal(
            restored.unicode_high_context.weight,
            torch.zeros_like(restored.unicode_high_context.weight),
        ))
        self.assertTrue(torch.equal(
            restored.unicode_mid_context.weight,
            torch.zeros_like(restored.unicode_mid_context.weight),
        ))

    def test_context_prototypes_select_different_senses_for_same_stable_code(self):
        code = self.codes[0]
        bank = ContextPrototypeBank(self.codes, d_model=2, max_prototypes=2)
        contexts = torch.tensor([[5., 0.], [0., 5.], [4.8, 0.1], [0.1, 4.8]])
        report = bank.set_code_prototypes(code, contexts)
        self.assertEqual(report["prototype_count"], 2)
        code_ids = torch.tensor([code, code])
        queries = torch.tensor([[8., 0.], [0., 8.]])
        selected, has = bank(code_ids, queries)
        self.assertTrue(bool(has.all()))
        self.assertGreater(float(selected[0, 0]), float(selected[0, 1]))
        self.assertGreater(float(selected[1, 1]), float(selected[1, 0]))
        self.assertFalse(torch.allclose(selected[0], selected[1]))

    def test_context_prototype_selection_is_independent_of_occurrence_order(self):
        code = self.codes[0]
        vectors = torch.tensor([[1., 0.], [0., 1.], [-1., 0.], [0., -1.]])
        left = ContextPrototypeBank(self.codes, d_model=2, max_prototypes=3)
        right = ContextPrototypeBank(self.codes, d_model=2, max_prototypes=3)
        left.set_code_prototypes(code, vectors)
        right.set_code_prototypes(code, vectors.flip(0))
        self.assertTrue(torch.equal(left.prototypes, right.prototypes))
        self.assertTrue(torch.equal(left.prototype_mask, right.prototype_mask))

    def test_contextual_embedding_preserves_code_identity_and_falls_back_without_prototypes(self):
        base = FixedWidthCodeEmbedding(self.codes, d_model=4)
        bank = ContextPrototypeBank(self.codes, d_model=4, max_prototypes=2)
        combined = ContextualCodeEmbedding(base, bank)
        codes = torch.tensor([self.codes[0], self.codes[1]])
        queries = torch.randn(2, 4)
        result = combined(codes, queries)
        self.assertTrue(torch.equal(result, base(codes)))
        bank.set_code_prototypes(self.codes[0], torch.tensor([[1., 2., 3., 4.], [4., 3., 2., 1.]]))
        result = combined(codes, queries)
        self.assertFalse(torch.equal(result[0], base(codes)[0]))
        self.assertTrue(torch.equal(result[1], base(codes)[1]))

    def test_contextual_embedding_projects_context_and_backpropagates(self):
        base = FixedWidthCodeEmbedding(self.codes, d_model=4)
        bank = ContextPrototypeBank(self.codes, d_model=4, max_prototypes=2)
        bank.set_code_prototypes(self.codes[0], torch.tensor([[1., 0., 0., 0.], [0., 1., 0., 0.]]))
        combined = ContextualCodeEmbedding(base, bank)
        codes = torch.tensor([self.codes[0]])
        queries = torch.tensor([[2., 0., 0., 0.]], requires_grad=True)
        objective = (combined(codes, queries) * torch.tensor([1., 2., 3., 4.])).sum()
        objective.backward()
        self.assertIsNotNone(queries.grad)
        self.assertGreater(float(queries.grad.abs().sum()), 0.0)
        self.assertIsNotNone(combined.context_projection.weight.grad)
        self.assertGreater(float(combined.context_projection.weight.grad.abs().sum()), 0.0)
        self.assertIsNotNone(combined.context_gate.grad)

    def test_contextual_embedding_handles_special_and_unicode_fallback_codes(self):
        base = FixedWidthCodeEmbedding(self.codes, d_model=4)
        bank = ContextPrototypeBank(self.codes, d_model=4, max_prototypes=2)
        combined = ContextualCodeEmbedding(base, bank)
        codes = torch.tensor([0, 1, RAW_UNICODE_BASE + ord("中"), self.codes[0]])
        queries = torch.randn(4, 4)
        result = combined(codes, queries)
        self.assertTrue(torch.equal(result[:3], base(codes)[:3]))
        self.assertTrue(torch.equal(result[3], base(codes)[3]))

    def test_context_prototype_bank_deduplicates_identical_occurrences(self):
        bank = ContextPrototypeBank(self.codes, d_model=2, max_prototypes=4)
        report = bank.set_code_prototypes(
            self.codes[0],
            torch.tensor([[1., 0.], [1., 0.], [1., 0.], [1., 0.]])
        )
        self.assertEqual(report["prototype_count"], 1)
        self.assertEqual(int(bank.prototype_mask[0].sum()), 1)

    def test_context_prototype_bank_rejects_unknown_dictionary_code_in_forward(self):
        bank = ContextPrototypeBank(self.codes, d_model=2, max_prototypes=2)
        with self.assertRaisesRegex(ValueError, "unknown dictionary code"):
            bank(torch.tensor([DICTIONARY_CODE_BASE + 999]), torch.ones(1, 2))

    def test_context_prototype_bank_rejects_code_device_mismatch(self):
        bank = ContextPrototypeBank(self.codes, d_model=2, max_prototypes=2)
        meta_codes = torch.empty((1,), dtype=torch.long, device="meta")
        with self.assertRaisesRegex(ValueError, "codes must be on the same device"):
            bank(meta_codes, torch.ones(1, 2))

    def test_context_prototype_bank_rejects_query_device_mismatch(self):
        bank = ContextPrototypeBank(self.codes, d_model=2, max_prototypes=2)
        meta_queries = torch.empty((1, 2), dtype=torch.float32, device="meta")
        with self.assertRaisesRegex(ValueError, "context_queries must be on the same device"):
            bank(torch.tensor([self.codes[0]]), meta_queries)

    def test_context_prototype_bank_rejects_non_finite_queries(self):
        bank = ContextPrototypeBank(self.codes, d_model=2, max_prototypes=2)
        queries = torch.tensor([[float("inf"), 0.]])
        with self.assertRaisesRegex(ValueError, "context_queries must be finite"):
            bank(torch.tensor([self.codes[0]]), queries)

    def test_context_prototype_bank_rejects_non_positive_dimension(self):
        with self.assertRaisesRegex(ValueError, "d_model"):
            ContextPrototypeBank(self.codes, d_model=0)

    def test_context_prototype_bank_rejects_bad_vectors_and_unknown_codes(self):
        bank = ContextPrototypeBank(self.codes, d_model=3, max_prototypes=2)
        with self.assertRaisesRegex(ValueError, "finite"):
            bank.set_code_prototypes(self.codes[0], torch.tensor([[float("nan"), 0., 0.]]))
        with self.assertRaisesRegex(ValueError, "unknown dictionary code"):
            bank.set_code_prototypes(DICTIONARY_CODE_BASE + 999, torch.ones(1, 3))


    def test_output_head_never_predicts_values_above_unicode_maximum(self):
        head = FixedWidthCodeOutputHead(self.codes, d_model=8)
        with torch.no_grad():
            head.kind_head.weight.zero_(); head.kind_head.bias[:] = torch.tensor([-100., -100., 100.])
            head.unicode_high_head.weight.zero_(); head.unicode_high_head.bias.fill_(-100.)
            head.unicode_high_head.bias[16] = 100.
            head.unicode_high_context.weight.zero_()
            head.unicode_mid_context.weight.zero_()
            head.unicode_mid_head.weight.zero_(); head.unicode_mid_head.bias.fill_(-100.)
            head.unicode_mid_head.bias[255] = 100.
            head.unicode_mid_head.bias[15] = 90.
            head.unicode_low_head.weight.zero_(); head.unicode_low_head.bias.zero_()
        predicted = head.predict_codes(torch.zeros((1, 1, 8)))
        self.assertLessEqual(int(predicted.item()), RAW_UNICODE_BASE + 0x10FFFF)

    def test_output_head_masks_middle_bytes_above_unicode_maximum(self):
        head = FixedWidthCodeOutputHead(self.codes, d_model=8)
        with torch.no_grad():
            head.kind_head.weight.zero_(); head.kind_head.bias[:] = torch.tensor([-100., -100., 100.])
            head.unicode_high_head.weight.zero_(); head.unicode_high_head.bias.fill_(-100.)
            head.unicode_high_head.bias[16] = 100.
            head.unicode_high_context.weight.zero_()
            head.unicode_mid_context.weight.zero_()
            head.unicode_mid_head.weight.zero_(); head.unicode_mid_head.bias.fill_(-100.)
            head.unicode_mid_head.bias[255] = 100.
            head.unicode_mid_head.bias[0x10] = 100.
            head.unicode_mid_head.bias[0x0F] = 90.
            head.unicode_low_head.weight.zero_(); head.unicode_low_head.bias.fill_(-100.)
            head.unicode_low_head.bias[255] = 100.
        predicted = head.predict_codes(torch.zeros((1, 1, 8)))
        self.assertEqual(int(predicted.item()), RAW_UNICODE_BASE + 0x10FFFF)

    def test_output_head_keeps_maximum_unicode_scalar_trainable(self):
        head = FixedWidthCodeOutputHead(self.codes, d_model=8)
        hidden = torch.zeros((1, 1, 8), requires_grad=True)
        target = torch.tensor([[RAW_UNICODE_BASE + 0x10FFFF]])
        losses = head.loss(hidden, target)
        losses["loss"].backward()
        self.assertTrue(torch.isfinite(losses["loss"]))
        self.assertGreater(abs(float(head.unicode_mid_head.bias.grad[0x0F])), 0.0)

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
