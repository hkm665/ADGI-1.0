import unittest

try:
    import torch
except ImportError:
    raise unittest.SkipTest("compression-aware loss tests require PyTorch")

from adgi.experimental_compression_objective import compression_aware_language_model_loss


class CompressionAwareLossTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(2718)
        self.student = torch.randn(2, 4, 7, requires_grad=True)
        self.teacher = torch.randn(2, 4, 7, requires_grad=True)
        self.targets = torch.randint(0, 7, (2, 4))

    def test_returns_finite_components_and_updates_only_student(self):
        losses = compression_aware_language_model_loss(self.student, self.teacher, self.targets)
        self.assertEqual(set(losses), {"total", "next_token", "distillation"})
        for value in losses.values():
            self.assertEqual(value.ndim, 0)
            self.assertTrue(torch.isfinite(value))
        losses["total"].backward()
        self.assertIsNotNone(self.student.grad)
        self.assertGreater(self.student.grad.abs().sum().item(), 0.0)
        self.assertIsNone(self.teacher.grad)

    def test_identical_logits_have_zero_distillation_term(self):
        logits = torch.randn(2, 4, 7)
        losses = compression_aware_language_model_loss(logits, logits.clone(), self.targets)
        self.assertAlmostEqual(losses["distillation"].item(), 0.0, places=6)

    def test_masked_positions_do_not_affect_losses(self):
        mask = torch.tensor([[True, True, False, False], [True, False, False, False]])
        changed_student = self.student.detach().clone()
        changed_teacher = self.teacher.detach().clone()
        changed_student[~mask] = torch.randn_like(changed_student[~mask]) * 100
        changed_teacher[~mask] = torch.randn_like(changed_teacher[~mask]) * 100
        first = compression_aware_language_model_loss(self.student, self.teacher, self.targets, valid_mask=mask)
        second = compression_aware_language_model_loss(changed_student, changed_teacher, self.targets, valid_mask=mask)
        for key in first:
            self.assertTrue(torch.allclose(first[key], second[key], atol=1e-6, rtol=1e-6))

    def test_zero_distill_weight_reduces_to_next_token_loss(self):
        losses = compression_aware_language_model_loss(
            self.student, self.teacher, self.targets, distill_weight=0
        )
        self.assertTrue(torch.equal(losses["total"], losses["next_token"]))

    def test_rejects_empty_mask_and_invalid_shapes(self):
        with self.assertRaisesRegex(ValueError, "at least one"):
            compression_aware_language_model_loss(
                self.student, self.teacher, self.targets,
                valid_mask=torch.zeros_like(self.targets, dtype=torch.bool),
            )
        with self.assertRaisesRegex(ValueError, "shape"):
            compression_aware_language_model_loss(self.student, self.teacher[:, :3], self.targets)

    def test_rejects_invalid_temperature_and_weight(self):
        with self.assertRaisesRegex(ValueError, "temperature"):
            compression_aware_language_model_loss(
                self.student, self.teacher, self.targets, temperature=0
            )
        with self.assertRaisesRegex(ValueError, "distill_weight"):
            compression_aware_language_model_loss(
                self.student, self.teacher, self.targets, distill_weight=-1
            )


if __name__ == "__main__":
    unittest.main()
