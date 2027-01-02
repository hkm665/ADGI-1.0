import copy
import unittest

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None

from adgi.experimental_native_code_distillation import native_code_chain_rule_distillation_kl
from adgi.native_code_objective import ADGIJointCodeObjective
from adgi.natural_language_codec import DICTIONARY_CODE_BASE


@unittest.skipIf(torch is None, "PyTorch is required")
class NativeCodeDistillationTests(unittest.TestCase):
    def _pair(self):
        teacher = ADGIJointCodeObjective([DICTIONARY_CODE_BASE], 16)
        student = copy.deepcopy(teacher)
        return student, teacher

    def test_identical_objectives_and_states_have_zero_kl(self):
        student, teacher = self._pair()
        hidden = torch.randn(2, 3, 16)
        result = native_code_chain_rule_distillation_kl(
            student, teacher, hidden, hidden, prefix_samples=8
        )
        self.assertAlmostEqual(float(result["total"]), 0.0, places=6)

    def test_gradients_reach_student_but_not_teacher(self):
        student, teacher = self._pair()
        student_hidden = torch.randn(2, 2, 16, requires_grad=True)
        teacher_hidden = torch.randn(2, 2, 16, requires_grad=True)
        result = native_code_chain_rule_distillation_kl(
            student, teacher, student_hidden, teacher_hidden, prefix_samples=4
        )
        result["total"].backward()
        self.assertIsNotNone(student_hidden.grad)
        self.assertIsNone(teacher_hidden.grad)
        self.assertIsNotNone(student.kind.weight.grad)
        self.assertIsNone(teacher.kind.weight.grad)

    def test_invalid_positions_are_excluded(self):
        student, teacher = self._pair()
        student_hidden = torch.randn(1, 3, 16)
        teacher_hidden = torch.randn(1, 3, 16)
        mask = torch.tensor([[True, False, True]])
        result = native_code_chain_rule_distillation_kl(
            student, teacher, student_hidden, teacher_hidden,
            valid_mask=mask, prefix_samples=2,
        )
        self.assertEqual(int(result["valid_positions"]), 2)

    def test_empty_dictionary_branch_remains_finite(self):
        student, teacher = self._pair()
        student.set_active_dictionary_codes([])
        teacher.set_active_dictionary_codes([])
        hidden = torch.randn(2, 3, 16)
        result = native_code_chain_rule_distillation_kl(
            student, teacher, hidden, hidden, prefix_samples=8
        )
        self.assertTrue(torch.isfinite(result["total"]))
        self.assertAlmostEqual(float(result["total"].detach()), 0.0, places=6)

    def test_dictionary_activation_mismatch_is_rejected(self):
        student, teacher = self._pair()
        student.set_active_dictionary_codes([])
        with self.assertRaisesRegex(ValueError, "active dictionary masks"):
            native_code_chain_rule_distillation_kl(
                student, teacher, torch.randn(1, 1, 16), torch.randn(1, 1, 16)
            )

    def test_invalid_mask_and_sample_count_are_rejected(self):
        student, teacher = self._pair()
        h = torch.randn(1, 2, 16)
        with self.assertRaisesRegex(ValueError, "at least one position"):
            native_code_chain_rule_distillation_kl(
                student, teacher, h, h, valid_mask=torch.zeros(1, 2, dtype=torch.bool)
            )
        with self.assertRaisesRegex(ValueError, "prefix_samples"):
            native_code_chain_rule_distillation_kl(
                student, teacher, h, h, prefix_samples=0
            )


if __name__ == "__main__":
    unittest.main()
