import copy
import unittest

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None

from adgi.experimental_context_bottleneck import LearnedContextBottleneck
from adgi.experimental_native_compression_training import (
    compression_aware_native_code_training_step,
)
from adgi.native_code_transformer import ADGINativeCodeLanguageModel
from adgi.natural_language_codec import BOS_CODE, DICTIONARY_CODE_BASE, EOS_CODE, RAW_UNICODE_BASE


@unittest.skipIf(torch is None, "PyTorch is required")
class NativeCompressionTrainingStepTests(unittest.TestCase):
    def _models(self):
        torch.manual_seed(2718)
        teacher = ADGINativeCodeLanguageModel(
            [DICTIONARY_CODE_BASE], d_model=16, n_heads=4, n_layers=1,
            dropout=0.0, max_sequence_length=8,
        )
        student = copy.deepcopy(teacher)
        compressor = LearnedContextBottleneck(d_model=16, num_slots=2, num_heads=4)
        return student, teacher, compressor

    def _batch(self):
        inputs = torch.tensor([
            [BOS_CODE, RAW_UNICODE_BASE + ord("a"), RAW_UNICODE_BASE + ord("b"), RAW_UNICODE_BASE + ord("c")],
            [BOS_CODE, RAW_UNICODE_BASE + ord("x"), RAW_UNICODE_BASE + ord("y"), RAW_UNICODE_BASE + ord("z")],
        ])
        targets = torch.tensor([
            [RAW_UNICODE_BASE + ord("a"), RAW_UNICODE_BASE + ord("b"), RAW_UNICODE_BASE + ord("c"), EOS_CODE],
            [RAW_UNICODE_BASE + ord("x"), RAW_UNICODE_BASE + ord("y"), RAW_UNICODE_BASE + ord("z"), EOS_CODE],
        ])
        return inputs, targets

    def test_step_backpropagates_to_student_and_compressor_only(self):
        student, teacher, compressor = self._models()
        inputs, targets = self._batch()
        teacher.train()
        result = compression_aware_native_code_training_step(
            student, teacher, compressor, inputs, targets,
            split_index=2, prefix_samples=3,
        )
        self.assertTrue(torch.isfinite(result["total"]))
        self.assertTrue(torch.isfinite(result["next_token"]))
        self.assertTrue(torch.isfinite(result["distillation"]))
        self.assertEqual(tuple(result["memory_states"].shape), (2, 2, 16))
        result["total"].backward()
        self.assertTrue(any(p.grad is not None for p in student.parameters()))
        self.assertIsNotNone(compressor.slot_queries.grad)
        self.assertTrue(all(p.grad is None for p in teacher.parameters()))
        self.assertTrue(teacher.training)

    def test_memory_is_independent_of_future_continuation_codes(self):
        student, teacher, compressor = self._models()
        inputs, targets = self._batch()
        changed = inputs.clone()
        changed[:, 3] = RAW_UNICODE_BASE + ord("q")
        a = compression_aware_native_code_training_step(
            student, teacher, compressor, inputs, targets,
            split_index=2, prefix_samples=2,
        )
        b = compression_aware_native_code_training_step(
            student, teacher, compressor, changed, targets,
            split_index=2, prefix_samples=2,
        )
        self.assertTrue(torch.allclose(a["memory_states"], b["memory_states"], atol=1e-6, rtol=1e-6))

    def test_rejects_invalid_split_and_shared_teacher_student(self):
        student, teacher, compressor = self._models()
        inputs, targets = self._batch()
        with self.assertRaisesRegex(ValueError, "split_index"):
            compression_aware_native_code_training_step(
                student, teacher, compressor, inputs, targets, split_index=4,
            )
        with self.assertRaisesRegex(ValueError, "separate model"):
            compression_aware_native_code_training_step(
                student, student, compressor, inputs, targets, split_index=2,
            )


if __name__ == "__main__":
    unittest.main()
