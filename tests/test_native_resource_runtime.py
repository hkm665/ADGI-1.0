import unittest

try:
    import torch
except ImportError:
    raise unittest.SkipTest("resource preflight contracts require PyTorch")

from adgi.native_resource_runtime import (
    _move_model_to_device_with_rollback,
    _pad_batch_to_sequence_length,
    run_native_pretraining_preflight,
)


class NativeResourceRuntimeTests(unittest.TestCase):
    def test_preflight_batch_padding_masks_added_tokens_and_loss(self):
        batch = {
            "input_ids": torch.tensor([[1, 2, 3]]),
            "labels": torch.tensor([[1, 2, 3]]),
            "attention_mask": torch.tensor([[1, 1, 1]]),
            "segment_ids": torch.tensor([[4, 4, 4]]),
            "position_ids": torch.tensor([[0, 1, 2]]),
        }
        padded = _pad_batch_to_sequence_length(batch, 6)
        self.assertEqual(tuple(padded["input_ids"].shape), (1, 6))
        self.assertEqual(padded["input_ids"].tolist(), [[1, 2, 3, 0, 0, 0]])
        self.assertEqual(padded["labels"].tolist(), [[1, 2, 3, -100, -100, -100]])
        self.assertEqual(padded["attention_mask"].tolist(), [[1, 1, 1, 0, 0, 0]])
        self.assertEqual(padded["segment_ids"].tolist(), [[4, 4, 4, -1, -1, -1]])
        self.assertEqual(padded["position_ids"].tolist(), [[0, 1, 2, 0, 0, 0]])

    def test_preflight_padding_reserves_cognitive_prefix_inside_model_limit(self):
        batch = {
            "input_ids": torch.tensor([[5, 6, 7]]),
            "context_input_ids": torch.tensor([[8, 9, 0, 0]]),
            "context_type_ids": torch.tensor([[1, 1, 0, 0]]),
            "context_attention_mask": torch.tensor([[1, 1, 0, 0]]),
        }
        padded = _pad_batch_to_sequence_length(batch, 8)
        self.assertEqual(tuple(padded["input_ids"].shape), (1, 4))
        self.assertEqual(tuple(padded["context_input_ids"].shape), (1, 4))
        self.assertEqual(
            padded["attention_mask"].tolist(),
            [[1, 1, 1, 0]],
        )
        self.assertEqual(
            padded["labels"].tolist(),
            [[5, 6, 7, -100]],
        )
        self.assertEqual(
            padded["context_attention_mask"].tolist(),
            [[1, 1, 0, 0]],
        )
        self.assertEqual(
            padded["input_ids"].shape[1] + padded["context_input_ids"].shape[1],
            8,
        )

    def test_preflight_rejects_cognitive_prefix_that_exceeds_model_limit(self):
        batch = {
            "input_ids": torch.tensor([[5, 6, 7]]),
            "context_input_ids": torch.ones((1, 6), dtype=torch.long),
        }
        with self.assertRaisesRegex(ValueError, "cognitive prefix leaves no room"):
            _pad_batch_to_sequence_length(batch, 6)

    def test_preflight_padding_masks_implicit_labels_too(self):
        input_ids = torch.tensor([[5, 6, 7]])
        padded = _pad_batch_to_sequence_length({"input_ids": input_ids}, 5)
        self.assertEqual(padded["labels"].tolist(), [[5, 6, 7, -100, -100]])
        self.assertEqual(padded["attention_mask"].tolist(), [[1, 1, 1, 0, 0]])

    def test_preflight_batch_padding_rejects_overlong_batch(self):
        batch = {"input_ids": torch.ones((1, 7), dtype=torch.long)}
        with self.assertRaisesRegex(ValueError, "exceeds model max_sequence_length"):
            _pad_batch_to_sequence_length(batch, 6)

    def test_partial_device_transfer_failure_rolls_model_back_to_cpu(self):
        class PartiallyMovable:
            def __init__(self):
                self.calls = []

            def to(self, device):
                self.calls.append(str(device))
                if str(device).startswith("cuda"):
                    raise RuntimeError("simulated partial CUDA allocation failure")
                return self

        model = PartiallyMovable()
        with self.assertRaisesRegex(RuntimeError, "simulated partial CUDA allocation failure"):
            _move_model_to_device_with_rollback(model, torch.device("cuda"))
        self.assertEqual(model.calls, ["cuda", "cpu"])

    def test_partial_transfer_and_cpu_rollback_failure_are_reported_as_unsafe(self):
        class UnrecoverableModel:
            def __init__(self):
                self.calls = []

            def to(self, device):
                self.calls.append(str(device))
                if str(device).startswith("cuda"):
                    raise RuntimeError("simulated partial CUDA allocation failure")
                if str(device) == "cpu":
                    raise RuntimeError("simulated CPU rollback failure")
                return self

        model = UnrecoverableModel()
        with self.assertRaisesRegex(RuntimeError, "device state is unknown"):
            _move_model_to_device_with_rollback(model, torch.device("cuda"))
        self.assertEqual(model.calls, ["cuda", "cpu"])

    def test_cpu_training_reports_preflight_not_applicable_without_consuming_loader(self):
        class NonIterable:
            pass

        result = run_native_pretraining_preflight(
            object(),
            NonIterable(),
            device="cpu",
            profile_id="smoke",
            micro_batch_size=1,
        )
        self.assertEqual(result["status"], "not_applicable")
        self.assertEqual(result["reason"], "non_cuda_device")
        self.assertEqual(result["device"], "cpu")


if __name__ == "__main__":
    unittest.main()
