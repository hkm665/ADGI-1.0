import unittest

try:
    import torch
except ImportError:
    raise unittest.SkipTest("resource preflight contracts require PyTorch")

from adgi.native_resource_runtime import (
    _move_model_to_device_with_rollback,
    run_native_pretraining_preflight,
)


class NativeResourceRuntimeTests(unittest.TestCase):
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
