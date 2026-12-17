import unittest

try:
    import torch
except ImportError:
    raise unittest.SkipTest("resource preflight contracts require PyTorch")

from adgi.native_resource_runtime import run_native_pretraining_preflight


class NativeResourceRuntimeTests(unittest.TestCase):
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
