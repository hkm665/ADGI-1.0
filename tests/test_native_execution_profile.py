import unittest

try:
    import torch
except ImportError:
    torch = None

from adgi.native_execution_profile import build_execution_profile, compare_execution_profiles


@unittest.skipIf(torch is None, "PyTorch optional dependency not installed")
class NativeExecutionProfileTests(unittest.TestCase):
    def test_profile_is_stable_and_self_fingerprinted(self):
        first = build_execution_profile("cpu")
        second = build_execution_profile("cpu")
        self.assertEqual(first, second)
        self.assertEqual(compare_execution_profiles(first, second)["status"], "match")

    def test_compare_reports_profile_differences(self):
        saved = build_execution_profile("cpu")
        current = dict(saved)
        current["cpu_model"] = "different-cpu"
        result = compare_execution_profiles(saved, current)
        self.assertEqual(result["status"], "mismatch")
        self.assertEqual(result["differing_fields"], ["cpu_model"])

    def test_tampered_profile_fingerprint_is_rejected(self):
        saved = build_execution_profile("cpu")
        saved["cpu_model"] = "tampered"
        with self.assertRaisesRegex(ValueError, "fingerprint is invalid"):
            compare_execution_profiles(saved, build_execution_profile("cpu"))


if __name__ == "__main__":
    unittest.main()
