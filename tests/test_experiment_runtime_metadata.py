import unittest

from scripts.context_conditioning_experiment import runtime_metadata as conditioning_metadata
from scripts.context_compositional_experiment import runtime_metadata as composition_metadata


class ExperimentRuntimeMetadataTests(unittest.TestCase):
    def _assert_runtime_details(self, metadata):
        self.assertIn("cpu_runtime_details", metadata)
        details = metadata["cpu_runtime_details"]
        self.assertIn("platform_release", details)
        self.assertIn("platform_version", details)
        self.assertIn("cpu_model", details)
        self.assertIsInstance(details["cpu_flags"], list)
        self.assertIn("torch_cpu_capability", details)
        self.assertIsInstance(details["torch_config"], str)
        self.assertIn("float32_matmul_precision", details)
        self.assertEqual(
            set(details["thread_environment"]),
            {
                "OMP_NUM_THREADS",
                "MKL_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS",
                "NUMEXPR_NUM_THREADS",
            },
        )

    def test_context_conditioning_records_numerical_runtime(self):
        self._assert_runtime_details(conditioning_metadata())

    def test_context_composition_records_numerical_runtime(self):
        self._assert_runtime_details(composition_metadata())


if __name__ == "__main__":
    unittest.main()
