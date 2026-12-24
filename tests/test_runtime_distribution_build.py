import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

class RuntimeDistributionBuildTests(unittest.TestCase):
    def test_builds_curated_runtime_and_excludes_internal_modules(self):
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / "runtime"
            result = subprocess.run(
                [sys.executable, str(root / "scripts" / "build_adgi_runtime_distribution.py"),
                 "--repo-root", str(root), "--output", str(output)],
                check=True, capture_output=True, text=True,
            )
            package = output / "adgi_runtime"
            self.assertIn("runtime package modules: 22", result.stdout)
            self.assertTrue((output / "pyproject.toml").is_file())
            self.assertTrue((output / "README.md").is_file())
            for required in ("native_language_provider.py", "native_transformer.py",
                             "native_inference_checkpoint.py", "native_moe.py", "nlp_system.py"):
                self.assertTrue((package / required).is_file())
            for forbidden in ("native_training", "native_pretrain", "native_checkpoint_store",
                              "checkpoint_store", "native_evidence_sft_data", "native_sft_data",
                              "long_context_benchmark", "native_execution_profile"):
                self.assertFalse((package / f"{forbidden}.py").exists())

if __name__ == "__main__":
    unittest.main()
