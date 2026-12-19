import subprocess
import sys
import unittest


_BLOCK_TORCH = r"""
import importlib.abc
import runpy
import sys

class _BlockTorch(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "torch" or fullname.startswith("torch."):
            raise ModuleNotFoundError("No module named 'torch'", name="torch")
        return None

sys.meta_path.insert(0, _BlockTorch())
module = sys.argv[1]
arguments = sys.argv[2:]
sys.argv = [module, *arguments]
runpy.run_module(module, run_name="__main__")
"""


class OptionalNativeCliTests(unittest.TestCase):
    def _run_without_torch(self, module, *arguments):
        return subprocess.run(
            [sys.executable, "-c", _BLOCK_TORCH, module, *arguments],
            text=True,
            capture_output=True,
            check=False,
        )

    def test_native_pretrain_help_works_without_torch(self):
        result = self._run_without_torch("adgi.native_pretrain", "--help")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("usage:", result.stdout)
        self.assertIn("--data", result.stdout)

    def test_long_context_benchmark_help_works_without_torch(self):
        result = self._run_without_torch("adgi.long_context_benchmark", "--help")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("usage:", result.stdout)
        self.assertIn("--chunk-size", result.stdout)

    def test_native_pretrain_reports_install_extra_without_torch(self):
        result = self._run_without_torch(
            "adgi.native_pretrain", "--data", "missing.txt", "--output", "model.pt",
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('pip install "adgi[native]"', result.stderr)
        self.assertNotIn("Traceback", result.stderr)


if __name__ == "__main__":
    unittest.main()
