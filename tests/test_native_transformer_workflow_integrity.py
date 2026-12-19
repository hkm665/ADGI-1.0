"""Static integrity checks for native workflow file references."""
from pathlib import Path
import re
import unittest


ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = ROOT / ".github" / "workflows" / "native-transformer.yml"


class NativeTransformerWorkflowIntegrityTests(unittest.TestCase):
    def test_python_and_shell_file_references_exist(self):
        content = WORKFLOW.read_text(encoding="utf-8")
        python_pattern = re.compile(
            r"python\s+(?:-m\s+pytest\s+-q\s+)?"
            r"(?P<path>(?:scripts|tests)/[A-Za-z0-9_./-]+\.py)"
        )
        shell_pattern = re.compile(
            r"test\s+-[fs]\s+(?P<path>(?:scripts|tests)/[A-Za-z0-9_./-]+\.py)"
        )
        referenced = python_pattern.findall(content) + shell_pattern.findall(content)
        self.assertTrue(referenced, "expected to discover workflow file references")
        missing = sorted({path for path in referenced if not (ROOT / path).is_file()})
        self.assertEqual(missing, [], f"workflow references missing files: {missing}")

    def test_current_shared_metric_ablation_remains_wired(self):
        content = WORKFLOW.read_text(encoding="utf-8")
        self.assertIn("scripts/context_shared_metric_unseen_symbol.py", content)
        self.assertIn("tests/test_context_shared_metric_unseen_symbol.py", content)
        self.assertNotIn("context_unseen_symbol_kv_address_ablation", content)


if __name__ == "__main__":
    unittest.main()
