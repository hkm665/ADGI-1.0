import tempfile
import unittest
from pathlib import Path

from scripts.benchmark_long_context_runtime import _load_source


class LongContextRuntimeBenchmarkSourceTests(unittest.TestCase):
    def test_reads_exact_real_utf8_source_bytes(self):
        raw = "订单延期：供应商确认新的交付日期。".encode("utf-8")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "source.txt"
            path.write_bytes(raw)
            loaded, origin, name = _load_source(str(path), len(raw))
        self.assertEqual(loaded, raw)
        self.assertEqual(origin, "supplied_utf8_file")
        self.assertEqual(name, "source.txt")

    def test_rejects_mismatched_byte_count_and_invalid_utf8(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "source.txt"
            path.write_bytes("valid".encode("utf-8"))
            with self.assertRaisesRegex(ValueError, "does not match"):
                _load_source(str(path), 6)
            path.write_bytes(b"bad-\xff-byte")
            with self.assertRaisesRegex(ValueError, "valid UTF-8"):
                _load_source(str(path), None)

    def test_synthetic_control_is_exact_and_bounded(self):
        raw, origin, name = _load_source("", 1234)
        self.assertEqual(len(raw), 1234)
        self.assertEqual(origin, "synthetic_ascii_control")
        self.assertIsNone(name)
        raw_above_retired_limit, _, _ = _load_source("", 614401)
        self.assertEqual(len(raw_above_retired_limit), 614401)
        with self.assertRaisesRegex(ValueError, "between 1 and 4194304"):
            _load_source("", 4194305)


if __name__ == "__main__":
    unittest.main()
