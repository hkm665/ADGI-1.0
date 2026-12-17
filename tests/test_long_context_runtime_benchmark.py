import unittest

from scripts.benchmark_long_context_runtime import _source


class LongContextRuntimeBenchmarkTests(unittest.TestCase):
    def test_source_generator_is_exact_utf8_at_capacity_boundaries(self):
        for byte_count in (1, 1024, 102400, 307200, 614400):
            with self.subTest(byte_count=byte_count):
                first = _source(byte_count)
                second = _source(byte_count)
                self.assertEqual(len(first), byte_count)
                self.assertEqual(first, second)
                first.decode("utf-8", errors="strict")


if __name__ == "__main__":
    unittest.main()
