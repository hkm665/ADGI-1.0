import tempfile
import unittest
from pathlib import Path

from adgi.streaming_normalization import normalized_identity_spool


class StreamingNormalizationTests(unittest.TestCase):
    def _normalize(self, text, read_bytes=8):
        source = tempfile.TemporaryFile(mode="w+b")
        source.write(text.encode("utf-32le"))
        source.seek(0)
        try:
            result, digest, byte_length = normalized_identity_spool(
                source, read_bytes=read_bytes
            )
            try:
                value = result.read()
                self.assertEqual(len(value), byte_length)
                import hashlib
                self.assertEqual(hashlib.sha256(value).hexdigest(), digest)
                return value.decode("utf-8")
            finally:
                result.close()
        finally:
            source.close()

    def test_matches_whole_string_nfc_and_whitespace_contract(self):
        samples = [
            "  Cafe\u0301   au lait  ",
            "A\u0315\u0300B",
            "\u1100\u1161\u11A8  x",
            "\uAC00\u11A8\tY",
            "🙂\n\u212B  z",
            "\u0301\u0327 starter",
        ]
        for text in samples:
            with self.subTest(text=text):
                expected = " ".join(__import__("unicodedata").normalize("NFC", text).split())
                self.assertEqual(self._normalize(text, read_bytes=8), expected)

    def test_ascii_safe_boundary_skips_unicode_normalization(self):
        from unittest.mock import patch
        from adgi.streaming_normalization import _is_safe_boundary

        with patch("adgi.streaming_normalization.unicodedata.normalize",
                   side_effect=AssertionError("ASCII fast path must not normalize")):
            self.assertTrue(_is_safe_boundary(["a"], "b"))
            self.assertTrue(_is_safe_boundary([" "], "x"))
        self.assertFalse(_is_safe_boundary([], "x"))

    def test_rejects_pathological_unbounded_combining_segment(self):
        source = tempfile.TemporaryFile(mode="w+b")
        source.write(("a" + "\u0301" * 20).encode("utf-32le"))
        source.seek(0)
        try:
            with self.assertRaisesRegex(ValueError, "exceeds max_segment_scalars"):
                normalized_identity_spool(source, max_segment_scalars=8)
        finally:
            source.close()

    def test_normalization_is_independent_of_utf32_read_chunk_size(self):
        text = ("prefix " + "e\u0301" + "\u1100\u1161\u11A8 " + "🙂") * 300
        expected = " ".join(__import__("unicodedata").normalize("NFC", text).split())
        for size in (4, 8, 64, 4096):
            with self.subTest(size=size):
                self.assertEqual(self._normalize(text, read_bytes=size), expected)


if __name__ == "__main__":
    unittest.main()
