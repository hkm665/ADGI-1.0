import tempfile
import unittest
from pathlib import Path

from adgi.native_data import load_text_documents
from adgi.native_transformer import NativeTransformerConfig


class NativeLongContextIngressTests(unittest.TestCase):
    def test_plain_text_preserves_original_utf8_bytes_and_newlines(self):
        source = "  第一行\r\n第二行\n尾部空格  \r\n"
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "source.txt"
            path.write_bytes(source.encode("utf-8"))
            documents = load_text_documents(path)
        self.assertEqual(len(documents), 1)
        self.assertEqual(documents[0].text.encode("utf-8"), source.encode("utf-8"))

    def test_plain_text_rejects_invalid_utf8_without_replacement(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "invalid.txt"
            path.write_bytes(b"valid\xffinvalid")
            with self.assertRaises(UnicodeDecodeError):
                load_text_documents(path)

    def test_test_profile_is_explicit_and_does_not_change_canonical_depth(self):
        test_profile = NativeTransformerConfig.adgi_test_profile()
        canonical = NativeTransformerConfig.adgi_48l_profile()
        research = NativeTransformerConfig.adgi_80l_profile()
        self.assertEqual(test_profile.n_layers, 2)
        self.assertEqual(canonical.n_layers, 48)
        self.assertEqual(research.n_layers, 80)
        with self.assertRaises(ValueError):
            NativeTransformerConfig.adgi_48l_profile(n_layers=80)


if __name__ == "__main__":
    unittest.main()
