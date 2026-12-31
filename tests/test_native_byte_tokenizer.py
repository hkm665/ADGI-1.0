import unittest
from adgi.native_transformer import ByteTokenizer
from adgi.native_pretrain import build_parser
class ByteTokenizerContractTests(unittest.TestCase):
    def test_utf8_round_trip_for_multilingual_and_extended_text(self):
        tokenizer = ByteTokenizer()
        samples = [
            "中文与English混合",
            "emoji 😀 🧠",
            "e\u0301 and é are distinct byte sequences",
            "罕见字𠮷",
            "def f(x): return x * 2\n",
            "العربية Ελληνικά हिन्दी",
        ]
        for sample in samples:
            with self.subTest(sample=sample):
                ids = tokenizer.encode(sample)
                self.assertEqual(tokenizer.decode(ids, errors="strict"), sample)
    def test_metadata_round_trip_is_stable(self):
        tokenizer = ByteTokenizer()
        metadata = tokenizer.to_metadata()
        self.assertEqual(metadata, {
            "tokenizer": "utf8-byte-v1",
            "kind": "byte-utf8-v1",
            "vocab_size": 260,
        })
        restored = ByteTokenizer.from_metadata(metadata)
        self.assertEqual(restored.to_metadata(), metadata)
    def test_metadata_rejects_wrong_vocab_or_kind(self):
        tokenizer = ByteTokenizer()
        for metadata in (
            {"tokenizer": "utf8-byte-v1", "kind": "byte-utf8-v1", "vocab_size": 259},
            {"tokenizer": "utf8-byte-v1", "kind": "other", "vocab_size": 260},
        ):
            with self.subTest(metadata=metadata):
                with self.assertRaises(ValueError):
                    ByteTokenizer.from_metadata(metadata)
    def test_strict_decode_rejects_invalid_utf8(self):
        tokenizer = ByteTokenizer()
        with self.assertRaises(UnicodeDecodeError):
            tokenizer.decode([0xFF + 4], errors="strict")
        self.assertIn("\ufffd", tokenizer.decode([0xFF + 4], errors="replace"))
    def test_raw_byte_audit_reports_valid_utf8_and_special_tokens(self):
        tokenizer = ByteTokenizer()
        ids = [tokenizer.BOS, *tokenizer.encode("中文😀", add_bos=False), tokenizer.EOS]
        audit = tokenizer.audit_decode(ids)
        self.assertTrue(audit["valid_utf8"])
        self.assertEqual(audit["decoded_text"], "中文😀")
        self.assertEqual(audit["raw_bytes_hex"], "e4b8ade69687f09f9880")
        self.assertEqual(audit["special_token_ids"], [tokenizer.BOS, tokenizer.EOS])
        self.assertFalse(audit["trailing_incomplete_codepoint"])

    def test_raw_byte_audit_distinguishes_invalid_interior_from_truncated_tail(self):
        tokenizer = ByteTokenizer()
        interior = tokenizer.audit_decode(tokenizer.encode("A", add_bos=False) + [0xFF + 4] + tokenizer.encode("B", add_bos=False))
        self.assertFalse(interior["valid_utf8"])
        self.assertFalse(interior["trailing_incomplete_codepoint"])
        self.assertEqual(interior["invalid_reason"], "invalid start byte")

        truncated = tokenizer.audit_decode([0xE4 + 4, 0xB8 + 4])
        self.assertFalse(truncated["valid_utf8"])
        self.assertTrue(truncated["trailing_incomplete_codepoint"])
        self.assertEqual(truncated["raw_bytes_hex"], "e4b8")

    def test_pretraining_cli_keeps_bpe_default_and_exposes_byte_mode(self):
        parser = build_parser()
        defaults = parser.parse_args(["--data", "corpus.jsonl", "--output", "model.pt"])
        byte_mode = parser.parse_args([
            "--data", "corpus.jsonl", "--output", "model.pt",
            "--tokenizer-type", "byte",
        ])
        self.assertEqual(defaults.tokenizer_type, "bpe")
        self.assertEqual(byte_mode.tokenizer_type, "byte")
    def test_decode_rejects_out_of_range_ids(self):
        tokenizer = ByteTokenizer()
        for token_id in (-1, 260, 999):
            with self.subTest(token_id=token_id):
                with self.assertRaisesRegex(ValueError, "outside"):
                    tokenizer.decode([token_id])
if __name__ == "__main__":
    unittest.main()