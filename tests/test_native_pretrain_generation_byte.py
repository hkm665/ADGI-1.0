import unittest

from adgi.native_transformer import ByteTokenizer
from adgi.native_tokenizer import ByteBPETokenizer
from scripts.evaluate_native_pretrain_generation import (
    _audit_generated_bytes,
    _byte_generation_metrics,
    _raw_bytes_from_token_ids,
    _restore_tokenizer,
)


class NativePretrainGenerationTokenizerTests(unittest.TestCase):
    def test_restore_byte_and_bpe_tokenizers_from_checkpoint_metadata(self):
        byte = ByteTokenizer()
        self.assertIsInstance(_restore_tokenizer(byte.to_metadata()), ByteTokenizer)

        bpe = ByteBPETokenizer.train(
            ["中文 English dialogue", "Another English document"],
            vocab_size=280,
        )
        restored = _restore_tokenizer(bpe.to_metadata())
        self.assertIsInstance(restored, ByteBPETokenizer)
        self.assertEqual(restored.to_metadata(), bpe.to_metadata())

    def test_byte_output_audit_preserves_invalid_raw_bytes(self):
        tokenizer = ByteTokenizer()
        ids = tokenizer.encode("A", add_bos=False) + [0xFF + 4]
        audit = _audit_generated_bytes(tokenizer, ids)
        self.assertFalse(audit["valid_utf8"])
        self.assertEqual(audit["raw_bytes_hex"], "41ff")
        self.assertEqual(audit["raw_byte_count"], 2)
        self.assertEqual(audit["invalid_reason"], "invalid start byte")
        self.assertFalse(audit["trailing_incomplete_codepoint"])

    def test_bpe_output_audit_uses_underlying_utf8_bytes(self):
        tokenizer = ByteBPETokenizer.train(
            ["中文 English dialogue", "Another English document"],
            vocab_size=280,
        )
        ids = tokenizer.encode("中文", add_bos=False)
        raw, special = _raw_bytes_from_token_ids(tokenizer, ids)
        self.assertEqual(raw, "中文".encode("utf-8"))
        self.assertEqual(special, [])
        audit = _audit_generated_bytes(tokenizer, ids)
        self.assertTrue(audit["valid_utf8"])
        self.assertEqual(audit["decoded_text"], "中文")

    def test_byte_metrics_are_tokenizer_independent(self):
        metrics = _byte_generation_metrics(b"abcabc")
        self.assertAlmostEqual(metrics["unique_byte_ratio"], 3 / 6)
        self.assertAlmostEqual(metrics["repeated_byte_ngram_ratio"], 0.25)


if __name__ == "__main__":
    unittest.main()
