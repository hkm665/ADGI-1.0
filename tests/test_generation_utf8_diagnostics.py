import unittest

from adgi.native_tokenizer import ByteBPETokenizer
from adgi.native_transformer import ByteTokenizer
from scripts.evaluate_native_pretrain_generation import (
    _generation_output_gate_failures,
    _utf8_diagnostic,
)


class GenerationUtf8DiagnosticTests(unittest.TestCase):
    def setUp(self):
        self.tokenizer = ByteTokenizer()

    def ids(self, raw):
        return [byte + 4 for byte in raw]

    def test_valid_utf8_is_reported_without_error(self):
        result = _utf8_diagnostic(
            self.tokenizer, self.ids("hello 中文".encode("utf-8")),
            termination_reason="eos",
        )
        self.assertTrue(result["valid"])
        self.assertIsNone(result["error_kind"])
        self.assertEqual(result["termination_reason"], "eos")
        self.assertFalse(result["at_output_boundary"])

    def test_terminal_incomplete_two_three_and_four_byte_sequences(self):
        for raw in (b"A\xc2", b"A\xe4\xb8", b"A\xf0\x9f\x92"):
            with self.subTest(raw=raw):
                result = _utf8_diagnostic(
                    self.tokenizer, self.ids(raw),
                    termination_reason="max_new_tokens",
                )
                self.assertFalse(result["valid"])
                self.assertEqual(result["error_kind"], "terminal_incomplete_codepoint")
                self.assertTrue(result["at_output_boundary"])
                self.assertEqual(result["error_start_byte"], len(raw) - (len(raw) - 1))
                self.assertEqual(result["termination_reason"], "max_new_tokens")

    def test_invalid_continuation_inside_output_is_not_boundary_truncation(self):
        raw = b"valid-prefix \xe4\x20 trailing"
        result = _utf8_diagnostic(
            self.tokenizer, self.ids(raw), termination_reason="max_new_tokens",
        )
        self.assertFalse(result["valid"])
        self.assertEqual(result["error_kind"], "malformed_interior_utf8")
        self.assertFalse(result["at_output_boundary"])
        self.assertEqual(result["error_reason"], "invalid continuation byte")

    def test_generation_gate_does_not_fail_on_codepoint_cut_by_token_cap(self):
        summary = {
            "greedy_malformed_interior_utf8_sample_count": 0,
            "sampled_malformed_interior_utf8_sample_count": 0,
            "greedy_terminal_incomplete_eos_sample_count": 0,
            "sampled_terminal_incomplete_eos_sample_count": 0,
            "greedy_invalid_special_token_sample_count": 0,
            "sampled_invalid_special_token_sample_count": 0,
            "greedy_empty_output_sample_count": 0,
            "sampled_empty_output_sample_count": 0,
        }
        self.assertEqual(_generation_output_gate_failures(summary), [])

    def test_generation_gate_rejects_interior_corruption_and_eos_mid_codepoint(self):
        summary = {
            "greedy_malformed_interior_utf8_sample_count": 1,
            "sampled_malformed_interior_utf8_sample_count": 0,
            "greedy_terminal_incomplete_eos_sample_count": 0,
            "sampled_terminal_incomplete_eos_sample_count": 1,
            "greedy_invalid_special_token_sample_count": 0,
            "sampled_invalid_special_token_sample_count": 0,
            "greedy_empty_output_sample_count": 0,
            "sampled_empty_output_sample_count": 0,
        }
        failures = _generation_output_gate_failures(summary)
        self.assertEqual(len(failures), 2)
        self.assertTrue(any("malformed interior UTF-8" in item for item in failures))
        self.assertTrue(any("ended by EOS" in item for item in failures))

    def test_byte_bpe_pieces_are_audited_as_raw_bytes(self):
        tokenizer = ByteBPETokenizer.train(["hello 中文"], vocab_size=268)
        token_ids = tokenizer.encode("hello 中文", add_bos=False)
        result = _utf8_diagnostic(
            tokenizer, token_ids, termination_reason="eos",
        )
        self.assertTrue(result["valid"])
        self.assertEqual(result["byte_length"], len("hello 中文".encode("utf-8")))


if __name__ == "__main__":
    unittest.main()
