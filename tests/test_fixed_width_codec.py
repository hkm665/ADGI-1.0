import unittest

from adgi.fixed_width_codec import CodecError, decode_stream, encode_text, stream_stats


class FixedWidthCodecTests(unittest.TestCase):
    def setUp(self):
        self.dictionary = {
            "我": "A",
            "你": "B",
            "人工智能": "CD",
            "人工智能技术": "EF",
            "技术": "G",
            "AI": "HI",
            "机器学习": "JK",
        }

    def test_round_trip_mixed_widths_and_raw_fallback(self):
        source = "我和你学习人工智能技术。AI\n机器学习!"
        stream = encode_text(source, self.dictionary, dictionary_version="v1")
        self.assertEqual(
            decode_stream(stream, self.dictionary, expected_dictionary_version="v1"),
            source,
        )

    def test_longest_registered_span_wins(self):
        source = "人工智能技术"
        stream = encode_text(source, self.dictionary)
        stats = stream_stats(stream)
        self.assertEqual(stats["encoded_payload_bytes"], 2)
        self.assertEqual(decode_stream(stream, self.dictionary), source)

    def test_unknown_text_is_preserved_as_utf8_fallback(self):
        source = "量子计算与新表达"
        stream = encode_text(source, self.dictionary)
        stats = stream_stats(stream)
        self.assertEqual(stats["raw_fallback_bytes"], len(source.encode("utf-8")))
        self.assertEqual(decode_stream(stream, self.dictionary), source)

    def test_spaces_punctuation_newlines_and_ascii_are_lossless(self):
        source = "人工智能 AI\nHello, world!\t25°C\\path"
        stream = encode_text(source, self.dictionary)
        self.assertEqual(decode_stream(stream, self.dictionary), source)

    def test_empty_text_round_trips(self):
        stream = encode_text("", self.dictionary)
        self.assertEqual(decode_stream(stream, self.dictionary), "")
        self.assertEqual(stream_stats(stream)["segment_count"], 0)

    def test_dictionary_version_mismatch_is_rejected(self):
        stream = encode_text("我", self.dictionary, dictionary_version="v1")
        with self.assertRaisesRegex(CodecError, "version mismatch"):
            decode_stream(stream, self.dictionary, expected_dictionary_version="v2")

    def test_duplicate_codes_are_rejected(self):
        with self.assertRaisesRegex(CodecError, "exactly one"):
            encode_text("我", {"我": "A", "你": "A"})

    def test_invalid_code_width_is_rejected(self):
        with self.assertRaisesRegex(CodecError, "one or two"):
            encode_text("我", {"我": "ABC"})

    def test_truncated_stream_is_rejected(self):
        stream = encode_text("人工智能", self.dictionary)
        with self.assertRaises(CodecError):
            decode_stream(stream[:-1], self.dictionary)

    def test_tampered_payload_is_detected(self):
        stream = bytearray(encode_text("我", self.dictionary))
        stream[-1] ^= 1
        with self.assertRaises(CodecError):
            decode_stream(stream, self.dictionary)

    def test_prefix_related_codes_are_not_ambiguous_across_segments(self):
        dictionary = {"甲": "A", "乙": "AB"}
        source = "甲乙甲"
        stream = encode_text(source, dictionary)
        self.assertEqual(decode_stream(stream, dictionary), source)

    def test_dictionary_addition_does_not_change_old_mapping(self):
        old = {"我": "A", "你": "B"}
        expanded = {"我": "A", "你": "B", "学习": "CD"}
        old_stream = encode_text("我你", old, dictionary_version="v1")
        self.assertEqual(
            decode_stream(old_stream, expanded, expected_dictionary_version="v1"),
            "我你",
        )


if __name__ == "__main__":
    unittest.main()
