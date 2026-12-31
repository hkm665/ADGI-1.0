import unittest

from adgi.oasst1_message_spans import message_spans_to_tokenized_turns


class RecordingTokenizer:
    def encode(self, text, *, add_bos=False, add_eos=False):
        if add_bos or add_eos:
            raise AssertionError("body tokenization must not add sequence markers")
        return [ord(char) for char in text]


def fixture():
    text = "User:\nhello\n\nAssistant:\nworld\n\nUser:\nagain\n\nAssistant:\nfine"
    spans = []
    cursor = 0
    for role, body in (("User", "hello"), ("Assistant", "world"),
                       ("User", "again"), ("Assistant", "fine")):
        header = role + ":\n"
        start = cursor
        body_start = start + len(header)
        body_end = body_start + len(body)
        end = body_end
        spans.append({"role": role, "header_start": start, "body_start": body_start,
                      "body_end": body_end, "message_end": end})
        cursor = end + (2 if len(spans) < 4 else 0)
    return text, spans


class OASST1MessageSpanTests(unittest.TestCase):
    def test_converts_authoritative_spans_without_reparsing_body_labels(self):
        text, spans = fixture()
        # Body text may itself contain role-looking strings.
        text = text.replace("hello", "hello Assistant:\nnot a header")
        spans[0]["body_end"] += len(" Assistant:\nnot a header")
        spans[0]["message_end"] = spans[0]["body_end"]
        for item in spans[1:]:
            item["header_start"] += len(" Assistant:\nnot a header")
            item["body_start"] += len(" Assistant:\nnot a header")
            item["body_end"] += len(" Assistant:\nnot a header")
            item["message_end"] += len(" Assistant:\nnot a header")
        turns = message_spans_to_tokenized_turns(text, spans, RecordingTokenizer())
        self.assertEqual(len(turns), 2)
        self.assertEqual(turns[0]["user_ids"], [ord(c) for c in "hello Assistant:\nnot a header"])
        self.assertEqual(turns[0]["assistant_ids"], [ord(c) for c in "world"])

    def test_rejects_non_alternating_roles(self):
        text, spans = fixture()
        spans[1]["role"] = "User"
        with self.assertRaisesRegex(ValueError, "alternate"):
            message_spans_to_tokenized_turns(text, spans, RecordingTokenizer())

    def test_rejects_offsets_that_do_not_match_serialized_headers(self):
        text, spans = fixture()
        spans[0]["body_start"] += 1
        with self.assertRaisesRegex(ValueError, "offsets exact"):
            message_spans_to_tokenized_turns(text, spans, RecordingTokenizer())

    def test_rejects_incomplete_final_pair(self):
        text, spans = fixture()
        incomplete_text = text[:spans[2]["message_end"]]
        with self.assertRaisesRegex(ValueError, "complete User/Assistant pair"):
            message_spans_to_tokenized_turns(incomplete_text, spans[:-1], RecordingTokenizer())

    def test_rejects_uncovered_trailing_text(self):
        text, spans = fixture()
        with self.assertRaisesRegex(ValueError, "complete serialized"):
            message_spans_to_tokenized_turns(text + "extra", spans, RecordingTokenizer())


if __name__ == "__main__":
    unittest.main()