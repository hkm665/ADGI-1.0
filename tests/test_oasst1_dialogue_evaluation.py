import unittest

from adgi.native_data import TextDocument
from adgi.native_tokenizer import ByteBPETokenizer
from scripts.evaluate_native_pretrain_generation import _heldout_generation_prefixes


class OASST1DialogueEvaluationTests(unittest.TestCase):
    def test_prompt_ends_at_assistant_prefix_and_reference_ends_at_turn_eos(self):
        text = "User:\nWhat is 2 plus 2?\n\nAssistant:\nThe answer is four."
        offset = len(text)
        tokenizer = ByteBPETokenizer.train([text], vocab_size=300)
        document = TextDocument("dialogue-1", text, "fixture", (), (offset,))
        prefixes = _heldout_generation_prefixes(
            document, tokenizer, prompt_tokens=64, max_new_tokens=64,
            min_expected_continuation_tokens=2,
        )
        self.assertIsNotNone(prefixes)
        prompt, expected = prefixes
        self.assertEqual(
            tokenizer.decode(prompt),
            "User:\nWhat is 2 plus 2?\n\nAssistant:\n",
        )
        self.assertEqual(tokenizer.decode(expected[:-1]), "The answer is four.")
        self.assertEqual(expected[-1], tokenizer.EOS)

    def test_oversized_user_prompt_is_skipped_not_silently_truncated(self):
        text = "User:\n" + ("long question " * 30) + "\n\nAssistant:\nanswer"
        document = TextDocument("dialogue-long", text, "fixture", (), (len(text),))
        tokenizer = ByteBPETokenizer.train([text], vocab_size=300)
        self.assertIsNone(_heldout_generation_prefixes(
            document, tokenizer, prompt_tokens=8, max_new_tokens=64,
            min_expected_continuation_tokens=1,
        ))

    def test_legacy_document_keeps_reproducible_prefix_protocol(self):
        text = "User:\nquestion\n\nAssistant:\nanswer"
        document = TextDocument("legacy", text, "fixture")
        tokenizer = ByteBPETokenizer.train([text], vocab_size=300)
        prefixes = _heldout_generation_prefixes(
            document, tokenizer, prompt_tokens=8, max_new_tokens=16,
            min_expected_continuation_tokens=1,
        )
        self.assertIsNotNone(prefixes)
        prompt, _expected = prefixes
        self.assertEqual(prompt[0], tokenizer.BOS)
        self.assertLessEqual(len(prompt), 8)


if __name__ == "__main__":
    unittest.main()
