import unittest

from scripts.evaluate_tokenizer_vocab_sizes import evaluate


class ReplacementCharacterTokenizer:
    vocab_size = 260

    def encode(self, text, *, add_bos=False, add_eos=False):
        return [4]

    def decode(self, ids):
        return "\ufffd"


class TokenizerVocabularyEvaluationTests(unittest.TestCase):
    def test_replacement_characters_are_counted_as_unicode_not_literal_escape(self):
        rows = [{
            "id": "example-1",
            "tree_id": "tree-1",
            "language": "en",
            "domain": "dialogue",
            "texts": ["hello", "world"],
        }]

        report = evaluate(ReplacementCharacterTokenizer(), rows)

        self.assertEqual(report["overall"]["roundtrip_failures"], 2)
        self.assertEqual(report["overall"]["replacement_characters"], 2)
        self.assertEqual(
            report["evaluation"]["en"]["replacement_characters"], 2
        )
        self.assertEqual(
            report["stratified"]["en|short|dialogue"]["replacement_characters"],
            2,
        )


if __name__ == "__main__":
    unittest.main()
