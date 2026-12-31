import unittest
from types import SimpleNamespace

from adgi.native_language_provider import (
    NativeLanguageProviderError,
    NativeTransformerLanguageProvider,
)
from adgi.native_tokenizer import ByteBPETokenizer


class MinimalModel:
    def __init__(self, vocab_size=260):
        self.config = SimpleNamespace(vocab_size=vocab_size, enable_lcsi=False)

    def generate(self, *args, **kwargs):
        raise NotImplementedError

    def to(self, device):
        return self

    def eval(self):
        return self


class TokenizerWithoutVocabularySize:
    def encode(self, text, *, add_bos=True, add_eos=False):
        return []

    def decode(self, ids, *, errors="replace"):
        return ""


class NativeProviderTokenizerContractTests(unittest.TestCase):
    def test_direct_provider_rejects_model_tokenizer_vocabulary_mismatch(self):
        model = MinimalModel(vocab_size=260)
        tokenizer = ByteBPETokenizer.train(
            ["vocabulary growth vocabulary growth"] * 4
        )
        self.assertGreater(tokenizer.vocab_size, model.config.vocab_size)
        with self.assertRaisesRegex(NativeLanguageProviderError, "does not match"):
            NativeTransformerLanguageProvider(model, tokenizer=tokenizer)

    def test_direct_provider_requires_declared_integer_vocabulary_size(self):
        with self.assertRaisesRegex(
            NativeLanguageProviderError, "declare an integer vocab_size"
        ):
            NativeTransformerLanguageProvider(
                MinimalModel(), tokenizer=TokenizerWithoutVocabularySize()
            )

    def test_direct_provider_accepts_matching_vocabulary(self):
        tokenizer = ByteBPETokenizer()
        provider = NativeTransformerLanguageProvider(
            MinimalModel(vocab_size=tokenizer.vocab_size), tokenizer=tokenizer
        )
        self.assertIs(provider.tokenizer, tokenizer)


if __name__ == "__main__":
    unittest.main()
