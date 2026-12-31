import json
import unittest
from unittest.mock import patch
from types import SimpleNamespace

import torch

from adgi.native_language_provider import (
    NativeLanguageProviderError,
    NativeTransformerLanguageProvider,
)
from adgi.language_provider import LanguageRequest, invoke_language_provider
from adgi.native_tokenizer import ByteBPETokenizer
from adgi.native_transformer import ByteTokenizer


class MinimalModel:
    def __init__(self, vocab_size=260):
        self.config = SimpleNamespace(vocab_size=vocab_size, enable_lcsi=False, max_seq_len=8192)

    def generate(self, input_ids, *, max_new_tokens, eos_token_id):
        target = json.dumps(
            {"operation_hint": "test", "arguments": {}},
            ensure_ascii=False,
            separators=(",", ":"),
        )
        suffix = torch.tensor(
            [ByteTokenizer().encode(target, add_bos=False) + [eos_token_id]],
            dtype=torch.long,
            device=input_ids.device,
        )
        return torch.cat((input_ids, suffix), dim=1)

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

    def test_byte_tokenizer_fingerprint_is_stable_and_manifest_is_in_inference_record(self):
        first = NativeTransformerLanguageProvider(MinimalModel())
        second = NativeTransformerLanguageProvider(MinimalModel())
        self.assertEqual(first.tokenizer_fingerprint, second.tokenizer_fingerprint)
        self.assertEqual(len(first.tokenizer_fingerprint), 64)
        response = first.generate_intent_draft(LanguageRequest(
            request_id="manifest-record",
            text="test",
            context={},
            max_tokens=32,
        ))
        self.assertEqual(
            response.raw_response["checkpoint_manifest"],
            first.checkpoint_manifest,
        )
        self.assertEqual(
            response.raw_response["checkpoint_manifest"]["tokenizer_fingerprint"],
            first.tokenizer_fingerprint,
        )
        with patch("adgi.language_provider.validate_intent_draft", return_value=response.intent_draft):
            audited = invoke_language_provider(first, LanguageRequest(
                request_id="manifest-audit-record",
                text="test",
                context={},
                max_tokens=32,
            ))
        self.assertEqual(audited["status"], "drafted")
        self.assertEqual(
            audited["audit"]["response_body"]["raw_response"]["checkpoint_manifest"],
            first.checkpoint_manifest,
        )


if __name__ == "__main__":
    unittest.main()
