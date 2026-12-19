import tempfile
import unittest
from pathlib import Path

from adgi.native_language_provider import NativeTransformerLanguageProvider
from adgi.native_tokenizer import ByteBPETokenizer
from adgi.native_training import save_native_checkpoint
from adgi.native_transformer import NativeTransformerConfig, build_model


class ByteBPETokenizerTests(unittest.TestCase):
    def test_round_trip_chinese_and_json_and_reduces_repeated_text_length(self):
        corpus = [
            "查询员工当前部门",
            "查询员工历史部门",
            "员工当前部门是什么",
            '{"operation_hint":"查询","arguments":{"employee_id":"E-100"}}',
        ] * 4
        tokenizer = ByteBPETokenizer.train(corpus, vocab_size=400)
        text = "查询员工当前部门 E-100"
        encoded = tokenizer.encode(text)
        self.assertEqual(tokenizer.decode(encoded), text)
        byte_length = len(text.encode("utf-8")) + 1
        self.assertLess(len(encoded), byte_length)
        self.assertGreater(tokenizer.vocab_size, 260)

    def test_train_classmethod_returns_new_instance_without_mutating_receiver(self):
        existing = ByteBPETokenizer()
        trained = existing.train(["重复文本重复文本"] * 5, vocab_size=300)
        self.assertIsNot(trained, existing)
        self.assertEqual(existing.merges, [])
        self.assertGreater(len(trained.merges), 0)

    def test_training_is_deterministic_and_metadata_round_trips(self):
        corpus = ["员工部门查询", "员工部门调整", "查询员工部门"] * 3
        first = ByteBPETokenizer.train(corpus, vocab_size=350)
        second = ByteBPETokenizer.train(corpus, vocab_size=350)
        self.assertEqual(first.to_metadata(), second.to_metadata())
        restored = ByteBPETokenizer.from_metadata(first.to_metadata())
        self.assertEqual(
            restored.encode("员工部门查询"),
            first.encode("员工部门查询"),
        )

    def test_rejects_invalid_merge_and_inconsistent_metadata(self):
        with self.assertRaisesRegex(ValueError, "unavailable token"):
            ByteBPETokenizer([[260, 4]])
        tokenizer = ByteBPETokenizer.train(["重复文本重复文本"] * 4, vocab_size=280)
        metadata = tokenizer.to_metadata()
        metadata["vocab_size"] += 1
        with self.assertRaisesRegex(ValueError, "does not match"):
            ByteBPETokenizer.from_metadata(metadata)

    def test_heap_encoder_matches_reference_merge_order(self):
        import random

        rng = random.Random(20261217)
        corpus = [
            "人工智能系统需要理解上下文和因果关系。" * 3,
            "The quick brown fox jumps over the lazy dog." * 2,
            'def f(x): return {"value": x + 1}',
            "空格  保留\\t制表符\\n换行符；数字1234567890。",
        ] * 5
        tokenizer = ByteBPETokenizer.train(corpus, vocab_size=420)

        def reference(text):
            tokens = [byte + 4 for byte in text.encode("utf-8")]
            for rank, (left, right) in enumerate(tokenizer.merges):
                merged = []
                index = 0
                while index < len(tokens):
                    if index + 1 < len(tokens) and tokens[index] == left and tokens[index + 1] == right:
                        merged.append(tokenizer.BASE_VOCAB_SIZE + rank)
                        index += 2
                    else:
                        merged.append(tokens[index])
                        index += 1
                tokens = merged
            return [tokenizer.BOS] + tokens + [tokenizer.EOS]

        cases = corpus + [
            "".join(rng.choice("abc中文{}[] 012") for _ in range(500))
            for _ in range(20)
        ]
        for text in cases:
            self.assertEqual(tokenizer.encode(text, add_eos=True), reference(text))

    def test_checkpoint_loader_restores_matching_bpe_tokenizer(self):
        tokenizer = ByteBPETokenizer.train(
            ["查询员工部门", "查询员工历史部门"] * 4,
            vocab_size=300,
        )
        model = build_model(NativeTransformerConfig(
            vocab_size=tokenizer.vocab_size,
            d_model=32,
            n_layers=1,
            n_heads=4,
            n_kv_heads=2,
            d_ff=64,
            max_seq_len=512,
        ))
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "native-bpe.pt"
            save_native_checkpoint(
                path,
                model,
                training_state={"model_version": "bpe-test-v1"},
                tokenizer_metadata=tokenizer.to_metadata(),
            )
            provider = NativeTransformerLanguageProvider.from_checkpoint(path)
        self.assertIsInstance(provider.tokenizer, ByteBPETokenizer)
        self.assertEqual(provider.tokenizer.vocab_size, model.config.vocab_size)
        self.assertEqual(provider.model_version, "bpe-test-v1")


if __name__ == "__main__":
    unittest.main()
