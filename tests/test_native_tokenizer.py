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

    def test_duplicate_document_aggregation_preserves_exact_bpe_merges(self):
        documents = ["重复文本重复文本", "中文 English mixed", "another repeated phrase"]
        expanded = documents * 7
        compact = ByteBPETokenizer.train(documents, vocab_size=420)
        weighted = ByteBPETokenizer.train(expanded, vocab_size=420)
        self.assertEqual(compact.to_metadata(), weighted.to_metadata())

    def test_heap_encoder_matches_rank_order_reference_for_mixed_text(self):
        corpus = [
            "中文分词测试", "English byte pair encoding",
            "中英混合 English 中文", "🙂emoji and symbols !?"
        ] * 5
        tokenizer = ByteBPETokenizer.train(corpus, vocab_size=420)
        samples = corpus + ["", "未见过的文字", "unseen words and 中文🙂", "aaaabbbbcccc"]
        for text in samples:
            reference = [byte + 4 for byte in text.encode("utf-8")]
            for rank, (left, right) in enumerate(tokenizer.merges):
                merged = []
                index = 0
                while index < len(reference):
                    if (index + 1 < len(reference)
                            and reference[index] == left
                            and reference[index + 1] == right):
                        merged.append(tokenizer.BASE_VOCAB_SIZE + rank)
                        index += 2
                    else:
                        merged.append(reference[index])
                        index += 1
                reference = merged
            self.assertEqual(tokenizer.encode(text, add_bos=False), reference)
            self.assertEqual(tokenizer.decode(reference), text)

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

    def test_tokenizer_rejects_non_integer_and_ambiguous_inputs(self):
        tokenizer = ByteBPETokenizer.train(["short text"] * 3, vocab_size=270)
        with self.assertRaises(TypeError):
            ByteBPETokenizer.train(["text"], vocab_size=260.5)
        with self.assertRaises(TypeError):
            ByteBPETokenizer.train(["text"], min_frequency=True)
        with self.assertRaises(TypeError):
            ByteBPETokenizer.train("not a document iterable")
        with self.assertRaises(TypeError):
            tokenizer.encode("text", add_bos=1)
        with self.assertRaises(TypeError):
            tokenizer.decode([4.5])
        with self.assertRaises(TypeError):
            tokenizer.decode([True])
        with self.assertRaises(ValueError):
            ByteBPETokenizer([[4, 5], [4, 5]])
        metadata = tokenizer.to_metadata()
        metadata["vocab_size"] = float(metadata["vocab_size"])
        with self.assertRaises(TypeError):
            ByteBPETokenizer.from_metadata(metadata)

    def test_rejects_invalid_merge_and_inconsistent_metadata(self):
        with self.assertRaisesRegex(ValueError, "unavailable token"):
            ByteBPETokenizer([[260, 4]])
        tokenizer = ByteBPETokenizer.train(["重复文本重复文本"] * 4, vocab_size=280)
        metadata = tokenizer.to_metadata()
        metadata["vocab_size"] += 1
        with self.assertRaisesRegex(ValueError, "does not match"):
            ByteBPETokenizer.from_metadata(metadata)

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
