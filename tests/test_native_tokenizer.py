from collections import Counter
import random
import tempfile
import unittest
from pathlib import Path

from adgi.native_language_provider import NativeTransformerLanguageProvider
from adgi.native_tokenizer import ByteBPETokenizer
from adgi.native_training import save_native_checkpoint
from adgi.native_transformer import NativeTransformerConfig, build_model



def _reference_bpe_merges(texts, vocab_size, min_frequency=2):
    sequences = [
        [byte + 4 for byte in text.encode("utf-8")]
        for text in texts if text
    ]
    merges = []
    while 260 + len(merges) < vocab_size:
        counts = Counter()
        for sequence in sequences:
            counts.update(zip(sequence, sequence[1:]))
        if not counts:
            break
        pair, frequency = min(
            counts.items(),
            key=lambda item: (-item[1], item[0][0], item[0][1]),
        )
        if frequency < min_frequency:
            break
        merges.append(pair)
        new_id = 259 + len(merges)
        updated = []
        for sequence in sequences:
            merged = []
            index = 0
            while index < len(sequence):
                if index + 1 < len(sequence) and (sequence[index], sequence[index + 1]) == pair:
                    merged.append(new_id)
                    index += 2
                else:
                    merged.append(sequence[index])
                    index += 1
            updated.append(merged)
        sequences = updated
    return merges


def _reference_bpe_encode(text, merges, add_bos=True, add_eos=False):
    tokens = [byte + 4 for byte in text.encode("utf-8")]
    for rank, (left, right) in enumerate(merges):
        new_id = 260 + rank
        merged = []
        index = 0
        while index < len(tokens):
            if index + 1 < len(tokens) and tokens[index] == left and tokens[index + 1] == right:
                merged.append(new_id)
                index += 2
            else:
                merged.append(tokens[index])
                index += 1
        tokens = merged
    if add_bos:
        tokens.insert(0, 1)
    if add_eos:
        tokens.append(2)
    return tokens


class ByteBPETokenizerTests(unittest.TestCase):
    def test_incremental_training_and_encoding_match_reference_bpe(self):
        rng = random.Random(1729)
        alphabet = "abccde中🙂"
        for seed in range(24):
            corpus = [
                "".join(rng.choice(alphabet) for _ in range(rng.randint(1, 48)))
                for _ in range(rng.randint(2, 8))
            ]
            vocab_size = 280 + (seed % 7) * 13
            expected_merges = _reference_bpe_merges(corpus, vocab_size)
            tokenizer = ByteBPETokenizer.train(corpus, vocab_size=vocab_size)
            self.assertEqual(tokenizer.merges, expected_merges)
            prompts = corpus + [
                "aaaaa",
                "abababab",
                "中文中文🙂🙂",
                "new combinations: abc 中🙂",
            ]
            for prompt in prompts:
                self.assertEqual(
                    tokenizer.encode(prompt),
                    _reference_bpe_encode(prompt, expected_merges),
                )
                self.assertEqual(
                    tokenizer.encode(prompt, add_bos=False, add_eos=True),
                    _reference_bpe_encode(
                        prompt, expected_merges, add_bos=False, add_eos=True
                    ),
                )

    def test_incremental_encoder_handles_empty_text_and_special_boundaries(self):
        tokenizer = ByteBPETokenizer.train(["repeated repeated text"] * 4, vocab_size=300)
        self.assertEqual(tokenizer.encode(""), [tokenizer.BOS])
        self.assertEqual(tokenizer.encode("", add_bos=False), [])
        self.assertEqual(
            tokenizer.encode("", add_bos=False, add_eos=True),
            [tokenizer.EOS],
        )
        self.assertEqual(
            tokenizer.decode(tokenizer.encode("中文和English🙂", add_eos=True), errors="strict"),
            "中文和English🙂",
        )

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

    def test_vocabulary_capacity_must_be_explicit(self):
        with self.assertRaises(TypeError):
            ByteBPETokenizer.train(["some text"])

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
