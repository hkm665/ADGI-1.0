import importlib.util
import tempfile
import unittest
import json
from types import SimpleNamespace
from pathlib import Path
from unittest.mock import patch

import torch
from scripts.evaluate_tokenizer_vocab_sizes import evaluate as evaluate_tokenizer, proportional_sample, read_rows, validate_split_independence

_SCRIPT = Path(__file__).resolve().parents[1] / "build" / "continuous_scratch.py"
_SPEC = importlib.util.spec_from_file_location("adgi_alpha90_continuous_scratch", _SCRIPT)
_MODULE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MODULE)
StatefulRandomSampler = _MODULE.StatefulRandomSampler
save_checkpoint_atomic = _MODULE.save_checkpoint_atomic
sha256_file = _MODULE.sha256_file
select_tokenizer_examples = _MODULE.select_tokenizer_examples
select_training_examples = _MODULE.select_training_examples
load_or_train_tokenizer = _MODULE.load_or_train_tokenizer


class StatefulRandomSamplerTests(unittest.TestCase):
    def test_restored_sampler_yields_exact_unconsumed_suffix(self):
        dataset = list(range(17))
        original = StatefulRandomSampler(dataset, seed=123)
        iterator = iter(original)
        consumed = [next(iterator) for _ in range(6)]
        saved = original.state_dict()
        expected_suffix = list(iterator)

        restored = StatefulRandomSampler(dataset, seed=999)
        restored.load_state_dict(saved)
        self.assertEqual(list(restored), expected_suffix)
        self.assertEqual(len(set(consumed + expected_suffix)), len(dataset))
        self.assertEqual(set(consumed + expected_suffix), set(range(len(dataset))))

    def test_restored_generator_produces_same_next_epoch_permutation(self):
        dataset = list(range(11))
        original = StatefulRandomSampler(dataset, seed=44)
        first_epoch = list(original)
        state = original.state_dict()
        expected_second_epoch = list(original)

        restored = StatefulRandomSampler(dataset, seed=999)
        restored.load_state_dict(state)
        self.assertEqual(list(restored), expected_second_epoch)
        self.assertEqual(set(first_epoch), set(range(len(dataset))))

    def test_sampler_rejects_dataset_mismatch_and_invalid_cursor(self):
        sampler = StatefulRandomSampler(list(range(5)), seed=1)
        state = sampler.state_dict()
        other = StatefulRandomSampler(list(range(6)), seed=1)
        with self.assertRaisesRegex(ValueError, "dataset length"):
            other.load_state_dict(state)

        bad = dict(state)
        bad["cursor"] = 99
        with self.assertRaisesRegex(ValueError, "cursor"):
            sampler.load_state_dict(bad)

    def test_sampler_state_is_independent_copy(self):
        sampler = StatefulRandomSampler(list(range(7)), seed=3)
        state = sampler.state_dict()
        state["permutation"].clear()
        self.assertEqual(len(sampler.permutation), 7)

    def test_atomic_checkpoint_save_replaces_file_with_complete_payload(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "m.pt"
            path.write_bytes(b"old-checkpoint")
            save_checkpoint_atomic({"step": 12, "value": torch.tensor([1, 2])}, path)
            saved = torch.load(path, map_location="cpu", weights_only=False)
            self.assertEqual(saved["step"], 12)
            self.assertEqual(saved["value"].tolist(), [1, 2])
            self.assertFalse([item for item in Path(directory).iterdir() if item.name.endswith(".tmp")])

    def test_failed_atomic_checkpoint_write_preserves_previous_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "m.pt"
            path.write_bytes(b"last-known-good")
            with patch.object(_MODULE.torch, "save", side_effect=OSError("disk full")):
                with self.assertRaisesRegex(OSError, "disk full"):
                    save_checkpoint_atomic({"step": 13}, path)
            self.assertEqual(path.read_bytes(), b"last-known-good")
            self.assertEqual([item for item in Path(directory).iterdir() if item.name.endswith(".tmp")], [])

    def test_data_fingerprint_matches_streamed_file_bytes(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "data.jsonl"
            path.write_bytes(b'{"id":"a"}\n{"id":"b"}\n')
            self.assertEqual(
                sha256_file(path),
                __import__("hashlib").sha256(path.read_bytes()).hexdigest(),
            )



class TokenizerSampleSelectionTests(unittest.TestCase):
    def test_training_cap_is_applied_before_tokenizer_sample_selection(self):
        examples = [SimpleNamespace(language="en", index=i) for i in range(10)]
        capped = select_training_examples(examples, 4)
        self.assertEqual([x.index for x in capped], [0, 1, 2, 3])
        self.assertEqual(select_tokenizer_examples(capped, 3), [examples[0], examples[2], examples[3]])
        self.assertEqual(select_training_examples(examples, 0), examples)
        for invalid in (-1, True):
            with self.subTest(invalid=invalid):
                with self.assertRaises(ValueError):
                    select_training_examples(examples, invalid)

    def test_sample_is_proportional_and_spread_across_source_order(self):
        examples = (
            [SimpleNamespace(language="en", index=i) for i in range(100)]
            + [SimpleNamespace(language="zh", index=100 + i) for i in range(20)]
        )
        selected = select_tokenizer_examples(examples, 12)
        self.assertEqual(len(selected), 12)
        self.assertEqual(sum(x.language == "en" for x in selected), 10)
        self.assertEqual(sum(x.language == "zh" for x in selected), 2)
        en_indices = [x.index for x in selected if x.language == "en"]
        zh_indices = [x.index for x in selected if x.language == "zh"]
        self.assertGreater(en_indices[0], 0)
        self.assertGreater(en_indices[-1], 90)
        self.assertEqual(zh_indices, [105, 115])

    def test_sample_selection_is_deterministic_and_keeps_all_when_under_limit(self):
        examples = (
            [SimpleNamespace(language="en", index=i) for i in range(7)]
            + [SimpleNamespace(language="zh", index=7 + i) for i in range(3)]
        )
        first = select_tokenizer_examples(examples, 6)
        second = select_tokenizer_examples(examples, 6)
        self.assertEqual(
            [(x.language, x.index) for x in first],
            [(x.language, x.index) for x in second],
        )
        self.assertEqual(select_tokenizer_examples(examples, 10), examples)


    def test_tokenizer_is_reused_only_for_matching_training_contract(self):
        examples = [
            SimpleNamespace(language="en", turns=(("user", "hello world"), ("assistant", "hello there"))),
            SimpleNamespace(language="zh", turns=(("user", "你好世界"), ("assistant", "你好"))),
            SimpleNamespace(language="en", turns=(("user", "good morning"), ("assistant", "good morning"))),
            SimpleNamespace(language="zh", turns=(("user", "中文测试"), ("assistant", "中文回答"))),
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "tokenizer.json"
            kwargs = {
                "training_data_sha256": "data-fingerprint-a",
                "max_examples": 4,
                "tokenizer_examples": 4,
                "vocab_size": 264,
            }
            first = load_or_train_tokenizer(examples, path, **kwargs)
            second = load_or_train_tokenizer(examples, path, **kwargs)
            self.assertEqual(first.to_metadata(), second.to_metadata())
            with self.assertRaisesRegex(RuntimeError, "training contract mismatch"):
                load_or_train_tokenizer(
                    examples, path, **{**kwargs, "training_data_sha256": "data-fingerprint-b"}
                )
            with self.assertRaisesRegex(RuntimeError, "training contract mismatch"):
                load_or_train_tokenizer(
                    examples, path, **{**kwargs, "vocab_size": 265}
                )

    def test_legacy_tokenizer_without_training_contract_is_not_silently_reused(self):
        from adgi.native_tokenizer import ByteBPETokenizer
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "tokenizer.json"
            path.write_text(__import__("json").dumps(ByteBPETokenizer().to_metadata()))
            examples = [SimpleNamespace(language="en", turns=(("user", "hi"), ("assistant", "hello")))]
            with self.assertRaisesRegex(RuntimeError, "training contract mismatch"):
                load_or_train_tokenizer(
                    examples, path, training_data_sha256="x", max_examples=1,
                    tokenizer_examples=1, vocab_size=260
                )

    def test_sample_selection_rejects_invalid_limit(self):
        examples = [SimpleNamespace(language="en", index=0)]
        for limit in (0, -1, True):
            with self.subTest(limit=limit):
                with self.assertRaises(ValueError):
                    select_tokenizer_examples(examples, limit)


class TokenizerEvaluationTests(unittest.TestCase):
    def test_heldout_metrics_are_language_separated_and_roundtrip_clean(self):
        from adgi.native_tokenizer import ByteBPETokenizer
        rows = [
            {"language": "en", "texts": ["hello world", "good morning"]},
            {"language": "zh", "texts": ["你好世界", "中文测试"]},
        ]
        tokenizer = ByteBPETokenizer.train(
            ["hello world hello", "你好世界你好", "good morning good"], vocab_size=280
        )
        report = evaluate_tokenizer(tokenizer, rows)
        self.assertEqual(report["overall"]["roundtrip_failures"], 0)
        self.assertGreater(tokenizer.vocab_size, ByteBPETokenizer.BASE_VOCAB_SIZE)
        self.assertIn("en", report["evaluation"])
        self.assertIn("zh", report["evaluation"])
        self.assertGreater(report["evaluation"]["zh"]["tokens_per_utf8_byte"], 0)

    def test_evaluation_reports_language_length_and_domain_slices(self):
        from adgi.native_tokenizer import ByteBPETokenizer
        rows = [
            {"language": "en", "domain": "general", "texts": ["short text", "x" * 200]},
            {"language": "zh", "domain": "technical", "texts": ["你好世界"]},
        ]
        tokenizer = ByteBPETokenizer.train(["short text", "x" * 200, "你好世界"], vocab_size=280)
        report = evaluate_tokenizer(tokenizer, rows)
        self.assertIn("en", report["evaluation"])
        self.assertIn("en|short|general", report["stratified"])
        self.assertIn("en|medium|general", report["stratified"])
        self.assertIn("zh|short|technical", report["stratified"])
        self.assertEqual(report["overall"]["examples"], 2)
        self.assertEqual(report["stratified_overall"]["examples"], 2)
        self.assertEqual(report["overall"]["texts"], report["stratified_overall"]["texts"])

    def test_missing_domain_is_reported_as_unknown(self):
        from adgi.native_tokenizer import ByteBPETokenizer
        tokenizer = ByteBPETokenizer.train(["hello hello"], vocab_size=270)
        report = evaluate_tokenizer(tokenizer, [{"language": "en", "texts": ["hello"]}])
        self.assertIn("en|short|unknown", report["stratified"])

    def test_proportional_sample_is_bounded_and_deterministic(self):
        rows = ([{"language": "en", "texts": [str(i)]} for i in range(9)]
                + [{"language": "zh", "texts": [str(i)]} for i in range(3)])
        first = proportional_sample(rows, 6)
        second = proportional_sample(rows, 6)
        self.assertEqual(first, second)
        self.assertEqual(len(first), 6)
        self.assertEqual(sum(x["language"] == "zh" for x in first), 2)

    def test_jsonl_reader_rejects_invalid_dialogue_shape(self):
        import tempfile
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.jsonl"
            path.write_text('{"language":"en","text":"not turns"}\n', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "turns"):
                read_rows(path)
            valid = Path(directory) / "valid.jsonl"
            valid.write_text(
                json.dumps({
                    "id": "example-1",
                    "tree_id": "tree-1",
                    "language": "en",
                    "turns": [
                        {"role": "user", "content": "Hi"},
                        {"role": "assistant", "content": "Hello"},
                    ],
                }) + "\n",
                encoding="utf-8",
            )
            parsed = read_rows(valid)
            self.assertEqual(parsed[0]["id"], "example-1")
            self.assertEqual(parsed[0]["tree_id"], "tree-1")
            self.assertEqual(parsed[0]["language"], "en")
            self.assertEqual(parsed[0]["texts"], ["Hi", "Hello"])


    def test_train_eval_split_rejects_shared_example_ids(self):
        train = [{"id": "same", "tree_id": "tree-a"}]
        heldout = [{"id": "same", "tree_id": "tree-b"}]
        with self.assertRaisesRegex(ValueError, "example id leakage"):
            validate_split_independence(train, heldout)

    def test_train_eval_split_rejects_shared_conversation_trees(self):
        train = [{"id": "train-1", "tree_id": "shared-tree"}]
        heldout = [{"id": "eval-1", "tree_id": "shared-tree"}]
        with self.assertRaisesRegex(ValueError, "conversation tree leakage"):
            validate_split_independence(train, heldout)

    def test_split_validator_rejects_duplicate_ids_inside_one_split(self):
        train = [
            {"id": "duplicate", "tree_id": "tree-a"},
            {"id": "duplicate", "tree_id": "tree-a"},
        ]
        with self.assertRaisesRegex(ValueError, "duplicate id within train"):
            validate_split_independence(train, [{"id": "eval", "tree_id": "tree-b"}])

    def test_split_validator_allows_distinct_trees_in_independent_splits(self):
        train = [{"id": "train-1", "tree_id": "tree-a"}]
        heldout = [{"id": "eval-1", "tree_id": "tree-b"}]
        validate_split_independence(train, heldout)



if __name__ == "__main__":
    unittest.main()
