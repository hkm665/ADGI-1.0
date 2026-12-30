import unittest
import tempfile
import json
import math
from pathlib import Path

from adgi.native_pretrain import _build_tokenizer_corpus
from adgi.native_tokenizer import ByteBPETokenizer
from scripts.evaluate_native_pretrain_generation import (
    _bilingual_sample_report,
    _generation_metrics,
    _split_review_artifacts,
    _write_jsonl_rows,
    _select_stratified_documents,
    _utf8_safe_prompt_length,
    _reference_content_tokens,
    _has_minimum_reference_content,
)
from adgi.native_data import TextDocument

try:
    import torch
except ImportError:
    torch = None

from adgi.native_training import (
    NativeTrainingConfig,
    evaluate_native_transformer,
    train_native_transformer,
)
from adgi.native_transformer import NativeTransformerConfig, build_model


class NativePretrainingQualityTests(unittest.TestCase):
    def test_pretraining_cli_defaults_to_twelve_layer_embryo_baseline(self):
        from adgi.native_pretrain import build_parser

        args = build_parser().parse_args(["--data", "corpus.jsonl", "--output", "model.pt"])
        self.assertEqual(args.layers, 12)

    def test_tokenizer_sample_is_deterministic_and_language_stratified(self):
        docs = [
            TextDocument(f"zh-{i}", "中文自然语言样本" * 40, "test")
            for i in range(8)
        ] + [
            TextDocument(f"en-{i}", "English natural language sample " * 40, "test")
            for i in range(8)
        ]
        first = _build_tokenizer_corpus(docs, include_context=False, max_bytes=4096, seed=23)
        second = _build_tokenizer_corpus(docs, include_context=False, max_bytes=4096, seed=23)
        self.assertEqual(first, second)
        counts = {"zh": 0, "en": 0}
        for sample in first:
            if any("\u3400" <= c <= "\u9fff" for c in sample):
                counts["zh"] += len(sample.encode("utf-8"))
            elif any(c.isascii() and c.isalpha() for c in sample):
                counts["en"] += len(sample.encode("utf-8"))
        self.assertGreater(counts["zh"], 0)
        self.assertGreater(counts["en"], 0)
        self.assertLessEqual(sum(counts.values()), 4096)

    @unittest.skipIf(torch is None, "PyTorch optional dependency not installed")
    def test_validation_metrics_are_reported_separately_by_language(self):
        from torch.utils.data import DataLoader
        from adgi.native_data import TokenBlockDataset, collate_token_blocks
        from adgi.native_pretrain import _evaluate_validation_by_language
        from adgi.native_transformer import ByteTokenizer

        documents = [
            TextDocument("zh-a", "中文语言测试样本甲乙丙丁戊己庚辛", "test"),
            TextDocument("zh-b", "另一个中文测试样本甲乙丙丁戊己庚辛", "test"),
            TextDocument("en-a", "English language test sample alpha beta gamma delta", "test"),
            TextDocument("en-b", "Another English test sample alpha beta gamma delta", "test"),
        ]
        tokenizer = ByteTokenizer()
        dataset = TokenBlockDataset(
            documents, tokenizer=tokenizer, max_seq_len=16
        )
        loader = DataLoader(
            dataset, batch_size=2, shuffle=False, collate_fn=collate_token_blocks
        )
        model = build_model(NativeTransformerConfig(
            vocab_size=tokenizer.vocab_size, d_model=32, n_layers=1,
            n_heads=4, n_kv_heads=2, d_ff=64, max_seq_len=16, dropout=0.0,
        ))
        metrics = _evaluate_validation_by_language(
            model, loader, device="cpu"
        )
        self.assertGreater(metrics["zh"]["block_count"], 0)
        self.assertGreater(metrics["en"]["block_count"], 0)
        self.assertGreater(metrics["zh"]["target_token_count"], 0)
        self.assertGreater(metrics["en"]["target_token_count"], 0)
        self.assertTrue(math.isfinite(metrics["zh"]["loss"]))
        self.assertTrue(math.isfinite(metrics["en"]["loss"]))
        self.assertEqual(metrics["mixed"]["block_count"], 0)
        self.assertIsNone(metrics["mixed"]["loss"])
        self.assertEqual(
            sum(item["block_count"] for item in metrics.values()), len(dataset)
        )

    def test_tokenizer_sample_fill_uses_only_unconsumed_bucket_suffixes(self):
        docs = [
            TextDocument("zh-only", "中文", "test"),
            TextDocument("en-a", "abcdefghij", "test"),
            TextDocument("en-b", "klmnopqrst", "test"),
            TextDocument("en-c", "uvwxyzABCD", "test"),
        ]
        samples = _build_tokenizer_corpus(
            docs, include_context=False, max_bytes=36, seed=0
        )
        joined = "".join(samples)
        # The Chinese bucket has only six bytes. Its unused quota may be
        # redistributed, but the original Chinese sample must not be replayed.
        self.assertEqual(joined.count("中文"), 1)
        self.assertEqual(len(joined.encode("utf-8")), 36)

    def test_tokenizer_strict_round_trip_for_mixed_unicode(self):
        samples = [
            "中文自然语言，标点！",
            "English, numbers 123 and punctuation!",
            "中英混合 ADGI-1.0：测试🙂",
            "tabs\\tspaces  and newlines\\n",
        ]
        tokenizer = ByteBPETokenizer.train(samples * 3, vocab_size=400)
        for sample in samples:
            self.assertEqual(tokenizer.decode(tokenizer.encode(sample), errors="strict"), sample)


    def test_reference_content_excludes_terminal_eos_and_enforces_minimum(self):
        from scripts.evaluate_native_pretrain_generation import _reference_content_tokens

        self.assertEqual([10, 11], _reference_content_tokens([10, 11, 2], 2))
        self.assertEqual([], _reference_content_tokens([2], 2))
        self.assertEqual([10, 11], _reference_content_tokens([10, 11], 2))
        self.assertTrue(_has_minimum_reference_content([10, 11, 2], 2, 2))
        self.assertFalse(_has_minimum_reference_content([10, 2], 2, 2))

    def test_heldout_selection_is_reproducible_and_language_stratified(self):
        docs = [
            TextDocument("z1", "中文样本甲乙丙", "test"),
            TextDocument("z2", "中文样本丁戊己", "test"),
            TextDocument("e1", "English sample one", "test"),
            TextDocument("e2", "English sample two", "test"),
        ]
        first = _select_stratified_documents(docs, samples=4, seed=7)
        second = _select_stratified_documents(docs, samples=4, seed=7)
        self.assertEqual([d.document_id for d in first], [d.document_id for d in second])
        self.assertEqual({"zh", "en"}, {
            "zh" if any("\u3400" <= c <= "\u9fff" for c in d.text) else "en"
            for d in first
        })

    def test_heldout_selection_reports_language_shortage_instead_of_overfilling_other_language(self):
        docs = [
            TextDocument(f"z{i}", "中文样本甲乙丙丁", "test")
            for i in range(8)
        ] + [
            TextDocument(f"e{i}", "English sample alpha beta", "test")
            for i in range(2)
        ]
        selected = _select_stratified_documents(docs, samples=8, seed=11)
        zh_count = sum(any(0x3400 <= ord(char) <= 0x9fff for char in doc.text) for doc in selected)
        en_count = len(selected) - zh_count
        self.assertEqual(4, zh_count)
        self.assertEqual(2, en_count)
        self.assertEqual(6, len(selected))  # Do not pad the English shortfall with extra Chinese samples.

    def test_bilingual_sample_report_exposes_per_language_shortfall(self):
        eligible = [
            TextDocument(f"z{i}", "中文样本甲乙丙丁", "test")
            for i in range(8)
        ] + [
            TextDocument(f"e{i}", "English sample alpha beta", "test")
            for i in range(2)
        ]
        selected = _select_stratified_documents(eligible, samples=8, seed=11)
        report = _bilingual_sample_report(eligible, selected, samples=8)
        self.assertEqual({"zh": 4, "en": 4}, report["target_sample_count_by_language"])
        self.assertEqual({"zh": 8, "en": 2}, report["eligible_validation_document_count_by_language"])
        self.assertEqual({"zh": 4, "en": 2}, report["sample_count_by_language"])
        self.assertEqual({"zh": 0, "en": 2}, report["sample_count_shortfall_by_language"])
        self.assertEqual(50, report["minimum_review_samples_per_language"])
        self.assertEqual({"zh": 46, "en": 48}, report["review_minimum_shortfall_by_language"])
        self.assertEqual("INSUFFICIENT_BILINGUAL_SAMPLE_COUNT", report["bilingual_sample_gate"])

    def test_bilingual_sample_gate_requires_fifty_independent_documents_per_language(self):
        eligible = [
            TextDocument(f"z{i:03}", "中文样本甲乙丙丁", "test")
            for i in range(50)
        ] + [
            TextDocument(f"e{i:03}", "English sample alpha beta", "test")
            for i in range(50)
        ]
        selected = _select_stratified_documents(eligible, samples=100, seed=19)
        report = _bilingual_sample_report(eligible, selected, samples=100)
        self.assertEqual({"zh": 50, "en": 50}, report["sample_count_by_language"])
        self.assertEqual({"zh": 0, "en": 0}, report["review_minimum_shortfall_by_language"])
        self.assertEqual("READY_FOR_HUMAN_REVIEW", report["bilingual_sample_gate"])

    def test_generation_prompt_prefix_never_splits_utf8_codepoint(self):
        tokenizer = ByteBPETokenizer()
        tokens = tokenizer.encode("你好世界", add_bos=True, add_eos=True)
        # BOS + the three UTF-8 bytes for the first Chinese character is safe;
        # a two-token prefix would end inside that character and must be shortened.
        safe_length = _utf8_safe_prompt_length(tokenizer, tokens, 4)
        self.assertEqual(safe_length, 4)
        self.assertEqual(tokenizer.decode(tokens[:safe_length], errors="strict"), "你")
        shorter_safe_length = _utf8_safe_prompt_length(tokenizer, tokens, 3)
        self.assertEqual(shorter_safe_length, 1)
        self.assertEqual(tokenizer.decode(tokens[:shorter_safe_length], errors="strict"), "")

    def test_blind_review_artifacts_exclude_reference_and_internal_metadata(self):
        rows = [{
            "sample_id": "opaque-0123456789abcdef",
            "document_id": "private-document-id",
            "language_bucket": "zh",
            "prompt": "这是匿名提示",
            "expected_continuation": "这是密封参考",
            "greedy_continuation": "内部贪心诊断",
            "sampled_continuation": "盲评候选续写",
            "sampling_config": {"temperature": 0.8, "seed": 18},
            "evidence": {
                "checkpoint_sha256": "checkpoint-secret",
                "corpus_fingerprint": "corpus-secret",
                "tokenizer_sha256": "tokenizer-secret",
            },
        }]
        blind, sealed, internal = _split_review_artifacts(rows)
        self.assertEqual(len(blind), 1)
        self.assertEqual(len(sealed), 1)
        self.assertEqual(len(internal), 1)
        self.assertEqual(
            {"sample_id", "language_bucket", "prompt", "continuation"},
            set(blind[0]),
        )
        self.assertEqual("盲评候选续写", blind[0]["continuation"])
        self.assertNotIn("expected_continuation", blind[0])
        self.assertNotIn("document_id", blind[0])
        self.assertNotIn("sampling_config", blind[0])
        self.assertNotIn("evidence", blind[0])
        self.assertEqual(
            {"sample_id", "reference_continuation"}, set(sealed[0])
        )
        self.assertEqual(blind[0]["sample_id"], sealed[0]["sample_id"])
        self.assertEqual("这是密封参考", sealed[0]["reference_continuation"])
        self.assertEqual("private-document-id", internal[0]["document_id"])

    def test_blind_and_sealed_jsonl_files_round_trip_without_cross_leakage(self):
        rows = [{
            "sample_id": "opaque-0123456789abcdef",
            "document_id": "internal-doc",
            "language_bucket": "en",
            "prompt": "A blind prompt",
            "expected_continuation": "sealed answer",
            "greedy_continuation": "internal greedy",
            "sampled_continuation": "blind candidate",
            "evidence": {"checkpoint_sha256": "private"},
        }]
        blind, sealed, _ = _split_review_artifacts(rows)
        with tempfile.TemporaryDirectory() as directory:
            blind_path = Path(directory) / "blind.jsonl"
            sealed_path = Path(directory) / "sealed.jsonl"
            _write_jsonl_rows(blind_path, blind)
            _write_jsonl_rows(sealed_path, sealed)
            blind_text = blind_path.read_text(encoding="utf-8")
            sealed_text = sealed_path.read_text(encoding="utf-8")
            self.assertNotIn("sealed answer", blind_text)
            self.assertNotIn("internal-doc", blind_text)
            self.assertNotIn("checkpoint_sha256", blind_text)
            self.assertNotIn("blind candidate", sealed_text)
            self.assertEqual(
                {"sample_id", "language_bucket", "prompt", "continuation"},
                set(json.loads(blind_text.splitlines()[0])),
            )
            self.assertEqual(
                {"sample_id", "reference_continuation"},
                set(json.loads(sealed_text.splitlines()[0])),
            )
            self.assertEqual(
                json.loads(blind_text.splitlines()[0])["sample_id"],
                json.loads(sealed_text.splitlines()[0])["sample_id"],
            )

    def test_generation_metrics_detect_repeated_ngrams(self):
        metrics = _generation_metrics([1, 2, 3, 1, 2, 3, 1, 2, 3])
        self.assertGreater(metrics["repeated_ngram_ratio"], 0.0)
        self.assertLess(metrics["unique_token_ratio"], 1.0)

    @unittest.skipIf(torch is None, "PyTorch optional dependency not installed")
    def test_weighted_evaluation_reports_exact_valid_target_count(self):
        model = build_model(NativeTransformerConfig(
            vocab_size=260, d_model=32, n_layers=1, n_heads=4,
            n_kv_heads=2, d_ff=64, max_seq_len=16, dropout=0.0,
        ))
        batches = [
            {
                "input_ids": torch.tensor([[1, 10, 11, 0]]),
                "labels": torch.tensor([[1, 10, 11, -100]]),
                "attention_mask": torch.tensor([[1, 1, 1, 0]]),
            },
            {
                "input_ids": torch.tensor([[1, 12, 13, 14, 15, 16]]),
                "labels": torch.tensor([[1, 12, 13, 14, 15, 16]]),
                "attention_mask": torch.ones((1, 6), dtype=torch.long),
            },
        ]
        result = evaluate_native_transformer(model, batches)
        self.assertEqual(result["target_token_count"], 7)
        self.assertEqual(result["batch_count"], 2)
        self.assertGreaterEqual(result["loss"], 0.0)

    @unittest.skipIf(torch is None, "PyTorch optional dependency not installed")
    def test_training_step_reads_target_count_before_backward_and_updates_parameters(self):
        model = build_model(NativeTransformerConfig(
            vocab_size=260, d_model=32, n_layers=1, n_heads=4,
            n_kv_heads=2, d_ff=64, max_seq_len=16, dropout=0.0,
        ))
        batches = [{
            "input_ids": torch.tensor([[1, 10, 11, 12]]),
            "labels": torch.tensor([[1, 10, 11, 12]]),
            "attention_mask": torch.ones((1, 4), dtype=torch.long),
        }]
        before = {
            name: parameter.detach().clone()
            for name, parameter in model.named_parameters()
        }
        result = train_native_transformer(
            model,
            batches,
            config=NativeTrainingConfig(
                epochs=1, learning_rate=1e-3, warmup_steps=2,
                gradient_accumulation_steps=1, seed=19,
            ),
        )
        self.assertEqual(result["global_step"], 1)
        self.assertEqual(result["completed_epochs"], 1)
        self.assertEqual(result["history"][0]["target_token_count"], 3)
        self.assertEqual(result["history"][0]["learning_rate_history"], [0.0005])
        self.assertTrue(any(
            not torch.equal(before[name], parameter.detach())
            for name, parameter in model.named_parameters()
        ))

    @unittest.skipIf(torch is None, "PyTorch optional dependency not installed")
    def test_nonfinite_gradient_aborts_before_optimizer_update(self):
        model = build_model(NativeTransformerConfig(
            vocab_size=260, d_model=32, n_layers=1, n_heads=4,
            n_kv_heads=2, d_ff=64, max_seq_len=16, dropout=0.0,
        ))
        before = {
            name: parameter.detach().clone()
            for name, parameter in model.named_parameters()
        }
        parameter = next(model.parameters())
        hook = parameter.register_hook(
            lambda gradient: torch.full_like(gradient, float("nan"))
        )
        batch = {
            "input_ids": torch.tensor([[1, 10, 11, 12]]),
            "labels": torch.tensor([[1, 10, 11, 12]]),
            "attention_mask": torch.ones((1, 4), dtype=torch.long),
        }
        try:
            with self.assertRaisesRegex(RuntimeError, "non-finite"):
                train_native_transformer(
                    model, [batch],
                    config=NativeTrainingConfig(
                        epochs=1, learning_rate=1e-3, seed=29,
                    ),
                )
        finally:
            hook.remove()
        for name, value in model.named_parameters():
            self.assertTrue(torch.equal(before[name], value.detach()), name)

    @unittest.skipIf(torch is None, "PyTorch optional dependency not installed")
    def test_resume_rejects_changed_optimizer_schedule(self):
        model = build_model(NativeTransformerConfig(
            vocab_size=260, d_model=32, n_layers=1, n_heads=4,
            n_kv_heads=2, d_ff=64, max_seq_len=16, dropout=0.0,
        ))
        batch = {
            "input_ids": torch.tensor([[1, 10, 11, 12]]),
            "labels": torch.tensor([[1, 10, 11, 12]]),
            "attention_mask": torch.ones((1, 4), dtype=torch.long),
        }
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "warmup.pt"
            train_native_transformer(
                model, [batch],
                config=NativeTrainingConfig(
                    epochs=1, learning_rate=1e-3, warmup_steps=4, seed=23,
                ),
                checkpoint_path=checkpoint,
            )
            resumed = build_model(NativeTransformerConfig(
                vocab_size=260, d_model=32, n_layers=1, n_heads=4,
                n_kv_heads=2, d_ff=64, max_seq_len=16, dropout=0.0,
            ))
            with self.assertRaisesRegex(ValueError, "learning_rate"):
                train_native_transformer(
                    resumed, [batch],
                    config=NativeTrainingConfig(
                        epochs=1, learning_rate=2e-3, warmup_steps=4, seed=23,
                    ),
                    resume_from=checkpoint,
                )

    @unittest.skipIf(torch is None, "PyTorch optional dependency not installed")
    def test_sampling_generation_is_seed_reproducible_and_greedy_compatible(self):
        model = build_model(NativeTransformerConfig(
            vocab_size=260, d_model=32, n_layers=1, n_heads=4,
            n_kv_heads=2, d_ff=64, max_seq_len=16, dropout=0.0,
        ))
        prompt = torch.tensor([[1, 10, 11]])
        greedy_a = model.generate(prompt, max_new_tokens=3)
        greedy_b = model.generate(prompt, max_new_tokens=3, temperature=0.0)
        self.assertTrue(torch.equal(greedy_a, greedy_b))
        torch.manual_seed(99)
        sampled_a = model.generate(
            prompt, max_new_tokens=3, temperature=0.8, top_k=10, top_p=0.9
        )
        torch.manual_seed(99)
        sampled_b = model.generate(
            prompt, max_new_tokens=3, temperature=0.8, top_k=10, top_p=0.9
        )
        self.assertTrue(torch.equal(sampled_a, sampled_b))
        with self.assertRaisesRegex(ValueError, "temperature"):
            model.generate(prompt, max_new_tokens=1, temperature=-1)


if __name__ == "__main__":
    unittest.main()
