import unittest
import tempfile
from pathlib import Path

from adgi.native_pretrain import (
    _build_tokenizer_corpus,
    _language_bucket,
    build_parser as build_pretrain_parser,
)
from adgi.native_tokenizer import ByteBPETokenizer
from scripts.evaluate_native_pretrain_generation import (
    _decode_with_utf8_status,
    _generation_metrics,
    _normalize_generated_tokens,
    _termination_summary,
    _generation_output_gate_failures,
    _generation_language_bucket,
    _generation_context_kwargs,
    _context_contains_expected_continuation,
    _heldout_generation_prefixes,
    _reference_terminates_within_horizon,
    _invalid_special_token_ids,
    _select_stratified_documents,
    _tokenizer_from_metadata,
    _utf8_safe_prompt_prefix,
    _utf8_safe_token_prefix,
    _validate_checkpoint_corpus_manifest,
    _validate_checkpoint_context_manifest,
    _validate_prompt_window,
    build_parser as build_generation_parser,
)
from adgi.native_data import (
    CORPUS_FINGERPRINT_SCHEMA,
    TEXT_SPLIT_ALGORITHM,
    TextDocument,
    corpus_fingerprint,
    document_ids_fingerprint,
    ordered_document_ids_fingerprint,
    split_text_documents,
)

try:
    import torch
except ImportError:
    torch = None

from adgi.native_training import (
    NativeTrainingConfig,
    evaluate_native_transformer,
    train_native_transformer,
)
from adgi.native_transformer import ByteTokenizer, NativeTransformerConfig, build_model


class NativePretrainingQualityTests(unittest.TestCase):
    def test_checkpoint_context_manifest_matches_corpus_and_rejects_corruption(self):
        from adgi.cognitive_context import CognitiveContextItem

        documents = [
            TextDocument(
                "with-context", "held-out text", "fixture",
                context=(CognitiveContextItem("memory", "fact", "memory:1", "verified"),),
            ),
            TextDocument("without-context", "other held-out text", "fixture"),
        ]
        manifest = {
            "cognitive_context_enabled": True,
            "max_context_tokens": 128,
            "context_document_count": 1,
            "context_item_count": 1,
            "context_channels": ["memory"],
        }
        self.assertEqual(
            _validate_checkpoint_context_manifest(manifest, documents), (True, 128)
        )
        for field, value, message in (
            ("cognitive_context_enabled", "false", "must be a boolean"),
            ("max_context_tokens", True, "non-negative integer"),
            ("context_item_count", 0, "does not match"),
            ("context_channels", [], "do not match"),
        ):
            corrupted = dict(manifest)
            corrupted[field] = value
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, message):
                _validate_checkpoint_context_manifest(corrupted, documents)

    def test_checkpoint_without_context_requires_explicit_zero_budget_and_counts(self):
        documents = [TextDocument("plain", "plain held-out text", "fixture")]
        manifest = {
            "cognitive_context_enabled": False,
            "max_context_tokens": 0,
            "context_document_count": 0,
            "context_item_count": 0,
            "context_channels": [],
        }
        self.assertEqual(
            _validate_checkpoint_context_manifest(manifest, documents), (False, 0)
        )
        corrupted = dict(manifest, max_context_tokens=64)
        with self.assertRaisesRegex(ValueError, "zero context token budget"):
            _validate_checkpoint_context_manifest(corrupted, documents)

    def test_generation_evaluator_excludes_context_that_contains_heldout_target(self):
        from adgi.cognitive_context import CognitiveContextItem

        tokenizer = ByteTokenizer()
        target = "the complete held out answer has enough words to exceed the minimum continuation threshold"
        document = TextDocument(
            "leaky-validation", "Question: what happened? " + target, "fixture",
            context=(CognitiveContextItem("evidence", target, "evidence:answer", "verified"),),
        )
        _, expected = _heldout_generation_prefixes(
            document, tokenizer, prompt_tokens=8, max_new_tokens=64,
            min_expected_continuation_tokens=16,
        )
        # This predicate always inspects the all-context superset, independent
        # of the generation arm; every ablation therefore shares this exclusion.
        self.assertTrue(_context_contains_expected_continuation(
            document, tokenizer, expected, max_context_tokens=256,
        ))
        self.assertNotIn(
            "mode", __import__("inspect").signature(
                _context_contains_expected_continuation
            ).parameters,
        )

    def test_generation_evaluator_does_not_flag_unrelated_context(self):
        from adgi.cognitive_context import CognitiveContextItem

        tokenizer = ByteTokenizer()
        target = "the complete held out answer has enough words to exceed the minimum continuation threshold"
        document = TextDocument(
            "clean-validation", "Question: what happened? " + target, "fixture",
            context=(CognitiveContextItem("evidence", "unrelated background facts", "evidence:1", "verified"),),
        )
        _, expected = _heldout_generation_prefixes(
            document, tokenizer, prompt_tokens=8, max_new_tokens=64,
            min_expected_continuation_tokens=16,
        )
        self.assertFalse(_context_contains_expected_continuation(
            document, tokenizer, expected, max_context_tokens=256,
        ))

    def test_generation_context_modes_match_training_encoding_and_filter_verified(self):
        from adgi.cognitive_context import CognitiveContextItem

        tokenizer = ByteTokenizer()
        document = TextDocument(
            "heldout", "English held-out continuation", "fixture",
            context=(
                CognitiveContextItem("memory", "verified fact", "memory:verified", "verified"),
                CognitiveContextItem("evidence", "candidate claim", "evidence:candidate", "candidate"),
            ),
        )
        none = _generation_context_kwargs(document, tokenizer, max_context_tokens=256, mode="none")
        verified = _generation_context_kwargs(document, tokenizer, max_context_tokens=256, mode="verified")
        all_items = _generation_context_kwargs(document, tokenizer, max_context_tokens=256, mode="all")
        self.assertEqual(none, {})
        self.assertIn("context_input_ids", verified)
        self.assertIn("context_type_ids", verified)
        self.assertIn("context_attention_mask", verified)
        verified_text = tokenizer.decode(verified["context_input_ids"][0].tolist())
        all_text = tokenizer.decode(all_items["context_input_ids"][0].tolist())
        self.assertIn("verified fact", verified_text)
        self.assertNotIn("candidate claim", verified_text)
        self.assertIn("candidate claim", all_text)
        self.assertEqual(verified["context_input_ids"].shape, verified["context_type_ids"].shape)
        self.assertEqual(verified["context_input_ids"].shape, verified["context_attention_mask"].shape)

    def test_context_conditioned_generation_reaches_native_model(self):
        if torch is None:
            self.skipTest("PyTorch optional dependency is not installed")
        from adgi.cognitive_context import CognitiveContextItem

        tokenizer = ByteTokenizer()
        document = TextDocument(
            "generation-context", "held-out continuation", "fixture",
            context=(CognitiveContextItem("memory", "known fact", "memory:1", "verified"),),
        )
        kwargs = _generation_context_kwargs(
            document, tokenizer, max_context_tokens=128, mode="verified",
        )
        self.assertIn("context_input_ids", kwargs)
        model = build_model(NativeTransformerConfig(
            vocab_size=tokenizer.vocab_size, d_model=32, n_layers=2,
            n_heads=4, n_kv_heads=2, d_ff=64, max_seq_len=160, dropout=0.0,
        )).eval()
        prompt = torch.tensor([tokenizer.encode("hello", add_bos=True)], dtype=torch.long)
        generated = model.generate(prompt, max_new_tokens=2, **kwargs)
        self.assertEqual(generated.shape, (1, prompt.shape[1] + 2))
        self.assertTrue(torch.equal(generated[:, :prompt.shape[1]], prompt))

    def test_generation_context_budget_does_not_cut_typed_records(self):
        from adgi.cognitive_context import CognitiveContextItem

        tokenizer = ByteTokenizer()
        document = TextDocument(
            "heldout", "text", "fixture",
            context=(CognitiveContextItem("task", "a long record", "task:1", "verified"),),
        )
        full = _generation_context_kwargs(document, tokenizer, max_context_tokens=256, mode="all")
        too_small = _generation_context_kwargs(document, tokenizer, max_context_tokens=2, mode="all")
        self.assertIn("context_input_ids", full)
        self.assertEqual(too_small, {})

    def test_generation_evaluator_restores_bpe_and_legacy_byte_tokenizers(self):
        bpe = ByteBPETokenizer.train(["hello 中文"], vocab_size=264)
        restored_bpe = _tokenizer_from_metadata(bpe.to_metadata())
        self.assertEqual(restored_bpe.to_metadata(), bpe.to_metadata())

        legacy = _tokenizer_from_metadata({"kind": "byte-utf8-v1"})
        self.assertIsInstance(legacy, ByteTokenizer)
        self.assertEqual(legacy.decode(legacy.encode("hello 中文")), "hello 中文")

        with self.assertRaisesRegex(ValueError, "unsupported tokenizer metadata"):
            _tokenizer_from_metadata({"kind": "unknown"})

    def test_native_pretraining_defaults_to_corpus_native_sampling(self):
        parser = build_pretrain_parser()
        self.assertEqual(parser.get_default("language_sampling"), "none")
        default_args = parser.parse_args(["--data", "corpus", "--output", "checkpoint.pt"])
        self.assertEqual(default_args.language_sampling, "none")
        balanced_args = parser.parse_args([
            "--data", "corpus", "--output", "checkpoint.pt",
            "--language-sampling", "token_balanced",
        ])
        self.assertEqual(balanced_args.language_sampling, "token_balanced")

    def test_native_pretraining_default_depth_is_twelve_layers(self):
        self.assertEqual(build_pretrain_parser().get_default("layers"), 12)

    def test_generation_evaluator_exposes_validation_and_language_gates(self):
        args = build_generation_parser().parse_args([
            "--checkpoint", "checkpoint.pt",
            "--data", "corpus",
            "--output", "generation.jsonl",
            "--validation-fraction", "0.2",
            "--min-samples-per-language", "3",
            "--min-expected-continuation-tokens", "24",
        ])
        self.assertEqual(args.validation_fraction, 0.2)
        self.assertEqual(args.min_samples_per_language, 3)
        self.assertEqual(args.min_expected_continuation_tokens, 24)

    def test_generation_evaluator_rejects_corpus_and_split_mismatch(self):
        documents = [
            TextDocument("zh-1", "中文验证样本", "fixture"),
            TextDocument("en-1", "English validation sample", "fixture"),
        ]
        train, validation = split_text_documents(
            documents, validation_fraction=0.1, seed=17
        )
        manifest = {
            "schema": "adgi-text-corpus-manifest-v2",
            "corpus_fingerprint_schema": CORPUS_FINGERPRINT_SCHEMA,
            "corpus_fingerprint": corpus_fingerprint(documents),
            "split_algorithm": TEXT_SPLIT_ALGORITHM,
            "train_document_ids_sha256": document_ids_fingerprint(train),
            "validation_document_ids_sha256": document_ids_fingerprint(validation),
            "train_document_order_sha256": ordered_document_ids_fingerprint(train),
            "validation_document_order_sha256": ordered_document_ids_fingerprint(validation),
            "seed": 17,
            "validation_fraction": 0.1,
        }
        self.assertEqual(
            _validate_checkpoint_corpus_manifest(
                manifest, documents, train, validation,
                seed=17, validation_fraction=0.1,
            ),
            manifest["corpus_fingerprint"],
        )
        with self.assertRaisesRegex(ValueError, "fingerprint does not match"):
            _validate_checkpoint_corpus_manifest(
                manifest, documents + [TextDocument("extra", "extra", "fixture")],
                train, validation, seed=17, validation_fraction=0.1,
            )
        with self.assertRaisesRegex(ValueError, "seed does not match"):
            _validate_checkpoint_corpus_manifest(
                manifest, documents, train, validation,
                seed=18, validation_fraction=0.1,
            )
        with self.assertRaisesRegex(ValueError, "fraction does not match"):
            _validate_checkpoint_corpus_manifest(
                manifest, documents, train, validation,
                seed=17, validation_fraction=0.2,
            )
        with self.assertRaisesRegex(ValueError, "train split membership"):
            _validate_checkpoint_corpus_manifest(
                manifest, documents, validation, train,
                seed=17, validation_fraction=0.1,
            )

    def test_generation_evaluator_rejects_document_order_mismatch(self):
        documents = [
            TextDocument(f"doc-{index}", f"unique heldout document {index}", "fixture")
            for index in range(8)
        ]
        train, validation = split_text_documents(
            documents, validation_fraction=0.25, seed=29,
        )
        manifest = {
            "schema": "adgi-text-corpus-manifest-v2",
            "corpus_fingerprint_schema": CORPUS_FINGERPRINT_SCHEMA,
            "corpus_fingerprint": corpus_fingerprint(documents),
            "split_algorithm": TEXT_SPLIT_ALGORITHM,
            "train_document_ids_sha256": document_ids_fingerprint(train),
            "validation_document_ids_sha256": document_ids_fingerprint(validation),
            "train_document_order_sha256": ordered_document_ids_fingerprint(train),
            "validation_document_order_sha256": ordered_document_ids_fingerprint(validation),
            "seed": 29,
            "validation_fraction": 0.25,
        }
        reordered = list(reversed(documents))
        reordered_train, reordered_validation = split_text_documents(
            reordered, validation_fraction=0.25, seed=29,
        )
        with self.assertRaisesRegex(ValueError, "document order does not match"):
            _validate_checkpoint_corpus_manifest(
                manifest, reordered, reordered_train, reordered_validation,
                seed=29, validation_fraction=0.25,
            )

    def test_generation_evaluator_rejects_prompts_larger_than_model_window(self):
        _validate_prompt_window(128, 128)
        with self.assertRaisesRegex(ValueError, "must not be silently truncated"):
            _validate_prompt_window(129, 128)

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

    def test_tokenizer_sampling_uses_supplementary_cjk_language_classifier(self):
        supplementary = "".join(chr(value) for value in (0x2EBF0, 0x30000, 0x31350))
        self.assertEqual(_language_bucket(supplementary), "zh")
        self.assertEqual(_language_bucket("English words"), "en")
        self.assertEqual(_language_bucket("🙂 123"), "other")

    def test_tokenizer_sample_rejects_invalid_budget_seed_and_context_flag(self):
        documents = [TextDocument("sample", "中文 English", "fixture")]
        for bad_budget in (True, 12.5):
            with self.assertRaises(TypeError):
                _build_tokenizer_corpus(documents, include_context=False, max_bytes=bad_budget)
        with self.assertRaises(TypeError):
            _build_tokenizer_corpus(documents, include_context=False, max_bytes=12, seed=True)
        with self.assertRaises(TypeError):
            _build_tokenizer_corpus(documents, include_context="false", max_bytes=12)

    def test_tokenizer_fill_continues_after_consumed_prefix_without_duplicates(self):
        chinese = "".join(chr(0x4E00 + index) for index in range(100))
        english = "abc"
        docs = [
            TextDocument("zh", chinese, "test"),
            TextDocument("en", english, "test"),
        ]
        samples = _build_tokenizer_corpus(
            docs, include_context=False, max_bytes=100, seed=1
        )
        zh_parts = [
            sample for sample in samples
            if any(chr(0x3400) <= char <= chr(0x9fff) for char in sample)
        ]
        en_parts = [
            sample for sample in samples
            if any(char.isascii() and char.isalpha() for char in sample)
        ]
        self.assertEqual("".join(zh_parts), chinese[:32])
        self.assertEqual("".join(en_parts), english)
        self.assertEqual(
            sum(len(sample.encode("utf-8")) for sample in samples), 99
        )

    def test_tokenizer_never_emits_invalid_utf8_when_budget_hits_multibyte_boundary(self):
        docs = [TextDocument("zh", "汉字语言" * 20, "test")]
        samples = _build_tokenizer_corpus(
            docs, include_context=False, max_bytes=8, seed=2
        )
        for sample in samples:
            sample.encode("utf-8", errors="strict")
        self.assertLessEqual(
            sum(len(sample.encode("utf-8")) for sample in samples), 8
        )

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

    def test_generation_prompt_is_backed_off_to_a_valid_utf8_boundary(self):
        tokenizer = ByteBPETokenizer()
        tokens = tokenizer.encode("a中b", add_bos=True)
        prompt = _utf8_safe_prompt_prefix(tokenizer, tokens, 3)
        self.assertEqual(tokenizer.decode(prompt, errors="strict"), "a")
        self.assertEqual(len(prompt), 2)
        complete_character_prompt = _utf8_safe_prompt_prefix(tokenizer, tokens, 5)
        self.assertEqual(tokenizer.decode(complete_character_prompt, errors="strict"), "a中")

    def test_heldout_reference_continuation_ends_on_utf8_boundary(self):
        tokenizer = ByteBPETokenizer()
        continuation = tokenizer.encode("a中b", add_bos=False)
        truncated = _utf8_safe_token_prefix(tokenizer, continuation, 2)
        self.assertEqual(tokenizer.decode(truncated, errors="strict"), "a")
        self.assertEqual(len(truncated), 1)

    def test_reference_eos_is_only_expected_when_document_ends_inside_horizon(self):
        tokenizer = ByteBPETokenizer()
        short_document = TextDocument("short-terminal", "A short held-out answer.", "test")
        long_document = TextDocument("long-nonterminal", "A long answer. " * 100, "test")
        self.assertTrue(_reference_terminates_within_horizon(
            short_document, tokenizer, prompt_tokens=2, max_new_tokens=64,
        ))
        self.assertFalse(_reference_terminates_within_horizon(
            long_document, tokenizer, prompt_tokens=2, max_new_tokens=64,
        ))

    def test_heldout_sample_is_rejected_when_utf8_safe_reference_is_too_short(self):
        tokenizer = ByteBPETokenizer()
        document = TextDocument("short-safe-target", "a中", "test")
        # The raw target has enough tokens, but a one-token cap ends inside
        # the first UTF-8 character and therefore provides no usable reference.
        prefixes = _heldout_generation_prefixes(
            document, tokenizer, prompt_tokens=2, max_new_tokens=1,
            min_expected_continuation_tokens=1,
        )
        self.assertIsNone(prefixes)
        self.assertEqual(
            _utf8_safe_token_prefix(tokenizer, [4 + 0xE4], 1),
            [],
        )

    def test_generation_language_uses_actual_continuation_not_whole_mixed_document(self):
        tokenizer = ByteBPETokenizer()
        opening = "English opening sentence. " * 8
        continuation = "中文目标续写内容" * 8
        document = TextDocument("mixed-language", opening + continuation, "test")
        prompt_tokens = len(tokenizer.encode(opening, add_bos=True))
        # The whole document is English-dominant, while the held-out target span is Chinese.
        self.assertEqual(
            _generation_language_bucket(
                document, tokenizer, prompt_tokens=prompt_tokens, max_new_tokens=48,
            ),
            "zh",
        )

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

    def test_heldout_selection_reserves_bilingual_minimum_before_other(self):
        docs = [
            TextDocument("z1", "中文样本甲", "test"),
            TextDocument("z2", "中文样本乙", "test"),
            TextDocument("e1", "English sample one", "test"),
            TextDocument("e2", "English sample two", "test"),
            TextDocument("o1", "Русский текст", "test"),
            TextDocument("o2", "العربية", "test"),
        ]
        languages = {
            "z1": "zh", "z2": "zh", "e1": "en", "e2": "en",
            "o1": "other", "o2": "other",
        }
        selected = _select_stratified_documents(
            docs, samples=4, seed=7, language_by_document_id=languages,
            min_per_language=2,
        )
        counts = {
            language: sum(languages[item.document_id] == language for item in selected)
            for language in ("zh", "en", "other")
        }
        self.assertEqual(counts, {"zh": 2, "en": 2, "other": 0})

        expanded = _select_stratified_documents(
            docs, samples=6, seed=7, language_by_document_id=languages,
            min_per_language=2,
        )
        expanded_counts = {
            language: sum(languages[item.document_id] == language for item in expanded)
            for language in ("zh", "en", "other")
        }
        self.assertEqual(expanded_counts, {"zh": 2, "en": 2, "other": 2})

    def test_generation_evaluator_reports_invalid_utf8_generation(self):
        tokenizer = ByteBPETokenizer.train(["simple test"], vocab_size=260)
        text, valid = _decode_with_utf8_status(tokenizer, [4 + 0xE4])
        self.assertFalse(valid)
        self.assertIn("\ufffd", text)
        valid_text, valid_flag = _decode_with_utf8_status(tokenizer, [4 + ord("a")])
        self.assertTrue(valid_flag)
        self.assertEqual(valid_text, "a")

    def test_generation_evaluator_flags_pad_bos_and_unk_emissions(self):
        tokenizer = ByteBPETokenizer()
        self.assertEqual(_invalid_special_token_ids(tokenizer, [4 + ord("a"), tokenizer.EOS]), [])
        self.assertEqual(
            _invalid_special_token_ids(
                tokenizer, [tokenizer.PAD, tokenizer.BOS, tokenizer.UNK],
            ),
            [tokenizer.PAD, tokenizer.BOS, tokenizer.UNK],
        )

    def test_generation_output_hard_gate_rejects_invalid_utf8_specials_and_empty(self):
        valid = {
            "greedy_invalid_utf8_sample_count": 0,
            "sampled_invalid_utf8_sample_count": 0,
            "greedy_invalid_special_token_sample_count": 0,
            "sampled_invalid_special_token_sample_count": 0,
            "greedy_empty_output_sample_count": 0,
            "sampled_empty_output_sample_count": 0,
            "terminal_eos_evaluation": {
                "reference_terminal_sample_count": 2,
                "greedy_eos_termination_count": 1,
                "sampled_eos_termination_count": 1,
            },
        }
        self.assertEqual(_generation_output_gate_failures(valid), [])
        no_eos = {
            **valid,
            "terminal_eos_evaluation": {
                "reference_terminal_sample_count": 2,
                "greedy_eos_termination_count": 0,
                "sampled_eos_termination_count": 1,
            },
        }
        self.assertTrue(any("no EOS on 2 reference-terminal" in item
                            for item in _generation_output_gate_failures(no_eos)))
        no_terminal_reference = {
            **valid,
            "terminal_eos_evaluation": {
                "reference_terminal_sample_count": 0,
                "greedy_eos_termination_count": 0,
                "sampled_eos_termination_count": 0,
            },
        }
        self.assertEqual(_generation_output_gate_failures(no_terminal_reference), [])
        with self.assertRaisesRegex(ValueError, "terminal_eos_evaluation"):
            _generation_output_gate_failures({**valid, "terminal_eos_evaluation": None})
        invalid = {
            **valid,
            "greedy_invalid_utf8_sample_count": 1,
            "sampled_invalid_special_token_sample_count": 2,
            "greedy_empty_output_sample_count": 1,
        }
        failures = _generation_output_gate_failures(invalid)
        self.assertEqual(len(failures), 3)
        self.assertTrue(any("invalid UTF-8" in item for item in failures))
        self.assertTrue(any("forbidden special tokens" in item for item in failures))
        self.assertTrue(any("empty continuations" in item for item in failures))
        with self.assertRaisesRegex(ValueError, "non-negative integer"):
            _generation_output_gate_failures({**valid, "greedy_empty_output_sample_count": -1})

    def test_generation_evaluator_invalid_output_override_is_explicit(self):
        base = ["--checkpoint", "checkpoint.pt", "--data", "corpus", "--output", "review.jsonl"]
        self.assertFalse(build_generation_parser().parse_args(base).allow_invalid_outputs)
        self.assertTrue(build_generation_parser().parse_args(base + ["--allow-invalid-outputs"]).allow_invalid_outputs)

    def test_eos_normalization_excludes_eos_and_batch_padding_from_body(self):
        state = _normalize_generated_tokens(
            [10, 11, 2, 2, 2], eos_token_id=2, max_new_tokens=5,
        )
        self.assertEqual(state["token_ids"], [10, 11])
        self.assertEqual(state["termination_reason"], "eos")
        self.assertTrue(state["terminated_by_eos"])
        self.assertFalse(state["immediate_eos"])
        self.assertEqual(state["eos_position"], 2)
        self.assertEqual(state["raw_token_count"], 5)

    def test_eos_normalization_distinguishes_immediate_eos_and_max_length(self):
        immediate = _normalize_generated_tokens(
            [2], eos_token_id=2, max_new_tokens=5,
        )
        self.assertEqual(immediate["token_ids"], [])
        self.assertTrue(immediate["immediate_eos"])
        truncated = _normalize_generated_tokens(
            [10, 11, 12], eos_token_id=2, max_new_tokens=3,
        )
        self.assertEqual(truncated["termination_reason"], "max_new_tokens")
        self.assertFalse(truncated["terminated_by_eos"])
        self.assertEqual(truncated["token_ids"], [10, 11, 12])

    def test_eos_termination_summary_reports_rates_and_position_distribution(self):
        rows = [
            {"greedy_termination": _normalize_generated_tokens([2], eos_token_id=2, max_new_tokens=4)},
            {"greedy_termination": _normalize_generated_tokens([10, 2], eos_token_id=2, max_new_tokens=4)},
            {"greedy_termination": _normalize_generated_tokens([10, 11, 12, 13], eos_token_id=2, max_new_tokens=4)},
        ]
        summary = _termination_summary(rows, "greedy")
        self.assertAlmostEqual(summary["eos_termination_rate"], 2 / 3)
        self.assertAlmostEqual(summary["immediate_eos_rate"], 1 / 3)
        self.assertAlmostEqual(summary["max_length_truncation_rate"], 1 / 3)
        self.assertEqual(summary["eos_position_distribution"], {"0": 1, "1": 1})
        self.assertEqual(summary["termination_reason_counts"], {
            "eos": 2, "max_new_tokens": 1, "other": 0,
        })
        self.assertEqual(summary["mean_tokens_before_eos"], 0.5)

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
