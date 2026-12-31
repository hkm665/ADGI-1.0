import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

try:
    import torch
except ImportError:
    torch = None

from adgi.native_data import (
    TextDocument,
    TokenBlockDataset,
    PairAwareDialogueWindowDataset,
    collate_pair_aware_dialogue_windows,
    CognitiveTokenBlockDataset,
    TokenBalancedLanguageSampler,
    build_text_dataloaders,
    build_stateful_text_dataloaders,
    build_knowledge_candidate_dataloaders,
    collate_token_blocks,
    collate_cognitive_token_blocks,
    corpus_fingerprint,
    document_ids_fingerprint,
    ordered_document_ids_fingerprint,
    load_text_documents,
    language_exposure_counts,
    diagnose_near_duplicate_documents,
    split_text_documents,
    _target_block_language,
    encode_text_document,
)
from adgi.cognitive_context import CognitiveContextItem
from adgi.native_transformer import ByteTokenizer, NativeTransformerConfig, build_model
from adgi.native_tokenizer import ByteBPETokenizer
from adgi.native_training import NativeTrainingConfig, train_native_transformer


class NativeTextCorpusTests(unittest.TestCase):
    def write_jsonl(self, path, rows):
        path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


    @unittest.skipIf(torch is None, "PyTorch optional dependency not installed")
    def test_pair_aware_dataset_uses_loaded_spans_and_answer_only_collation(self):
        text_value = "User:\nquestion one\n\nAssistant:\nanswer one\n\nUser:\nquestion two\n\nAssistant:\nanswer two"
        messages = [
            ("User", "question one"),
            ("Assistant", "answer one"),
            ("User", "question two"),
            ("Assistant", "answer two"),
        ]
        spans = []
        cursor = 0
        for index, (role, body) in enumerate(messages):
            if index:
                cursor += 2
            header_start = cursor
            body_start = header_start + len(role) + 2
            body_end = body_start + len(body)
            spans.append({
                "role": role, "header_start": header_start,
                "body_start": body_start, "body_end": body_end,
                "message_end": body_end,
            })
            cursor = body_end
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "pair-aware.jsonl"
            self.write_jsonl(path, [{"id": "dialogue-1", "text": text_value,
                                     "message_spans": spans}])
            documents = load_text_documents(path)
        tokenizer = ByteBPETokenizer.train([text_value], vocab_size=300)
        dataset = PairAwareDialogueWindowDataset(
            documents, tokenizer=tokenizer, max_seq_len=96,
            history_cap=24, continuation_context_cap=8,
        )
        self.assertEqual(len(dataset), 2)
        self.assertEqual(dataset.document_ids, ["dialogue-1", "dialogue-1"])
        batch = collate_pair_aware_dialogue_windows([dataset[0], dataset[1]])
        self.assertEqual(set(batch), {"input_ids", "labels", "attention_mask", "data_provenance"})
        self.assertEqual(batch["input_ids"].shape, batch["labels"].shape)
        self.assertEqual(batch["input_ids"].shape, batch["attention_mask"].shape)
        self.assertTrue(torch.all(batch["labels"][batch["attention_mask"] == 0] == -100))
        self.assertTrue(torch.all(batch["labels"][0, :1] == -100))
        supervised = int((batch["labels"][:, 1:] != -100).sum().item())
        self.assertEqual(supervised, sum(dataset.target_token_counts))
        expected_targets = (
            len(tokenizer.encode("answer one", add_bos=False))
            + len(tokenizer.encode("answer two", add_bos=False))
            + 2
        )
        self.assertEqual(sum(dataset.target_token_counts), expected_targets)
        self.assertEqual([m["turn_index"] for m in dataset.metadata], [0, 1])
        self.assertEqual([item["dialogue_id"] for item in batch["data_provenance"]], ["dialogue-1", "dialogue-1"])
        self.assertEqual(
            sum(item["supervised_target_tokens"] for item in batch["data_provenance"]),
            supervised,
        )

    @unittest.skipIf(torch is None, "PyTorch optional dependency not installed")
    def test_pair_aware_dataset_rejects_documents_without_authoritative_spans(self):
        document = TextDocument("legacy", "User:\nq\n\nAssistant:\na", "fixture")
        tokenizer = ByteBPETokenizer.train([document.text], vocab_size=300)
        with self.assertRaisesRegex(ValueError, "no authoritative message_spans"):
            PairAwareDialogueWindowDataset(
                [document], tokenizer=tokenizer, max_seq_len=64
            )

    @unittest.skipIf(torch is None, "PyTorch optional dependency not installed")
    def test_stateful_loader_runs_pair_aware_mode_for_train_and_validation(self):
        rows = []
        texts = []
        for index in range(6):
            user = f"question {index}"
            answer = f"answer {index}"
            text_value = f"User:\n{user}\n\nAssistant:\n{answer}"
            user_start = len("User:\n")
            user_end = user_start + len(user)
            assistant_start = user_end + 2
            assistant_body_start = assistant_start + len("Assistant:\n")
            answer_end = assistant_body_start + len(answer)
            rows.append({
                "id": f"dialogue-{index}",
                "text": text_value,
                "message_spans": [
                    {"role": "User", "header_start": 0, "body_start": user_start,
                     "body_end": user_end, "message_end": user_end},
                    {"role": "Assistant", "header_start": assistant_start,
                     "body_start": assistant_body_start, "body_end": answer_end,
                     "message_end": answer_end},
                ],
            })
            texts.append(text_value)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "dialogues.jsonl"
            self.write_jsonl(path, rows)
            tokenizer = ByteBPETokenizer.train(texts, vocab_size=300)
            train_source, validation_loader, manifest = build_stateful_text_dataloaders(
                path, batch_size=2, max_seq_len=96, seed=23,
                tokenizer=tokenizer, pair_aware_dialogue=True,
                dialogue_history_cap=16, dialogue_continuation_context_cap=8,
            )
            self.assertTrue(manifest["pair_aware_dialogue"])
            self.assertEqual(manifest["dialogue_history_cap"], 16)
            train_batches = list(train_source.iter_batches())
            validation_batches = list(validation_loader)
            self.assertGreater(len(train_batches), 0)
            self.assertGreater(len(validation_batches), 0)
            for batch in train_batches + validation_batches:
                self.assertEqual(set(batch), {"input_ids", "labels", "attention_mask", "data_provenance"})
                self.assertTrue(torch.all(batch["labels"][batch["attention_mask"] == 0] == -100))
            self.assertEqual(train_source.epoch, 1)
            state = train_source.state_dict()
            self.assertEqual(state["source_fingerprint"], train_source.source_fingerprint)

    def test_message_spans_are_loaded_validated_and_fingerprinted(self):
        text_value = "User:\nquestion\n\nAssistant:\nanswer"
        spans = [
            {"role": "User", "header_start": 0, "body_start": 6,
             "body_end": 14, "message_end": 14},
            {"role": "Assistant", "header_start": 16, "body_start": 27,
             "body_end": len(text_value), "message_end": len(text_value)},
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "spans.jsonl"
            self.write_jsonl(path, [{"id": "dialogue", "text": text_value,
                                     "message_spans": spans}])
            document = load_text_documents(path)[0]
        self.assertEqual(list(document.message_spans), spans)
        legacy = TextDocument("dialogue", text_value, "fixture")
        self.assertNotEqual(corpus_fingerprint([document]), corpus_fingerprint([legacy]))

        invalid = [
            [dict(spans[0], header_start=True), spans[1]],
            [dict(spans[0], role="Assistant"), spans[1]],
            [spans[0], dict(spans[1], header_start=15)],
            spans[:1],
        ]
        for bad_spans in invalid:
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "bad-spans.jsonl"
                self.write_jsonl(path, [{"id": "bad", "text": text_value,
                                         "message_spans": bad_spans}])
                with self.subTest(spans=bad_spans):
                    with self.assertRaisesRegex(ValueError, "message span"):
                        load_text_documents(path)

    def test_assistant_turn_offsets_are_loaded_validated_and_fingerprinted(self):
        text_value = "User:\nq1\n\nAssistant:\na1\n\nUser:\nq2\n\nAssistant:\na2"
        offsets = [
            len("User:\nq1\n\nAssistant:\na1"),
            len(text_value),
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "turns.jsonl"
            self.write_jsonl(path, [{
                "id": "turns", "text": text_value,
                "assistant_turn_end_offsets": offsets,
            }])
            document = load_text_documents(path)[0]
        self.assertEqual(document.assistant_turn_end_offsets, tuple(offsets))
        without_offsets = TextDocument("turns", text_value, "fixture")
        self.assertNotEqual(corpus_fingerprint([document]), corpus_fingerprint([without_offsets]))

        for bad_offsets in ([True], [0], [len(text_value) + 1], [offsets[1], offsets[0]], [offsets[0]]):
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "bad-turns.jsonl"
                self.write_jsonl(path, [{
                    "id": "bad", "text": text_value,
                    "assistant_turn_end_offsets": bad_offsets,
                }])
                with self.subTest(offsets=bad_offsets):
                    with self.assertRaisesRegex(ValueError, "assistant turn"):
                        load_text_documents(path)

    @unittest.skipIf(torch is None, "PyTorch optional dependency not installed")
    def test_token_blocks_supervise_eos_at_each_assistant_turn_end(self):
        text_value = "User:\nq1\n\nAssistant:\na1\n\nUser:\nq2\n\nAssistant:\na2"
        offsets = (
            len("User:\nq1\n\nAssistant:\na1"),
            len(text_value),
        )
        document = TextDocument("turns", text_value, "fixture", (), offsets)
        tokenizer = ByteBPETokenizer.train([text_value], vocab_size=300)
        encoded = encode_text_document(document, tokenizer)
        self.assertEqual(encoded[0], tokenizer.BOS)
        self.assertEqual(encoded.count(tokenizer.EOS), 2)
        self.assertEqual(encoded[-1], tokenizer.EOS)

        dataset = TokenBlockDataset([document], tokenizer=tokenizer, max_seq_len=32)
        reconstructed = dataset.blocks[0] + [
            token for block in dataset.blocks[1:] for token in block[1:]
        ]
        self.assertEqual(reconstructed, encoded)
        self.assertEqual(reconstructed.count(tokenizer.EOS), 2)

    def test_split_group_ids_use_unambiguous_document_id_framing(self):
        docs = [
            TextDocument("a\\0b", "group A", "fixture"),
            TextDocument("c", "group A", "fixture"),
            TextDocument("a", "group B", "fixture"),
            TextDocument("b\\0c", "group B", "fixture"),
            TextDocument("other", "independent group", "fixture"),
        ]
        train, validation = split_text_documents(
            docs, validation_fraction=0.34, seed=19
        )
        partitions = [
            {item.document_id for item in train},
            {item.document_id for item in validation},
        ]
        for left, right in (("a\\0b", "c"), ("a", "b\\0c")):
            self.assertTrue(any(left in part and right in part for part in partitions))
        self.assertEqual(len(train) + len(validation), len(docs))

    def test_ordered_document_fingerprint_preserves_sampler_index_order(self):
        docs = [
            TextDocument("first", "same content A", "fixture"),
            TextDocument("second", "same content B", "fixture"),
        ]
        self.assertEqual(document_ids_fingerprint(docs), document_ids_fingerprint(list(reversed(docs))))
        self.assertNotEqual(
            ordered_document_ids_fingerprint(docs),
            ordered_document_ids_fingerprint(list(reversed(docs))),
        )

    def test_corpus_fingerprint_uses_unambiguous_field_framing(self):
        left = [TextDocument("a\0b", "c", "fixture")]
        right = [TextDocument("a", "b\0c", "fixture")]
        self.assertNotEqual(corpus_fingerprint(left), corpus_fingerprint(right))

    def test_jsonl_ingestion_and_fingerprint_are_stable(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "corpus.jsonl"
            rows = [{"id": f"d{i}", "text": f"中文样本 {i}"} for i in range(4)]
            self.write_jsonl(path, rows)
            with patch.object(
                Path, "read_text",
                side_effect=AssertionError("JSONL ingestion must not read the entire file at once"),
            ):
                docs = load_text_documents(path)
            self.assertEqual(len(docs), 4)
            self.assertEqual(corpus_fingerprint(docs), corpus_fingerprint(list(reversed(docs))))

    def test_corpus_loader_preserves_leading_trailing_and_indentation_whitespace(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            jsonl_path = root / "corpus.jsonl"
            jsonl_text = "  leading\n  indented\ntrailing  \n"
            self.write_jsonl(jsonl_path, [{"id": "jsonl", "text": jsonl_text}])
            jsonl_docs = load_text_documents(jsonl_path)
            self.assertEqual(jsonl_docs[0].text, jsonl_text)

            text_path = root / "code.txt"
            plain_text = "  first line\n    indented line\n"
            text_path.write_text(plain_text, encoding="utf-8")
            plain_docs = load_text_documents(text_path)
            self.assertEqual(plain_docs[0].text, plain_text)

    @unittest.skipIf(torch is None, "PyTorch optional dependency not installed")
    def test_text_loader_rejects_non_integer_sizes_and_non_boolean_flags(self):
        invalid_calls = (
            {"batch_size": 1.5, "max_seq_len": 16},
            {"batch_size": 2, "max_seq_len": 16.5},
            {"batch_size": 2, "max_seq_len": 16, "seed": True},
            {"batch_size": 2, "max_seq_len": 16, "include_cognitive_context": "false"},
        )
        for overrides in invalid_calls:
            kwargs = {"batch_size": 2, "max_seq_len": 16}
            kwargs.update(overrides)
            with self.assertRaises(TypeError):
                build_text_dataloaders("unused.jsonl", **kwargs)
        with self.assertRaisesRegex(ValueError, "finite"):
            build_text_dataloaders(
                "unused.jsonl", batch_size=2, max_seq_len=16,
                validation_fraction=float("nan"),
            )

    def test_document_split_is_deterministic_and_disjoint(self):
        docs = [TextDocument(f"d{i}", f"text {i}", "fixture") for i in range(10)]
        train_a, validation_a = split_text_documents(docs, seed=31)
        train_b, validation_b = split_text_documents(docs, seed=31)
        self.assertEqual([x.document_id for x in train_a], [x.document_id for x in train_b])
        self.assertEqual([x.document_id for x in validation_a], [x.document_id for x in validation_b])
        self.assertFalse({x.document_id for x in train_a} & {x.document_id for x in validation_a})
        self.assertEqual(len(train_a) + len(validation_a), len(docs))

    def test_normalized_duplicate_documents_never_cross_partitions(self):
        docs = [
            TextDocument("duplicate-a", "Repeated   Chinese sample", "fixture"),
            TextDocument("duplicate-b", " repeated Chinese sample ", "fixture"),
            TextDocument("unique-c", "different sample c", "fixture"),
            TextDocument("unique-d", "different sample d", "fixture"),
            TextDocument("unique-e", "different sample e", "fixture"),
        ]
        train, validation = split_text_documents(docs, seed=19)
        train_ids = {doc.document_id for doc in train}
        validation_ids = {doc.document_id for doc in validation}
        self.assertTrue(
            ("duplicate-a" in train_ids and "duplicate-b" in train_ids)
            or ("duplicate-a" in validation_ids and "duplicate-b" in validation_ids)
        )
        self.assertFalse(train_ids & validation_ids)

    def test_near_duplicate_diagnostic_reports_candidates_without_mutating_splits(self):
        docs = [
            TextDocument("zh-a", "如何训练一个语言模型？", "fixture"),
            TextDocument("zh-b", "如何训练语言模型？", "fixture"),
            TextDocument("en-a", "How do I train a language model?", "fixture"),
            TextDocument("en-b", "How do I train language models?", "fixture"),
            TextDocument("unrelated", "天气预报与海洋潮汐", "fixture"),
        ]
        report = diagnose_near_duplicate_documents(
            docs, similarity_threshold=0.55, ngram_size=2
        )
        pairs = {
            (item["left_document_id"], item["right_document_id"])
            for item in report["matches"]
        }
        self.assertIn(("zh-a", "zh-b"), pairs)
        self.assertIn(("en-a", "en-b"), pairs)
        self.assertTrue(report["complete"])
        self.assertFalse(report["split_mutated"])
        # The diagnostic is observational only; the regular split API remains
        # responsible for its existing exact-text/context grouping contract.
        train, validation = split_text_documents(docs, seed=101)
        self.assertEqual(len(train) + len(validation), len(docs))

    def test_near_duplicate_diagnostic_marks_candidate_cap_as_incomplete(self):
        docs = [
            TextDocument(f"doc-{index}", "repetitive shared phrase " + str(index), "fixture")
            for index in range(6)
        ]
        report = diagnose_near_duplicate_documents(
            docs, similarity_threshold=0.1, ngram_size=2,
            max_candidate_pairs=1,
        )
        self.assertEqual(report["candidate_pair_count"], 1)
        self.assertTrue(report["truncated"])
        self.assertFalse(report["complete"])

    def test_near_duplicate_diagnostic_rejects_invalid_configuration(self):
        docs = [
            TextDocument("a", "some unique text", "fixture"),
            TextDocument("b", "another unique text", "fixture"),
        ]
        with self.assertRaisesRegex(ValueError, "similarity_threshold"):
            diagnose_near_duplicate_documents(docs, similarity_threshold=float("nan"))
        with self.assertRaisesRegex(ValueError, "ngram_size"):
            diagnose_near_duplicate_documents(docs, ngram_size=0)
        with self.assertRaisesRegex(ValueError, "max_candidate_pairs"):
            diagnose_near_duplicate_documents(docs, max_candidate_pairs=0)

    def test_repeated_cognitive_context_never_crosses_partitions(self):
        shared = (CognitiveContextItem(
            channel="memory", text="shared evidence fact", source_ref="source-a"
        ),)
        docs = [
            TextDocument("shared-a", "target answer A", "fixture", shared),
            TextDocument("shared-b", "different target answer B", "fixture", shared),
            TextDocument(
                "unique-c", "target C", "fixture",
                (CognitiveContextItem(
                    channel="memory", text="unique evidence C", source_ref="source-c"
                ),),
            ),
            TextDocument(
                "unique-d", "target D", "fixture",
                (CognitiveContextItem(
                    channel="memory", text="unique evidence D", source_ref="source-d"
                ),),
            ),
        ]
        train, validation = split_text_documents(docs, seed=43)
        train_ids = {item.document_id for item in train}
        validation_ids = {item.document_id for item in validation}
        self.assertFalse(train_ids & validation_ids)
        self.assertTrue(
            ("shared-a" in train_ids and "shared-b" in train_ids)
            or ("shared-a" in validation_ids and "shared-b" in validation_ids)
        )

    def test_single_unique_content_group_cannot_be_split(self):
        docs = [
            TextDocument("copy-a", "same text", "fixture"),
            TextDocument("copy-b", " SAME   TEXT ", "fixture"),
        ]
        with self.assertRaisesRegex(ValueError, "unique content groups"):
            split_text_documents(docs)

    def test_malformed_jsonl_and_duplicate_ids_fail_closed(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.jsonl"
            path.write_text('{"id":"a","text":"ok"}\n{bad json}\n', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "invalid JSONL"):
                load_text_documents(path)
            self.write_jsonl(path, [{"id": "same", "text": "a"}, {"id": "same", "text": "b"}])
            with self.assertRaisesRegex(ValueError, "unique"):
                load_text_documents(path)

    def test_single_document_cannot_be_split(self):
        with self.assertRaisesRegex(ValueError, "at least two"):
            split_text_documents([TextDocument("only", "one", "fixture")])

    @unittest.skipIf(torch is None, "PyTorch optional dependency not installed")
    def test_collation_masks_padding_from_loss_and_attention(self):
        batch = collate_token_blocks([
            torch.tensor([1, 8, 9, 2]),
            torch.tensor([1, 7, 2]),
        ])
        self.assertEqual(tuple(batch["input_ids"].shape), (2, 4))
        self.assertEqual(batch["attention_mask"].tolist(), [[1, 1, 1, 1], [1, 1, 1, 0]])
        self.assertEqual(batch["labels"][1, 3].item(), -100)

    @unittest.skipIf(torch is None, "PyTorch optional dependency not installed")
    def test_language_exposure_counts_report_characters_and_utf8_bytes(self):
        docs = [
            TextDocument("zh", "中文", "fixture"),
            TextDocument("en", "Ab!", "fixture"),
            TextDocument("other", "🙂 7", "fixture"),
        ]
        stats = language_exposure_counts(docs)
        self.assertEqual(
            stats["codepoints_by_language"],
            {"zh": 2, "en": 2, "other": 4},
        )
        self.assertEqual(
            stats["utf8_bytes_by_language"],
            {"zh": 6, "en": 2, "other": 7},
        )
        self.assertEqual(stats["total_codepoints"], 8)
        self.assertEqual(stats["total_utf8_bytes"], 15)
        self.assertEqual(
            stats["classification"],
            "unicode_cjk_vs_ascii_latin;all_else_other",
        )

    @unittest.skipIf(torch is None, "PyTorch optional dependency not installed")
    def test_language_exposure_counts_supplementary_cjk_extensions(self):
        # Extension I, G and H ideographs must not fall into the "other" bucket.
        supplementary = "".join(chr(value) for value in (0x2EBF0, 0x30000, 0x31350))
        stats = language_exposure_counts([
            TextDocument("supplementary-cjk", supplementary, "fixture")
        ])
        self.assertEqual(stats["codepoints_by_language"], {"zh": 3, "en": 0, "other": 0})
        self.assertEqual(stats["utf8_bytes_by_language"], {"zh": 12, "en": 0, "other": 0})

    def test_supplementary_cjk_ideographs_receive_chinese_training_labels(self):
        # Supplementary-plane CJK characters must use the same classifier as
        # the corpus exposure report, including Extensions I, G and H.
        supplementary = "".join(chr(value) for value in (0x2EBF0, 0x30000, 0x31350))
        document = TextDocument("supplementary-training", supplementary * 12, "fixture")
        dataset = TokenBlockDataset(
            [document], tokenizer=ByteTokenizer(), max_seq_len=17,
        )
        self.assertTrue(dataset.blocks)
        self.assertEqual(set(dataset.language_labels), {"zh"})

    def test_language_exposure_does_not_count_unassigned_cjk_block_gaps(self):
        stats = language_exposure_counts([
            TextDocument("gap", chr(0x2F000), "fixture")
        ])
        self.assertEqual(stats["codepoints_by_language"], {"zh": 0, "en": 0, "other": 1})

    def test_language_labels_use_source_text_when_byte_blocks_split_utf8(self):
        chinese = TextDocument("zh", "汉" * 12, "fixture")
        english = TextDocument("en", "a" * 12, "fixture")
        zh_dataset = TokenBlockDataset(
            [chinese], tokenizer=ByteTokenizer(), max_seq_len=2
        )
        en_dataset = TokenBlockDataset(
            [english], tokenizer=ByteTokenizer(), max_seq_len=2
        )
        # Each target block contains one byte. Most Chinese fragments are
        # invalid UTF-8 in isolation and must not be relabelled as "other".
        self.assertTrue(zh_dataset.blocks)
        self.assertEqual(set(zh_dataset.language_labels), {"zh"})
        self.assertEqual(set(en_dataset.language_labels), {"en"})

        cognitive_zh = CognitiveTokenBlockDataset(
            [chinese], tokenizer=ByteTokenizer(), max_seq_len=2,
            max_context_tokens=4,
        )
        self.assertEqual(set(cognitive_zh.language_labels), {"zh"})

    @unittest.skipIf(torch is None, "PyTorch optional dependency not installed")
    def test_invalid_utf8_target_fragment_uses_document_language_fallback(self):
        # The final Chinese byte and the following ASCII byte share one target
        # block. Replacement decoding would misclassify that fragment as English.
        mixed = TextDocument("mixed-boundary", "汉" * 10 + "a", "fixture")
        plain = TokenBlockDataset(
            [mixed], tokenizer=ByteTokenizer(), max_seq_len=3
        )
        self.assertEqual(plain.language_labels[14], "zh")

        cognitive = CognitiveTokenBlockDataset(
            [mixed], tokenizer=ByteTokenizer(), max_seq_len=3,
            max_context_tokens=4,
        )
        self.assertEqual(cognitive.language_labels[14], "zh")

    def test_mixed_language_document_is_bucketed_per_target_block(self):
        mixed = TextDocument("mixed", "汉" * 80 + "a" * 240, "fixture")
        dataset = TokenBlockDataset(
            [mixed], tokenizer=ByteTokenizer(), max_seq_len=17
        )
        self.assertIn("zh", dataset.language_labels)
        self.assertIn("en", dataset.language_labels)

    def test_partial_utf8_prefix_does_not_hide_real_latin_evidence(self):
        tokenizer = ByteTokenizer()
        partial_cjk = [0xE6, 0xB1]  # incomplete UTF-8 prefix of a CJK character
        english_fragment = list("English words".encode("utf-8"))
        self.assertEqual(
            _target_block_language(
                tokenizer, partial_cjk + english_fragment, "zh"
            ),
            "en",
        )
        # One stray ASCII letter beside a broken CJK character remains
        # insufficient evidence to override the source-document fallback.
        self.assertEqual(
            _target_block_language(tokenizer, partial_cjk + [ord("a")], "zh"),
            "zh",
        )
        supplementary_cjk = list(chr(0x2EBF0).encode("utf-8")[:2])
        self.assertEqual(
            _target_block_language(
                tokenizer, supplementary_cjk + list(b"ab"), "zh"
            ),
            "zh",
        )

    @unittest.skipIf(torch is None, "PyTorch optional dependency not installed")
    def test_cognitive_block_target_count_matches_model_loss_targets(self):
        document = TextDocument(
            "context-targets", "汉字语言模型训练样本" * 4, "fixture",
            (CognitiveContextItem(
                channel="memory", text="known context", source_ref="context-source"
            ),),
        )
        dataset = CognitiveTokenBlockDataset(
            [document], tokenizer=ByteTokenizer(), max_seq_len=8,
            max_context_tokens=4,
        )
        batch = collate_cognitive_token_blocks([dataset[0]])
        model = build_model(NativeTransformerConfig(
            vocab_size=260, d_model=32, n_layers=1, n_heads=4,
            n_kv_heads=2, d_ff=64, max_seq_len=12, dropout=0.0,
        ))
        output = model(**batch)
        self.assertEqual(dataset.target_token_counts[0], len(dataset.blocks[0]) - 1)
        self.assertEqual(output["loss_token_count"], dataset.target_token_counts[0])

    @unittest.skipIf(torch is None, "PyTorch optional dependency not installed")
    def test_token_balanced_sampler_reproducibly_equalizes_zh_en_target_tokens(self):
        documents = [
            TextDocument(f"zh-{index}", "汉" * 80, "fixture")
            for index in range(8)
        ] + [
            TextDocument("en-0", "a" * 240, "fixture"),
            TextDocument("other-0", "1234567890" * 24, "fixture"),
        ]
        dataset = TokenBlockDataset(
            documents, tokenizer=ByteTokenizer(), max_seq_len=17
        )
        dataset_totals = {}
        for label, count in zip(dataset.language_labels, dataset.target_token_counts):
            dataset_totals[label] = dataset_totals.get(label, 0) + count
        self.assertGreater(
            dataset_totals["zh"], dataset_totals["en"] * 7
        )

        monolingual = TokenBlockDataset(
            [TextDocument("mono", "汉字" * 80, "fixture")],
            tokenizer=ByteTokenizer(), max_seq_len=17,
        )
        with self.assertRaisesRegex(ValueError, "requires both zh and en"):
            TokenBalancedLanguageSampler(
                monolingual, generator=torch.Generator().manual_seed(40)
            )

        first = TokenBalancedLanguageSampler(
            dataset, generator=torch.Generator().manual_seed(41), num_samples=4000
        )
        second = TokenBalancedLanguageSampler(
            dataset, generator=torch.Generator().manual_seed(41), num_samples=4000
        )
        third = TokenBalancedLanguageSampler(
            dataset, generator=torch.Generator().manual_seed(42), num_samples=4000
        )
        first_indices = list(first)
        second_indices = list(second)
        third_indices = list(third)
        self.assertIsInstance(first._sampled_seen, bytearray)
        self.assertEqual(len(first._sampled_seen), len(dataset))
        self.assertNotIn("_sampled_unique", vars(first))
        self.assertEqual(first_indices, second_indices)
        self.assertNotEqual(first_indices, third_indices)
        stats = first.epoch_stats()
        ratio = stats["zh_en_target_token_balance_ratio"]
        self.assertIsNotNone(ratio)
        self.assertGreater(ratio, 0.90)
        self.assertLess(ratio, 1.10)
        self.assertEqual(
            stats["sampled_unique_block_count_by_language"],
            stats["dataset_block_count_by_language"],
        )
        self.assertEqual(stats["samples_drawn"], 4000)
        self.assertTrue(stats["expected_zh_en_target_token_balance"])
        sampled = stats["sampled_target_tokens_by_language"]
        expected_other_ratio = dataset_totals["other"] / (
            (dataset_totals["zh"] + dataset_totals["en"]) / 2
        )
        sampled_other_ratio = sampled["other"] / (
            (sampled["zh"] + sampled["en"]) / 2
        )
        self.assertAlmostEqual(
            sampled_other_ratio, expected_other_ratio,
            delta=expected_other_ratio * 0.15,
        )

    @unittest.skipIf(torch is None, "PyTorch optional dependency not installed")
    def test_token_balanced_sampler_uses_realized_tokens_for_extreme_block_lengths(self):
        class UnevenDataset:
            language_labels = ["zh", "zh", "zh", "en"]
            target_token_counts = [1, 1, 1, 1000]
            def __len__(self):
                return len(self.language_labels)

        sampler = TokenBalancedLanguageSampler(
            UnevenDataset(), generator=torch.Generator().manual_seed(901)
        )
        planned_length = len(sampler)
        indices = list(sampler)
        self.assertEqual(planned_length, len(indices))
        self.assertEqual(set(indices), {0, 1, 2, 3})
        stats = sampler.epoch_stats()
        self.assertEqual(stats["sampled_unique_block_count_by_language"], {"en": 1, "zh": 3})
        self.assertGreaterEqual(stats["sampled_target_tokens_by_language"]["zh"], 1000)
        self.assertGreaterEqual(stats["zh_en_target_token_balance_ratio"], 0.99)
        self.assertEqual(stats["samples_drawn"], len(indices))

    @unittest.skipIf(torch is None, "PyTorch optional dependency not installed")
    def test_token_balanced_sampler_length_matches_plan_and_next_epoch_is_reproducible(self):
        class UnevenDataset:
            language_labels = ["zh", "zh", "en", "en"]
            target_token_counts = [2, 7, 3, 80]
            def __len__(self):
                return len(self.language_labels)

        gen_a = torch.Generator().manual_seed(902)
        gen_b = torch.Generator().manual_seed(902)
        a = TokenBalancedLanguageSampler(UnevenDataset(), generator=gen_a)
        b = TokenBalancedLanguageSampler(UnevenDataset(), generator=gen_b)
        for _ in range(2):
            self.assertEqual(len(a), len(list(a)))
            self.assertEqual(len(b), len(list(b)))
            self.assertEqual(a.epoch_stats(), b.epoch_stats())

    @unittest.skipIf(torch is None, "PyTorch optional dependency not installed")
    def test_stateful_token_balanced_loader_restores_sampler_rng_and_exposure(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bilingual.jsonl"
            rows = [
                {"id": f"zh-{index}", "text": "中文语言训练样本。" * 20 + str(index)}
                for index in range(10)
            ] + [
                {"id": f"en-{index}", "text": "English language training sample. " * 12 + str(index)}
                for index in range(10)
            ]
            self.write_jsonl(path, rows)
            source, _validation, manifest = build_stateful_text_dataloaders(
                path, batch_size=4, max_seq_len=32, seed=53,
                language_sampling="token_balanced",
            )
            self.assertEqual(manifest["language_sampling"], "token_balanced")
            source_exposure = manifest["source_text_exposure"]
            self.assertGreater(source_exposure["train"]["utf8_bytes_by_language"]["zh"], 0)
            self.assertGreater(source_exposure["train"]["utf8_bytes_by_language"]["en"], 0)
            self.assertEqual(
                source_exposure["train"]["total_utf8_bytes"],
                sum(source_exposure["train"]["utf8_bytes_by_language"].values()),
            )
            self.assertEqual(
                source_exposure["validation"]["total_codepoints"],
                sum(source_exposure["validation"]["codepoints_by_language"].values()),
            )
            self.assertIn("zh", manifest["train_target_tokens_by_language"])
            self.assertIn("en", manifest["train_target_tokens_by_language"])
            first_epoch = [batch["input_ids"].clone() for batch in source.iter_batches()]
            self.assertTrue(first_epoch)
            exposure = source.epoch_stats()
            self.assertGreater(exposure["samples_drawn"], manifest["train_block_count"])
            self.assertEqual(
                exposure["sampled_unique_block_count_by_language"],
                exposure["dataset_block_count_by_language"],
            )
            self.assertEqual(exposure["sampling_mode"], "full_coverage_with_realized_minority_token_replay")
            self.assertGreater(exposure["sampled_target_tokens_by_language"].get("zh", 0), 0)
            self.assertGreater(exposure["sampled_target_tokens_by_language"].get("en", 0), 0)
            self.assertGreater(exposure["zh_en_target_token_balance_ratio"], 0.90)
            self.assertLess(exposure["zh_en_target_token_balance_ratio"], 1.10)
            saved = source.state_dict()

            candidate = source.clone_for_restore()
            self.assertIs(candidate._loader.dataset, source._loader.dataset)
            self.assertIsNot(candidate._loader, source._loader)
            self.assertIsNot(candidate._loader.generator, source._loader.generator)
            candidate.load_state_dict(saved)
            uninterrupted = [batch["input_ids"].clone() for batch in source.iter_batches()]
            resumed = [batch["input_ids"].clone() for batch in candidate.iter_batches()]
            self.assertEqual(len(uninterrupted), len(resumed))
            for expected, actual in zip(uninterrupted, resumed):
                self.assertTrue(torch.equal(expected, actual))
            self.assertEqual(source.epoch_stats(), candidate.epoch_stats())

    @unittest.skipIf(torch is None, "PyTorch optional dependency not installed")
    def test_data_loaders_feed_native_training_end_to_end(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "corpus.jsonl"
            rows = [
                {"id": f"doc-{i}", "text": ("ADGI 理解语言并进行推理。" * 4) + str(i)}
                for i in range(8)
            ]
            self.write_jsonl(path, rows)
            train_loader, validation_loader, manifest = build_text_dataloaders(
                path, batch_size=2, max_seq_len=16, seed=9
            )
            self.assertEqual(manifest["document_count"], 8)
            self.assertGreater(manifest["train_block_count"], 0)
            model = build_model(NativeTransformerConfig(
                vocab_size=260, d_model=32, n_layers=1, n_heads=4,
                n_kv_heads=2, d_ff=64, max_seq_len=16, dropout=0.0,
            ))
            result = train_native_transformer(
                model, train_loader,
                config=NativeTrainingConfig(epochs=1, learning_rate=1e-3, seed=9),
                validation_batches=validation_loader,
            )
            self.assertGreater(result["global_step"], 0)
            self.assertTrue(result["history"][0]["validation"]["loss"] > 0)


    @unittest.skipIf(torch is None, "PyTorch optional dependency not installed")
    def test_stateful_resume_rejects_reordered_training_documents(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "corpus.jsonl"
            rows = [
                {"id": f"doc-{index}", "text": f"unique training sample {index} with enough tokens"}
                for index in range(12)
            ]
            self.write_jsonl(path, rows)
            original, _, original_manifest = build_stateful_text_dataloaders(
                path, batch_size=2, max_seq_len=16, seed=73,
            )
            saved = original.state_dict()
            self.write_jsonl(path, list(reversed(rows)))
            reordered, _, reordered_manifest = build_stateful_text_dataloaders(
                path, batch_size=2, max_seq_len=16, seed=73,
            )
            self.assertEqual(original_manifest["corpus_fingerprint"], reordered_manifest["corpus_fingerprint"])
            self.assertEqual(original_manifest["train_document_ids_sha256"], reordered_manifest["train_document_ids_sha256"])
            self.assertNotEqual(original_manifest["train_document_order_sha256"], reordered_manifest["train_document_order_sha256"])
            with self.assertRaisesRegex(ValueError, "source fingerprint mismatch"):
                reordered.validate_state_dict(saved)

    @unittest.skipIf(torch is None, "PyTorch optional dependency not installed")
    def test_stateful_resume_rejects_changed_bpe_merge_table_with_same_vocab_size(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "corpus.jsonl"
            rows = [
                {"id": f"doc-{index}", "text": f"ab and bc are tokenizer test strings {index}"}
                for index in range(12)
            ]
            self.write_jsonl(path, rows)
            tokenizer_a = ByteBPETokenizer([(ord("a") + 4, ord("b") + 4)])
            tokenizer_b = ByteBPETokenizer([(ord("b") + 4, ord("c") + 4)])
            source_a, _, manifest_a = build_stateful_text_dataloaders(
                path, batch_size=2, max_seq_len=16, seed=79, tokenizer=tokenizer_a,
            )
            saved = source_a.state_dict()
            source_b, _, manifest_b = build_stateful_text_dataloaders(
                path, batch_size=2, max_seq_len=16, seed=79, tokenizer=tokenizer_b,
            )
            self.assertEqual(tokenizer_a.vocab_size, tokenizer_b.vocab_size)
            self.assertNotEqual(manifest_a["tokenizer_fingerprint"], manifest_b["tokenizer_fingerprint"])
            with self.assertRaisesRegex(ValueError, "source fingerprint mismatch"):
                source_b.validate_state_dict(saved)

    @unittest.skipIf(torch is None, "PyTorch optional dependency not installed")
    def test_stateful_text_loader_restores_next_epoch_shuffle_exactly(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "corpus.jsonl"
            rows = [
                {"id": f"doc-{i}", "text": ("ADGI 可恢复训练数据源。" * 12) + str(i)}
                for i in range(10)
            ]
            self.write_jsonl(path, rows)
            source, validation_loader, manifest = build_stateful_text_dataloaders(
                path, batch_size=2, max_seq_len=16, seed=29,
            )
            first_epoch = [
                batch["input_ids"].clone()
                for batch in source.iter_batches()
            ]
            self.assertTrue(first_epoch)
            saved = source.state_dict()
            self.assertEqual(saved["epoch"], 1)
            self.assertEqual(saved["cursor"], 0)

            candidate = source.clone_for_restore()
            self.assertIsNot(candidate._loader, source._loader)
            candidate.validate_state_dict(saved)
            candidate.load_state_dict(saved)

            uninterrupted_next_epoch = [
                batch["input_ids"].clone()
                for batch in source.iter_batches()
            ]
            resumed_next_epoch = [
                batch["input_ids"].clone()
                for batch in candidate.iter_batches()
            ]
            self.assertEqual(len(uninterrupted_next_epoch), len(resumed_next_epoch))
            for expected, actual in zip(uninterrupted_next_epoch, resumed_next_epoch):
                self.assertTrue(torch.equal(expected, actual))
            self.assertEqual(source.state_dict()["epoch"], 2)
            self.assertEqual(candidate.state_dict()["epoch"], 2)
            self.assertEqual(manifest["document_count"], 10)

    @unittest.skipIf(torch is None, "PyTorch optional dependency not installed")
    def test_stateful_text_provider_drives_native_checkpoint_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "corpus.jsonl"
            checkpoint = Path(directory) / "native-resume.pt"
            rows = [
                {
                    "id": f"doc-{i}",
                    "text": (
                        ("ADGI 数据源状态恢复训练。" * 12)
                        if i % 2 == 0 else ("English data-source resume training. " * 12)
                    ) + str(i),
                }
                for i in range(10)
            ]
            self.write_jsonl(path, rows)

            first_source, first_validation, manifest = build_stateful_text_dataloaders(
                path, batch_size=2, max_seq_len=16, seed=37,
                language_sampling="token_balanced",
            )
            config = NativeTransformerConfig(
                vocab_size=260, d_model=32, n_layers=1, n_heads=4,
                n_kv_heads=2, d_ff=64, max_seq_len=16, dropout=0.0,
            )
            first_model = build_model(config)
            first = train_native_transformer(
                first_model,
                None,
                train_batch_factory=lambda provider: provider.iter_batches(),
                data_stateful=first_source,
                require_data_source_state=True,
                require_data_source_preflight=True,
                config=NativeTrainingConfig(epochs=1, learning_rate=1e-3, seed=37),
                validation_batches=first_validation,
                checkpoint_path=checkpoint,
                tokenizer_metadata={"corpus": manifest},
            )
            self.assertFalse(first["data_source_state_restored"])
            self.assertIn("data_exposure", first["history"][0])
            self.assertEqual(first["history"][0]["data_exposure"]["sampler"], "token_balanced")
            self.assertEqual(first_source.state_dict()["epoch"], 1)

            resumed_source, resumed_validation, resumed_manifest = build_stateful_text_dataloaders(
                path, batch_size=2, max_seq_len=16, seed=37,
                language_sampling="token_balanced",
            )
            self.assertEqual(resumed_manifest, manifest)
            resumed_model = build_model(config)
            resumed = train_native_transformer(
                resumed_model,
                None,
                train_batch_factory=lambda provider: provider.iter_batches(),
                data_stateful=resumed_source,
                require_data_source_state=True,
                require_data_source_preflight=True,
                config=NativeTrainingConfig(epochs=1, learning_rate=1e-3, seed=37),
                validation_batches=resumed_validation,
                resume_from=checkpoint,
                checkpoint_path=checkpoint,
                tokenizer_metadata={"corpus": manifest},
            )
            self.assertTrue(resumed["data_source_state_restored"])
            self.assertTrue(resumed["data_source_preflight_performed"])
            self.assertEqual(resumed_source.state_dict()["epoch"], 2)
            self.assertEqual(len(resumed["history"]), 2)


    @unittest.skipIf(torch is None, "PyTorch optional dependency not installed")
    def test_stateful_text_loader_rejects_mid_epoch_snapshot_and_restart(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "corpus.jsonl"
            rows = [
                {"id": f"doc-{i}", "text": ("ADGI 中断恢复边界。" * 12) + str(i)}
                for i in range(10)
            ]
            self.write_jsonl(path, rows)
            source, _, _ = build_stateful_text_dataloaders(
                path, batch_size=2, max_seq_len=16, seed=31,
            )
            iterator = source.iter_batches()
            next(iterator)
            with self.assertRaisesRegex(RuntimeError, "epoch boundaries"):
                source.state_dict()
            iterator.close()
            with self.assertRaisesRegex(RuntimeError, "incomplete DataLoader epoch"):
                next(source.iter_batches())
            with self.assertRaisesRegex(RuntimeError, "epoch boundary"):
                source.clone_for_restore()


    @unittest.skipIf(torch is None, "PyTorch optional dependency not installed")
    def test_bpe_tokenizer_is_used_consistently_by_pretraining_loader(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "corpus.jsonl"
            rows = [
                {"id": f"doc-{i}", "text": ("ADGI 理解语言并进行推理。" * 5) + str(i)}
                for i in range(8)
            ]
            self.write_jsonl(path, rows)
            tokenizer = ByteBPETokenizer.train(
                [row["text"] for row in rows[:6]],
                vocab_size=300,
            )
            train_loader, validation_loader, manifest = build_text_dataloaders(
                path, batch_size=2, max_seq_len=32, seed=9, tokenizer=tokenizer
            )
            self.assertEqual(manifest["tokenizer"], ByteBPETokenizer.tokenizer_id)
            self.assertEqual(manifest["vocab_size"], tokenizer.vocab_size)
            model = build_model(NativeTransformerConfig(
                vocab_size=tokenizer.vocab_size, d_model=32, n_layers=1,
                n_heads=4, n_kv_heads=2, d_ff=64, max_seq_len=32,
            ))
            result = train_native_transformer(
                model, train_loader,
                config=NativeTrainingConfig(epochs=1, learning_rate=1e-3, seed=9),
                validation_batches=validation_loader,
            )
            self.assertGreater(result["global_step"], 0)
            self.assertGreater(result["history"][0]["validation"]["loss"], 0)


    @unittest.skipIf(torch is None, "PyTorch optional dependency not installed")
    def test_reviewed_knowledge_atoms_feed_native_training_with_sealed_split(self):
        from adgi.knowledge_assimilation import KnowledgeAtom
        from adgi.native_training import evaluate_native_transformer
        atoms = []
        for i in range(10):
            atoms.append(KnowledgeAtom(
                atom_id=f"knowledge-{i}",
                content=f"Reusable semantic principle {i}: language concepts compose into structured meaning.",
                knowledge_kind="semantic_foundation",
                source_ref=f"reviewed-source:{i}",
                confidence=0.99,
                verification_status="verified",
                domain="language",
                generalizability=0.95,
                update_frequency="low",
                privacy_class="public",
                human_reviewed=True,
                split_family_id="family-shared" if i in (0, 1) else f"family-{i}",
                license_status="cc_by",
                license_ref=f"license-record:{i}",
            ))
        with self.assertRaises(PermissionError):
            build_knowledge_candidate_dataloaders(
                atoms, batch_size=2, max_seq_len=48
            )
        for fake_authorization in ("false", 1, object()):
            with self.assertRaises(PermissionError):
                build_knowledge_candidate_dataloaders(
                    atoms, batch_size=2, max_seq_len=48,
                    authorize_training=fake_authorization,
                )
        train, validation, sealed_test, manifest = build_knowledge_candidate_dataloaders(
            atoms, batch_size=2, max_seq_len=48, authorize_training=True, seed=41
        )
        self.assertEqual(manifest["atom_count"], 10)
        self.assertFalse(set(manifest["train_atom_ids"]) & set(manifest["validation_atom_ids"]))
        self.assertFalse(set(manifest["train_atom_ids"]) & set(manifest["sealed_test_atom_ids"]))
        self.assertFalse(set(manifest["validation_atom_ids"]) & set(manifest["sealed_test_atom_ids"]))
        locations = {
            name: set(manifest[f"{name}_atom_ids"])
            for name in ("train", "validation", "sealed_test")
        }
        family_locations = [name for name, ids in locations.items()
                            if {"knowledge-0", "knowledge-1"} <= ids]
        self.assertEqual(len(family_locations), 1)
        model = build_model(NativeTransformerConfig(
            vocab_size=260, d_model=32, n_layers=1, n_heads=4,
            n_kv_heads=2, d_ff=64, max_seq_len=48, dropout=0.0,
        ))
        result = train_native_transformer(
            model, train,
            config=NativeTrainingConfig(epochs=1, learning_rate=1e-3, seed=41),
            validation_batches=validation,
        )
        sealed = evaluate_native_transformer(model, sealed_test)
        self.assertGreater(result["global_step"], 0)
        self.assertGreater(result["history"][0]["validation"]["loss"], 0)
        self.assertGreater(sealed["loss"], 0)
        self.assertFalse(manifest["weights_updated"])

    @unittest.skipIf(torch is None, "PyTorch optional dependency not installed")
    def test_cognitive_context_budget_never_cuts_a_typed_record(self):
        tokenizer = ByteTokenizer()
        document = TextDocument(
            "bounded-context", "language model text", "fixture",
            (
                CognitiveContextItem(
                    channel="memory", text="very long context record " * 8,
                    source_ref="memory:long", trust="untrusted",
                ),
                CognitiveContextItem(
                    channel="task", text="short fact",
                    source_ref="task:short", trust="verified",
                ),
            ),
        )
        dataset = CognitiveTokenBlockDataset(
            [document], tokenizer=tokenizer, max_seq_len=16, max_context_tokens=40,
        )
        context_ids, context_types = dataset.contexts[0]
        decoded = tokenizer.decode(context_ids)
        self.assertLessEqual(len(context_ids), 40)
        self.assertIn("<task:verified>", decoded)
        self.assertIn("short fact", decoded)
        self.assertNotIn("very long context record", decoded)
        self.assertEqual(len(context_ids), len(context_types))

    @unittest.skipIf(torch is None, "PyTorch optional dependency not installed")
    def test_cognitive_context_blocks_do_not_train_or_count_the_overlap_prefix(self):
        tokenizer = ByteTokenizer()
        context = (CognitiveContextItem(
            channel="memory", text="relevant fact", source_ref="memory:fact-1",
        ),)
        document = TextDocument("context-doc", "abcdef", "fixture", context)
        with self.assertRaises(TypeError):
            CognitiveTokenBlockDataset(
                [document], tokenizer=tokenizer, max_seq_len=4.5, max_context_tokens=2,
            )
        dataset = CognitiveTokenBlockDataset(
            [document], tokenizer=tokenizer, max_seq_len=4, max_context_tokens=2,
        )
        self.assertEqual(dataset.target_token_counts, [3, 3, 1])
        batch = collate_cognitive_token_blocks([dataset[index] for index in range(len(dataset))])
        self.assertTrue(torch.all(batch["labels"][:, 0] == -100).item())
        model = build_model(NativeTransformerConfig(
            vocab_size=260, d_model=32, n_layers=1, n_heads=4,
            n_kv_heads=2, d_ff=64, max_seq_len=6, dropout=0.0,
        ))
        result = model(**batch)
        self.assertEqual(result["loss_token_count"], sum(dataset.target_token_counts))

    @unittest.skipIf(torch is None, "PyTorch optional dependency not installed")
    def test_six_channel_context_is_loaded_batched_and_trained(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "context.jsonl"
            rows = []
            channels = ["task", "constraint", "memory", "evidence", "expert_result", "review"]
            for i in range(8):
                rows.append({
                    "id": f"ctx-{i}",
                    "text": ("ADGI 通过证据和约束完成任务。" * 3) + str(i),
                    "context": [
                        {"channel": channel, "text": f"{channel} 内容 {i}",
                         "source_ref": f"source:{channel}:{i}",
                         "trust": "verified" if channel == "evidence" else "candidate"}
                        for channel in channels[:(i % 6) + 1]
                    ],
                })
            self.write_jsonl(path, rows)
            train_loader, validation_loader, manifest = build_text_dataloaders(
                path, batch_size=2, max_seq_len=24, seed=13,
                include_cognitive_context=True, max_context_tokens=96,
            )
            self.assertTrue(manifest["cognitive_context_enabled"])
            self.assertEqual(set(manifest["context_channels"]), set(channels))
            batch = next(iter(train_loader))
            self.assertIn("context_attention_mask", batch)
            self.assertTrue(torch.all(batch["context_attention_mask"].sum(dim=1) > 0).item())
            model = build_model(NativeTransformerConfig(
                vocab_size=260, d_model=32, n_layers=1, n_heads=4,
                n_kv_heads=2, d_ff=64, max_seq_len=120, dropout=0.0,
            ))
            result = train_native_transformer(
                model, train_loader,
                config=NativeTrainingConfig(epochs=1, learning_rate=1e-3, seed=13),
                validation_batches=validation_loader,
            )
            self.assertGreater(result["global_step"], 0)
            self.assertGreater(result["history"][0]["validation"]["loss"], 0)

    def test_context_changes_corpus_fingerprint(self):
        plain = [TextDocument("doc", "same text", "fixture")]
        contextual = [TextDocument("doc", "same text", "fixture", (
            __import__("adgi.cognitive_context", fromlist=["CognitiveContextItem"]).CognitiveContextItem(
                "memory", "prior fact", "memory:1", "candidate"
            ),
        ))]
        self.assertNotEqual(corpus_fingerprint(plain), corpus_fingerprint(contextual))


    @unittest.skipIf(torch is None, "PyTorch optional dependency not installed")
    def test_context_batch_uses_context_collator_for_validation_and_masks_padding(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "mixed-context.jsonl"
            rows = [
                {"id": f"doc-{i}", "text": ("语言模型学习上下文。" * 5) + str(i),
                 "context": [{"channel": "task", "text": "任务" + ("扩展" * i),
                              "source_ref": f"task:{i}"}]}
                for i in range(10)
            ]
            self.write_jsonl(path, rows)
            train_loader, validation_loader, _ = build_text_dataloaders(
                path, batch_size=10, max_seq_len=24, seed=3,
                validation_fraction=0.3, include_cognitive_context=True,
                max_context_tokens=128,
            )
            for loader in (train_loader, validation_loader):
                batch = next(iter(loader))
                self.assertIn("context_attention_mask", batch)
                self.assertTrue(torch.any(batch["context_attention_mask"] == 0).item())
                model = build_model(NativeTransformerConfig(
                    vocab_size=260, d_model=32, n_layers=1, n_heads=4,
                    n_kv_heads=2, d_ff=64, max_seq_len=152, dropout=0.0,
                ))
                result = model(**batch)
                self.assertTrue(torch.isfinite(result["loss"]).item())


    @unittest.skipIf(torch is None, "PyTorch optional dependency not installed")
    def test_masked_context_padding_cannot_change_text_logits(self):
        torch.manual_seed(7)
        model = build_model(NativeTransformerConfig(
            vocab_size=260, d_model=32, n_layers=2, n_heads=4,
            n_kv_heads=2, d_ff=64, max_seq_len=16, dropout=0.0,
        ))
        model.eval()
        text = torch.tensor([[1, 21, 22, 2]])
        context = torch.tensor([[1, 31, 0]])
        types = torch.tensor([[0, 3, 0]])
        mask = torch.tensor([[1, 1, 0]])
        changed_padding = torch.tensor([[1, 31, 177]])
        with torch.no_grad():
            first = model(text, context_input_ids=context, context_type_ids=types,
                          context_attention_mask=mask)["logits"]
            second = model(text, context_input_ids=changed_padding, context_type_ids=types,
                           context_attention_mask=mask)["logits"]
        self.assertTrue(torch.allclose(first[:, 3:, :], second[:, 3:, :], atol=1e-6, rtol=1e-6))


if __name__ == "__main__":
    unittest.main()
