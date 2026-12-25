import json
import tempfile
import unittest
from pathlib import Path

try:
    import torch
except ImportError:
    torch = None

from adgi.native_data import (
    TextDocument,
    TokenBlockDataset,
    CognitiveTokenBlockDataset,
    _language_bucket,
    build_text_dataloaders,
    build_stateful_text_dataloaders,
    build_knowledge_candidate_dataloaders,
    collate_token_blocks,
    corpus_fingerprint,
    load_text_documents,
    split_text_documents,
)
from adgi.native_transformer import ByteTokenizer, NativeTransformerConfig, build_model
from adgi.native_tokenizer import ByteBPETokenizer
from adgi.native_training import NativeTrainingConfig, train_native_transformer


class NativeTextCorpusTests(unittest.TestCase):
    def test_language_bucket_recognizes_chinese_english_and_other(self):
        self.assertEqual(_language_bucket("中文语言模型"), "zh")
        self.assertEqual(_language_bucket("English language model"), "en")
        self.assertEqual(_language_bucket("123 !!!"), "other")
        self.assertEqual(_language_bucket("中文 and English"), "en")
        self.assertEqual(_language_bucket("中文语言模型理解 English"), "zh")

    def write_jsonl(self, path, rows):
        path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")

    @unittest.skipIf(torch is None, "PyTorch optional dependency not installed")
    def test_cognitive_block_language_labels_follow_each_block(self):
        document = TextDocument(
            "mixed-cognitive-document",
            ("中文内容与语言模型。" * 35) + ("English language modeling sample. " * 35),
            "fixture",
        )
        dataset = CognitiveTokenBlockDataset(
            [document], tokenizer=ByteTokenizer(), max_seq_len=64,
            max_context_tokens=8,
        )
        self.assertIn("zh", dataset.block_language_buckets)
        self.assertIn("en", dataset.block_language_buckets)
        self.assertIn("mixed", dataset.block_language_buckets)
        self.assertEqual(set(dataset.document_ids), {"mixed-cognitive-document"})

    @unittest.skipIf(torch is None, "PyTorch optional dependency not installed")
    def test_block_language_labels_follow_each_block_not_document_majority(self):
        document = TextDocument(
            "mixed-document",
            ("中文内容与语言模型。" * 35) + ("English language modeling sample. " * 35),
            "fixture",
        )
        dataset = TokenBlockDataset(
            [document], tokenizer=ByteTokenizer(), max_seq_len=64
        )
        self.assertIn("zh", dataset.block_language_buckets)
        self.assertIn("en", dataset.block_language_buckets)
        self.assertIn("mixed", dataset.block_language_buckets)
        self.assertEqual(set(dataset.document_ids), {"mixed-document"})

    def test_jsonl_ingestion_and_fingerprint_are_stable(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "corpus.jsonl"
            rows = [{"id": f"d{i}", "text": f"中文样本 {i}"} for i in range(4)]
            self.write_jsonl(path, rows)
            docs = load_text_documents(path)
            self.assertEqual(len(docs), 4)
            self.assertEqual(corpus_fingerprint(docs), corpus_fingerprint(list(reversed(docs))))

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
    def test_heldout_generation_prompt_respects_utf8_character_boundaries(self):
        from scripts.evaluate_native_pretrain_generation import _utf8_safe_prompt_length

        tokenizer = ByteBPETokenizer()
        tokens = tokenizer.encode("你好世界", add_bos=True, add_eos=True)
        safe_length = _utf8_safe_prompt_length(tokenizer, tokens, 4)
        self.assertEqual(tokenizer.decode(tokens[:safe_length], errors="strict"), "你")
        shorter_safe_length = _utf8_safe_prompt_length(tokenizer, tokens, 3)
        self.assertEqual(tokenizer.decode(tokens[:shorter_safe_length], errors="strict"), "")

    def test_collation_masks_padding_from_loss_and_attention(self):
        batch = collate_token_blocks([
            torch.tensor([1, 8, 9, 2]),
            torch.tensor([1, 7, 2]),
        ])
        self.assertEqual(tuple(batch["input_ids"].shape), (2, 4))
        self.assertEqual(batch["attention_mask"].tolist(), [[1, 1, 1, 1], [1, 1, 1, 0]])
        self.assertEqual(batch["labels"][1, 3].item(), -100)

    @unittest.skipIf(torch is None, "PyTorch optional dependency not installed")
    def test_inverse_sqrt_language_sampler_increases_minority_exposure_contract(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "imbalanced.jsonl"
            rows = []
            for i in range(32):
                rows.append({"id": f"en-{i}", "text": ("English language model training sample. " * 20) + str(i)})
            for i in range(8):
                rows.append({"id": f"zh-{i}", "text": ("中文语言模型训练样本。" * 20) + str(i)})
            self.write_jsonl(path, rows)
            loader, _, manifest = build_text_dataloaders(
                path, batch_size=8, max_seq_len=64, seed=11,
                language_sampling="inverse_sqrt",
            )
            self.assertEqual(type(loader.sampler).__name__, "ExposureTrackingWeightedRandomSampler")
            counts = manifest["train_block_count_by_language"]
            token_counts = manifest["train_target_token_count_by_language"]
            expected = manifest["expected_sampled_target_token_share_by_language"]
            raw_zh_share = token_counts["zh"] / sum(token_counts.values())
            self.assertGreater(expected["zh"], raw_zh_share)
            self.assertLess(expected["zh"], 0.5)
            self.assertEqual(manifest["language_sampling"], "inverse_sqrt")
            self.assertTrue(manifest["sampler_replacement"])
            list(iter(loader))
            exposure = loader.sampler.exposure_report(loader.dataset)
            self.assertEqual(exposure["sampled_block_count"], len(loader.dataset))
            self.assertGreater(exposure["sampled_target_token_count"], 0)
            self.assertAlmostEqual(
                sum(exposure["sampled_target_token_share_by_language"].values()), 1.0
            )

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
                path, batch_size=2, max_seq_len=16, seed=9,
                language_sampling="inverse_sqrt",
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
            self.assertIn("sampled_exposure", result["history"][0])
            self.assertEqual(
                result["history"][0]["sampled_exposure"]["sampled_block_count"],
                manifest["train_block_count"],
            )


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
                language_sampling="inverse_sqrt",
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
                {"id": f"doc-{i}", "text": ("ADGI 数据源状态恢复训练。" * 12) + str(i)}
                for i in range(10)
            ]
            self.write_jsonl(path, rows)

            first_source, first_validation, manifest = build_stateful_text_dataloaders(
                path, batch_size=2, max_seq_len=16, seed=37,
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
            self.assertEqual(first_source.state_dict()["epoch"], 1)

            resumed_source, resumed_validation, resumed_manifest = build_stateful_text_dataloaders(
                path, batch_size=2, max_seq_len=16, seed=37,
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
